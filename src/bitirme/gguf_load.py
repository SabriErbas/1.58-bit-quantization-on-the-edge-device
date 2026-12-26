"""GGUF dosyasını kayıpsız biçimde PyTorch LlamaForCausalLM'e yükler (GPU değerlendirme).

Amaç:
  llama.cpp ile eğitilen/kuantize edilen herhangi bir .gguf dosyasını (F16, Q8_0, Q4_0, Q4_K,
  TQ2_0) doğrudan ağırlıkları açarak (dequantize) GPU'da çalıştırmak; üstüne llama.cpp CPU'nun
  kullandığı aktivasyon kuantizasyonu kancalarını (Q4_K/TQ2_0 -> q8_k; Q8_0/Q4_0 -> q8_0)
  ekleyerek llama.cpp ile birebir (< %0,1 PPL farkı) eşleşen hızlı benchmark değerlendirmesi yapmak.

Notlar:
  - convert_hf_to_gguf.py, attn_q ve attn_k satırlarını RoPE düzeni için yeniden sıralar
    (PLAN B-10). Bu modül ters permütasyonu (rope_unpermute) uygulayarak HF düzenine döndürür.
  - Tüm model yapılandırması (LlamaConfig) doğrudan GGUF üst verisinden okunur; hf/ klasörü gerekmez.
"""

from __future__ import annotations

from pathlib import Path

import gguf
import numpy as np
import torch
from gguf.quants import dequantize
from transformers import LlamaConfig, LlamaForCausalLM

from .quant import add_act_quant_hooks

# Ağırlık biçimi -> llama.cpp CPU'nun matris çarpımında aktivasyonu çevirdiği tip (PLAN D-17, K-08)
ACT_FOR_WEIGHT: dict[str, str] = {
    "Q4_K": "q8_k",
    "TQ2_0": "q8_k",
    "TQ1_0": "q8_k",
    "Q8_0": "q8_0",
    "Q4_0": "q8_0",
}


def rope_unpermute(w: np.ndarray, n_head: int) -> np.ndarray:
    """convert_hf_to_gguf RoPE permütasyonunun tam tersi (GGUF -> HF)."""
    d_head = w.shape[0] // n_head
    return w.reshape(n_head, d_head // 2, 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def _kv(reader: gguf.GGUFReader, key: str, default=None):
    field = reader.fields.get(key)
    return field.contents() if field is not None else default


def gguf_weight_type(reader: gguf.GGUFReader) -> str:
    """Norm tensörleri dışındaki en yaygın ağırlık biçimi (ör. F16, Q8_0, Q4_0, Q4_K, TQ2_0)."""
    counts: dict[str, int] = {}
    for t in reader.tensors:
        if not t.name.endswith("norm.weight"):
            name = t.tensor_type.name
            counts[name] = counts.get(name, 0) + 1
    if not counts:
        raise ValueError("GGUF dosyasında ağırlık tensörü bulunamadı")
    return max(counts, key=counts.get)


def gguf_to_llama_config(reader: gguf.GGUFReader) -> LlamaConfig:
    """GGUF üst verisinden LlamaConfig oluşturur."""
    arch = _kv(reader, "general.architecture", "llama")
    if arch != "llama":
        raise ValueError(f"Desteklenmeyen GGUF mimarisi: {arch!r} (yalnız 'llama')")
    tensor_names = {t.name for t in reader.tensors}
    n_heads = int(_kv(reader, "llama.attention.head_count"))
    n_kv = int(_kv(reader, "llama.attention.head_count_kv", n_heads))
    vocab = int(_kv(reader, "llama.vocab_size") or len(_kv(reader, "tokenizer.ggml.tokens", [])))
    return LlamaConfig(
        architectures=["LlamaForCausalLM"],
        vocab_size=vocab,
        hidden_size=int(_kv(reader, "llama.embedding_length")),
        intermediate_size=int(_kv(reader, "llama.feed_forward_length")),
        num_hidden_layers=int(_kv(reader, "llama.block_count")),
        num_attention_heads=n_heads,
        num_key_value_heads=n_kv,
        max_position_embeddings=int(_kv(reader, "llama.context_length", 512)),
        rms_norm_eps=float(_kv(reader, "llama.attention.layer_norm_rms_epsilon", 1e-5)),
        rope_theta=float(_kv(reader, "llama.rope.freq_base", 10000.0)),
        tie_word_embeddings=("output.weight" not in tensor_names),
        bos_token_id=int(_kv(reader, "tokenizer.ggml.bos_token_id", 1)),
        eos_token_id=int(_kv(reader, "tokenizer.ggml.eos_token_id", 2)),
        attention_bias=False,
        mlp_bias=False,
    )


def _dequant_tensor(t) -> np.ndarray:
    if t.tensor_type in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
        return np.asarray(t.data, dtype=np.float32)
    return dequantize(t.data, t.tensor_type).astype(np.float32)


def load_gguf(
    gguf_path: str | Path,
    device: str = "cuda",
    *,
    act_quant: str | None = "auto",
    dtype: torch.dtype = torch.float32,
) -> tuple[LlamaForCausalLM, dict]:
    """GGUF dosyasını açıp PyTorch LlamaForCausalLM olarak döndürür.

    act_quant:
      "auto" -> ağırlık tipine göre llama.cpp CPU aktivasyon kuantizasyonu (Q4_K/TQ2_0 -> q8_k,
                Q8_0/Q4_0 -> q8_0, F16/F32 -> yok)
      None / "none" -> aktivasyon kuantizasyonu kapalı
      "q8_k" | "q8_0" -> zorla belirtilen tip
    """
    path = Path(gguf_path)
    reader = gguf.GGUFReader(str(path))
    cfg = gguf_to_llama_config(reader)
    wtype = gguf_weight_type(reader)
    gg = {t.name: t for t in reader.tensors}

    model = LlamaForCausalLM(cfg)
    sd: dict[str, torch.Tensor] = {}

    def assign(hf_key: str, gg_key: str, unpermute_heads: int | None = None) -> None:
        if gg_key not in gg:
            raise KeyError(f"GGUF içinde beklenen tensör yok: {gg_key}")
        target_shape = tuple(model.state_dict()[hf_key].shape)
        arr = _dequant_tensor(gg[gg_key]).reshape(target_shape)
        if unpermute_heads is not None:
            arr = rope_unpermute(arr, unpermute_heads)
        sd[hf_key] = torch.from_numpy(np.array(arr, dtype=np.float32, copy=True)).to(dtype)

    assign("model.embed_tokens.weight", "token_embd.weight")
    assign("model.norm.weight", "output_norm.weight")
    if cfg.tie_word_embeddings:
        sd["lm_head.weight"] = sd["model.embed_tokens.weight"]
    else:
        assign("lm_head.weight", "output.weight")

    per_layer = (
        ("self_attn.q_proj", "attn_q", cfg.num_attention_heads),
        ("self_attn.k_proj", "attn_k", cfg.num_key_value_heads),
        ("self_attn.v_proj", "attn_v", None),
        ("self_attn.o_proj", "attn_output", None),
        ("mlp.gate_proj", "ffn_gate", None),
        ("mlp.up_proj", "ffn_up", None),
        ("mlp.down_proj", "ffn_down", None),
        ("input_layernorm", "attn_norm", None),
        ("post_attention_layernorm", "ffn_norm", None),
    )
    for i in range(cfg.num_hidden_layers):
        for hf_part, gg_part, heads in per_layer:
            assign(f"model.layers.{i}.{hf_part}.weight", f"blk.{i}.{gg_part}.weight", heads)

    missing, unexpected = model.load_state_dict(sd, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"state_dict uyuşmazlığı: missing={missing}, unexpected={unexpected}")
    if cfg.tie_word_embeddings:
        model.tie_weights()

    model = model.to(device=device, dtype=dtype).eval()

    resolved_act: str | None
    if act_quant == "auto":
        resolved_act = ACT_FOR_WEIGHT.get(wtype)
    elif act_quant in (None, "none", ""):
        resolved_act = None
    else:
        resolved_act = act_quant

    if resolved_act is not None:
        add_act_quant_hooks(model, resolved_act)

    info = {
        "gguf_path": str(path),
        "gguf_bytes": path.stat().st_size,
        "weight_type": wtype,
        "act_quant": resolved_act,
        "n_params": sum(p.numel() for p in model.parameters()),
        "tied": cfg.tie_word_embeddings,
        "hidden_size": cfg.hidden_size,
        "num_layers": cfg.num_hidden_layers,
        "vocab_size": cfg.vocab_size,
    }
    return model, info
