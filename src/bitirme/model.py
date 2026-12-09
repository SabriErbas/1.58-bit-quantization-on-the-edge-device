"""Model kurma, parametre sayma ve Hugging Face biçiminde kaydetme (G-05).

Model doğrudan transformers'ın LlamaForCausalLM'i; llama.cpp'nin
convert_hf_to_gguf.py betiği bu biçimi tanıyor. Üç değerli koşularda doğrusal
katmanlar quant.apply_quant ile BitLinear'a çevrilir (G-12).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import sentencepiece as spm
import torch
from transformers import LlamaConfig, LlamaForCausalLM

# llama.cpp TQ1_0/TQ2_0 256'lık bloklar kullanıyor; satır uzunluğu 256'nın katı
# olmayan tensörleri llama-quantize sessizce Q4_0'a düşürüyor (PLAN B-2).
# Varsayılan katlık bu; kuantize edilmeyen kollar (F16, Q8_0) model ayarında
# `dim_multiple` ile küçültebilir (ör. 32).
BLOCK = 256


def build_config(model_cfg: dict, tokenizer_model: str | Path, ctx: int = 512) -> LlamaConfig:
    """configs/models/*.yaml + tokenizer -> LlamaConfig.

    Sözlük boyutu ve BOS/EOS kimlikleri tokenizer'dan alınır, elle yazılmaz.
    """
    sp = spm.SentencePieceProcessor(model_file=str(tokenizer_model))
    d, ffn = model_cfg["hidden_size"], model_cfg["intermediate_size"]
    heads = model_cfg["num_attention_heads"]
    mult = int(model_cfg.get("dim_multiple", BLOCK))
    for name, v in (("hidden_size", d), ("intermediate_size", ffn)):
        if v % mult:
            raise ValueError(f"{name}={v} {mult}'nın katı değil (PLAN B-2, dim_multiple)")
    if d % heads:
        raise ValueError(f"hidden_size={d}, num_attention_heads={heads}'a bölünmüyor")

    return LlamaConfig(
        architectures=["LlamaForCausalLM"],
        vocab_size=sp.vocab_size(),
        hidden_size=d,
        intermediate_size=ffn,
        num_hidden_layers=model_cfg["num_hidden_layers"],
        num_attention_heads=heads,
        num_key_value_heads=model_cfg.get("num_key_value_heads", heads),
        max_position_embeddings=ctx,
        rms_norm_eps=float(model_cfg.get("rms_norm_eps", 1e-5)),
        rope_theta=float(model_cfg.get("rope_theta", 10000.0)),
        tie_word_embeddings=bool(model_cfg.get("tie_word_embeddings", False)),
        initializer_range=float(model_cfg.get("init_std", 0.02)),
        bos_token_id=sp.bos_id(),
        eos_token_id=sp.eos_id(),
        attention_bias=False,
        mlp_bias=False,
    )


def build_model(config: LlamaConfig, seed: int, scaled_residual_init: bool = False) -> LlamaForCausalLM:
    """Aynı tohum -> aynı başlangıç ağırlıkları.

    Tüm doğrusal katmanlar ve embedding N(0; initializer_range) ile başlar (HF varsayılanı).
    scaled_residual_init: artık akışa yazan o_proj ve down_proj için std / sqrt(2 * katman)
    (GPT-2 düzeni).
    """
    torch.manual_seed(seed)
    model = LlamaForCausalLM(config)
    if scaled_residual_init:
        std = config.initializer_range / (2 * config.num_hidden_layers) ** 0.5
        with torch.no_grad():
            for layer in model.model.layers:
                torch.nn.init.normal_(layer.self_attn.o_proj.weight, mean=0.0, std=std)
                torch.nn.init.normal_(layer.mlp.down_proj.weight, mean=0.0, std=std)
    return model


def count_params(model: LlamaForCausalLM) -> dict[str, int]:
    """Toplam, embedding, çıkış ve doğrusal katman parametreleri.

    Bağlı (tied) embedding'de çıkış katmanı ayrıca sayılmaz. Bütçe hesabında
    (K-01) bu ayrım önemli.
    """
    emb = model.model.embed_tokens.weight.numel()
    tied = model.config.tie_word_embeddings
    out = 0 if tied else model.lm_head.weight.numel()
    linear = sum(m.weight.numel() for n, m in model.model.layers.named_modules()
                 if isinstance(m, torch.nn.Linear))
    total = sum(p.numel() for p in model.parameters())  # parameters() bağlı ağırlığı bir kez sayar
    return {"total": total, "embedding": emb, "output": out, "linear": linear, "other": total - emb - out - linear}


def save_hf(model: LlamaForCausalLM, out_dir: str | Path, tokenizer_model: str | Path) -> Path:
    """Modeli convert_hf_to_gguf.py'nin okuyacağı klasöre kaydeder.

    Tokenizer'dan iki dosya kopyalanır (PLAN D-09):
      tokenizer.model        SentencePiece modeli (dönüştürücü bu adı arar)
      tokenizer_config.json  add_prefix_space=false; yoksa llama.cpp başa boşluk ekler

    Üç değerli modelde (BitLinear, G-12) gizli FP ağırlıklar değil, eğitimde
    görülen W_q = round-clip(W/γ)·γ yazılır; klasör düz LlamaForCausalLM olur.
    """
    from .quant import is_ternary, ternary_state_dict

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if is_ternary(model):
        plain = LlamaForCausalLM(model.config)
        plain.load_state_dict({k: v.detach().cpu() for k, v in ternary_state_dict(model).items()})
        model = plain
    model.save_pretrained(out_dir, safe_serialization=True)
    tokenizer_model = Path(tokenizer_model)
    shutil.copy2(tokenizer_model, out_dir / "tokenizer.model")
    shutil.copy2(tokenizer_model.parent / "tokenizer_config.json", out_dir / "tokenizer_config.json")
    return out_dir


def load_hf(hf_dir: str | Path, device: str = "cpu") -> LlamaForCausalLM:
    model = LlamaForCausalLM.from_pretrained(hf_dir, dtype=torch.float32)
    return model.to(device).eval()


def describe(model: LlamaForCausalLM) -> str:
    c = model.config
    p = count_params(model)
    return (f"d={c.hidden_size} ffn={c.intermediate_size} katman={c.num_hidden_layers} "
            f"başlık={c.num_attention_heads} sözlük={c.vocab_size} bağlı={c.tie_word_embeddings} | "
            f"param: toplam={p['total'] / 1e6:.2f}M doğrusal={p['linear'] / 1e6:.2f}M "
            f"emb={p['embedding'] / 1e6:.2f}M çıkış={p['output'] / 1e6:.2f}M")


if __name__ == "__main__":  # hızlı kontrol: python -m bitirme.model configs/models/fp-ref.yaml
    import sys

    from .config import data_paths, load_yaml

    m = build_model(build_config(load_yaml(sys.argv[1]), data_paths()["tokenizer_model"]), seed=0)
    print(describe(m))
    print(json.dumps(count_params(m)))
