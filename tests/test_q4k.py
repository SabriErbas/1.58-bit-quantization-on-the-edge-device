"""Q4_K QAT testleri (G-13).

- her 32'lik grupta en fazla 16 farklı değer
- satır uzunluğu 256'nın katı değilse hata
- STE: gradyan gizli ağırlığa olduğu gibi akıyor
- model dönüşümü: state_dict anahtarları aynı, düz modelin kontrol noktası yükleniyor (dallanma)
- save_hf kuantize ağırlığı yazıyor
- küçük modelde loss düşüyor
- llama.cpp'nin kendi Q4_K kodu (libggml-base.so) bizim ağırlıklarımızı değiştirmeden saklıyor
"""

import ctypes
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bitirme.quant import (Q4KEmbedding, Q4KLinear, apply_quant, q4k_quantize,  # noqa: E402
                           q4k_ste, ternary_state_dict)
from bitirme.model import save_hf  # noqa: E402

TOKENIZER = ROOT / "tokenizer" / "fineweb_bpe4096.model"
GGML_LIB = ROOT / "third_party" / "llama.cpp" / "build" / "bin" / "libggml-base.so"


def tiny_llama(tied: bool = True, seed: int = 0) -> LlamaForCausalLM:
    """Q4_K satır uzunluğu 256'nın katı olmalı: hidden 256, ffn 512."""
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=64, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=32,
                      tie_word_embeddings=tied, attention_bias=False, mlp_bias=False)
    return LlamaForCausalLM(cfg)


# ---------------------------------------------------------------- yuvarlama fonksiyonu

def test_at_most_16_levels_per_group():
    torch.manual_seed(0)
    w = torch.randn(16, 512) * 0.02
    q = q4k_quantize(w).reshape(-1, 32)
    levels = torch.tensor([row.unique().numel() for row in q])
    assert levels.max() <= 16
    assert levels.float().mean() > 10  # seviyelerin çoğu kullanılıyor


def test_error_is_small():
    torch.manual_seed(0)
    w = torch.randn(16, 512) * 0.02
    q = q4k_quantize(w)
    rel = (q - w).abs().mean() / w.abs().mean()
    assert rel < 0.1  # 4 bit için ortalama bağıl hata ~%7 civarı


def test_shape_dtype_and_bad_width():
    w = torch.randn(4, 512, dtype=torch.bfloat16)
    q = q4k_quantize(w)
    assert q.shape == w.shape and q.dtype == torch.float32
    with pytest.raises(ValueError):
        q4k_quantize(torch.randn(4, 300))


def test_constant_group_does_not_crash():
    w = torch.zeros(2, 256)
    w[1] = 0.5  # pozitif sabit grup: aralık sıfırı içermeli
    q = q4k_quantize(w)
    assert torch.isfinite(q).all()
    assert torch.allclose(q[0], torch.zeros(256))


def test_ste_gradient_passes_through():
    torch.manual_seed(0)
    w = (torch.randn(8, 256) * 0.02).requires_grad_()
    up = torch.randn(8, 256)
    (q4k_ste(w) * up).sum().backward()
    assert torch.allclose(w.grad, up)  # yuvarlama yokmuş gibi


# ---------------------------------------------------------------- model düzeyi

@pytest.mark.parametrize("tied", [True, False])
def test_apply_quant_q4k_keeps_state_dict_and_loads_plain_checkpoint(tied):
    plain = tiny_llama(tied)
    sd = {k: v.clone() for k, v in plain.state_dict().items()}
    model = apply_quant(tiny_llama(tied, seed=1), {"quant": "q4k"})
    assert set(model.state_dict()) == set(sd)
    model.load_state_dict(sd)  # Q4_0 koşusunun kontrol noktası gibi (G-13 dallanması)
    layer = model.model.layers[0]
    assert isinstance(layer.self_attn.q_proj, Q4KLinear)
    assert isinstance(layer.mlp.down_proj, Q4KLinear)
    assert isinstance(model.model.embed_tokens, Q4KEmbedding)
    assert isinstance(model.lm_head, Q4KLinear)
    if tied:
        assert model.lm_head.weight is model.model.embed_tokens.weight


def test_apply_quant_q4k_rejects_act_bits():
    with pytest.raises(ValueError):
        apply_quant(tiny_llama(), {"quant": "q4k", "act_bits": 8})


def test_state_dict_and_save_hf_have_quantized_weights(tmp_path):
    if not TOKENIZER.exists():
        pytest.skip("tokenizer yok")
    model = apply_quant(tiny_llama(), {"quant": "q4k"})
    w = model.model.layers[0].mlp.up_proj.weight
    sd = ternary_state_dict(model)
    assert torch.equal(sd["model.layers.0.mlp.up_proj.weight"], q4k_quantize(w))
    out = save_hf(model, tmp_path / "hf", TOKENIZER)
    plain = LlamaForCausalLM.from_pretrained(out, dtype=torch.float32)
    assert torch.equal(plain.model.layers[0].mlp.up_proj.weight, q4k_quantize(w))
    ids = torch.randint(0, 64, (2, 16))
    with torch.no_grad():
        assert torch.allclose(plain(ids).logits, model(ids).logits, atol=1e-5)


def test_small_model_loss_decreases():
    torch.manual_seed(0)
    model = apply_quant(tiny_llama(), {"quant": "q4k"})
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    ids = torch.randint(0, 64, (8, 32))
    losses = []
    for _ in range(30):
        logits = model(ids).logits
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, 64), ids[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.8


# ---------------------------------------------------------------- llama.cpp ile karşılaştırma

def _llama_q4k_roundtrip(x: np.ndarray) -> np.ndarray:
    """llama.cpp'nin kendi Q4_K kodu: quantize_row_q4_K_ref + dequantize_row_q4_K."""
    lib = ctypes.CDLL(str(GGML_LIB))
    fp = ctypes.POINTER(ctypes.c_float)
    flat = np.ascontiguousarray(x, dtype=np.float32).ravel()
    buf = ctypes.create_string_buffer(144 * (flat.size // 256))  # süper blok 144 bayt
    lib.quantize_row_q4_K_ref(flat.ctypes.data_as(fp), buf, ctypes.c_int64(flat.size))
    out = np.empty_like(flat)
    lib.dequantize_row_q4_K(buf, out.ctypes.data_as(fp), ctypes.c_int64(flat.size))
    return out.reshape(x.shape)


@pytest.mark.skipif(not GGML_LIB.exists(), reason="llama.cpp derlenmemiş (libggml-base.so yok)")
def test_llamacpp_keeps_our_q4k_weights():
    """Eğitimde görülen ağırlık, llama.cpp Q4_K'ya çevrilince değişmemeli (seçenek B)."""
    torch.manual_seed(0)
    w = torch.randn(64, 512) * 0.02
    ours = q4k_quantize(w).numpy()
    back = _llama_q4k_roundtrip(ours)
    assert np.array_equal(back, ours)
    # llama.cpp'nin gizli ağırlıktan kendi seçtiği değerlere göre hatamız yakın olmalı
    llama_own = _llama_q4k_roundtrip(w.numpy())
    assert np.abs(ours - w.numpy()).mean() < 1.25 * np.abs(llama_own - w.numpy()).mean()
