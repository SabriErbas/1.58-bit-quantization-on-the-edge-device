"""BitLinear testleri (G-12 kabul ölçütü).

- ileri geçişte ağırlıklar yalnız {-γ, 0, +γ}
- gradyan gizli FP ağırlığa akıyor (STE)
- küçük modelde loss düşüyor
Ek olarak: model dönüşümü, tied embedding, HF'ye kuantize ağırlıkla kayıt.
"""

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bitirme.quant import (BitLinear, TernaryEmbedding, absmean_scale, act_quant_ste,  # noqa: E402
                           apply_quant, ternary_quantize, ternary_state_dict, to_bitnet)
from bitirme.model import save_hf  # noqa: E402

TOKENIZER = Path(__file__).resolve().parents[1] / "tokenizer" / "fineweb_bpe4096.model"

LINEARS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def tiny_llama(tied: bool = True, seed: int = 0) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=32,
                      tie_word_embeddings=tied, attention_bias=False, mlp_bias=False)
    return LlamaForCausalLM(cfg)


# ---------------------------------------------------------------- ağırlık / aktivasyon

def test_weights_are_ternary():
    torch.manual_seed(0)
    w = torch.randn(64, 48) * 0.02
    g = absmean_scale(w)
    q = ternary_quantize(w)
    assert set(torch.unique(q / g).tolist()) <= {-1.0, 0.0, 1.0}
    assert g.item() == g.to(torch.float16).float().item()  # γ fp16'da tam temsil ediliyor
    assert torch.allclose(g, w.abs().mean(), rtol=1e-3)


def test_bitlinear_forward_uses_ternary_weight():
    torch.manual_seed(0)
    lin = BitLinear(48, 64)
    x = torch.randn(5, 48)
    expected = x @ ternary_quantize(lin.weight).T
    assert torch.allclose(lin(x), expected, atol=1e-6)
    assert not torch.allclose(lin(x), F.linear(x, lin.weight), atol=1e-3)  # gerçekten kuantize


def test_ste_gradient_flows_to_latent_weight():
    torch.manual_seed(0)
    lin = BitLinear(48, 64, act_bits=8)
    x = torch.randn(5, 48, requires_grad=True)
    lin(x).pow(2).sum().backward()
    assert lin.weight.grad is not None and lin.weight.grad.abs().sum() > 0
    assert x.grad is not None and x.grad.abs().sum() > 0

    # STE: gizli ağırlığın gradyanı, kuantize ağırlıkla yapılan düz Linear'ınkiyle aynı
    lin.weight.grad = None
    x2 = torch.randn(5, 48)
    lin.act_bits = None
    lin(x2).pow(2).sum().backward()
    wq = ternary_quantize(lin.weight).requires_grad_(True)
    F.linear(x2, wq).pow(2).sum().backward()
    assert torch.allclose(lin.weight.grad, wq.grad, atol=1e-6)


def test_act_quant_per_token_8bit():
    torch.manual_seed(0)
    x = torch.randn(3, 7, 32) * torch.tensor([0.1, 1.0, 10.0]).view(3, 1, 1)
    xq = act_quant_ste(x, 8)
    s = 127 / x.abs().amax(-1, keepdim=True)
    k = xq * s
    assert torch.allclose(k, k.round(), atol=1e-3)              # tam sayı seviyeleri
    assert k.abs().max() <= 127 + 1e-3
    assert ((xq - x).abs() <= 0.5 / s + 1e-6).all()             # yarım adımdan fazla hata yok


def test_act_quant_bf16_keeps_dtype():
    x = torch.randn(2, 4, 32, dtype=torch.bfloat16)
    assert act_quant_ste(x).dtype == torch.bfloat16


# ---------------------------------------------------------------- model düzeyi

@pytest.mark.parametrize("tied", [True, False])
def test_to_bitnet_replaces_layers_and_keeps_state_dict(tied):
    model = tiny_llama(tied)
    keys = set(model.state_dict())
    n_params = sum(p.numel() for p in model.parameters())
    ref = {k: v.clone() for k, v in model.state_dict().items()}

    to_bitnet(model)
    for layer in model.model.layers:
        for name in LINEARS:
            mod = getattr(layer.self_attn, name, None) or getattr(layer.mlp, name)
            assert isinstance(mod, BitLinear)
    assert isinstance(model.model.embed_tokens, TernaryEmbedding)
    assert isinstance(model.lm_head, BitLinear)
    assert (model.lm_head.weight is model.model.embed_tokens.weight) == tied
    assert set(model.state_dict()) == keys
    assert sum(p.numel() for p in model.parameters()) == n_params
    for k, v in model.state_dict().items():  # gizli ağırlıklar değişmedi
        assert torch.equal(v, ref[k])


def test_apply_quant_config():
    assert not any(isinstance(m, BitLinear) for m in apply_quant(tiny_llama(), {}).modules())
    m = apply_quant(tiny_llama(), {"quant": "ternary", "act_bits": 8, "quant_embedding": False})
    assert isinstance(m.model.layers[0].mlp.down_proj, BitLinear)
    assert m.model.layers[0].mlp.down_proj.act_bits == 8
    assert type(m.model.embed_tokens) is torch.nn.Embedding
    assert type(m.lm_head) is torch.nn.Linear
    with pytest.raises(ValueError):
        apply_quant(tiny_llama(), {"quant": "ternary", "act_bits": 4})


def test_small_model_loss_decreases():
    model = to_bitnet(tiny_llama(), act_bits=8)
    torch.manual_seed(1)
    x = torch.randint(0, 64, (8, 16))
    y = torch.roll(x, -1, dims=1)  # öğrenilebilir: bir sonraki token
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(60):
        logits = model(input_ids=x).logits
        loss = F.cross_entropy(logits.reshape(-1, 64), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert all(map(lambda v: v == v, losses))  # NaN yok
    assert losses[-1] < 0.8 * losses[0], losses[::10]


@pytest.mark.parametrize("tied", [True, False])
def test_saved_hf_matches_ternary_forward(tmp_path, tied):
    """Düz Llama'ya W_q yüklenince çıktı BitLinear modeliyle aynı (yalnız ağırlık kuantizasyonu).

    Dışa aktarma (G-14) bu ağırlıkları kullanacak; gizli FP ağırlıklar dışarı çıkmamalı.
    """
    model = to_bitnet(tiny_llama(tied)).eval()
    x = torch.randint(0, 64, (2, 16))
    with torch.no_grad():
        ref = model(input_ids=x).logits

    if TOKENIZER.exists():
        save_hf(model, tmp_path, TOKENIZER)  # eğitimin sonunda çağrılan yol
    else:
        plain = LlamaForCausalLM(model.config)
        plain.load_state_dict(ternary_state_dict(model))
        plain.save_pretrained(tmp_path, safe_serialization=True)
    loaded = LlamaForCausalLM.from_pretrained(tmp_path, dtype=torch.float32).eval()
    with torch.no_grad():
        out = loaded(input_ids=x).logits
    assert torch.allclose(out, ref, atol=1e-5)

    w = loaded.model.layers[0].self_attn.q_proj.weight
    assert torch.unique(w).numel() <= 3
    assert torch.unique(loaded.model.embed_tokens.weight).numel() <= 3


def test_ternary_integer_codes_match_fp32_threshold():
    """Eşik seçimi γ_fp32 ile yapılmalı (torch.compile tutarlılığı), çıktı ölçeği γ_fp16 kalmalı."""
    torch.manual_seed(7)
    w = torch.randn(128, 128) * 0.05
    g32 = w.abs().mean().clamp_min(1e-5)
    g16 = g32.to(torch.float16).float().clamp_min(1e-5)
    q = ternary_quantize(w)
    want_codes = torch.clamp(torch.round(w / g32), -1, 1)
    assert torch.equal(torch.sign(q), want_codes)
    assert torch.equal(q, want_codes * g16)
