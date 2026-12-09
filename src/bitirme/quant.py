"""Üç değerli (1.58 bit) kuantizasyon farkındalıklı eğitim: BitLinear (G-12).

Ağırlık (PLAN, Öneri Denk. 1):
  γ = ortalama|W| (tensör başına tek ölçek)
  W_q = clip(round(W / γ), -1, 1) · γ        -> değerler yalnız {-γ, 0, +γ}
  γ fp16'da temsil edilebilir seçilir: llama-quantize TQ2_0/TQ1_0'da blok ölçeğini
  fp16 tutuyor; böylece dışa aktarılan ağırlık birebir aynı kalır
  (scripts/export/check_tq_roundtrip.py ile aynı kural).

Aktivasyon (isteğe bağlı, K-14 açık; varsayılan kapalı):
  token başına absmax, 8 bit: s = 127 / max|x|, x_q = clip(round(x·s), -128, 127) / s

Geri yayılım: STE. İleri geçişte kuantize değer, geri geçişte gradyan olduğu gibi
FP "gizli" ağırlığa (ve girdiye) akar: w + (q(w) - w).detach().
Ana ağırlıklar ve optimizer durumu FP32 kalır.

Ek normalizasyon (BitNet'teki SubLN) bilerek yok: llama.cpp'nin Llama mimarisinde
karşılığı olmadığından dışa aktarılan model eğitilenle aynı olmaz (PLAN B-3).

BitLinear, nn.Linear'ın alt sınıfı; parametre adı (`weight`) ve state_dict
anahtarları değişmez. Bu yüzden kontrol noktaları, count_params ve
make_optimizer olduğu gibi çalışır. Dışa aktarmada gizli ağırlık değil,
ternary_state_dict() ile kuantize ağırlık yazılmalı (G-14).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

# Gizli ağırlıkların hepsi sıfırsa bölme hatası olmasın diye alt sınır.
EPS = 1e-5


def absmean_scale(w: torch.Tensor) -> torch.Tensor:
    """γ = ortalama|W|, fp16'ya yuvarlanmış (fp32 tensör olarak döner, gradyansız)."""
    with torch.no_grad():
        g = w.detach().float().abs().mean().to(torch.float16).float()
        return g.clamp_min(EPS)


def ternary_quantize(w: torch.Tensor) -> torch.Tensor:
    """W_q = clip(round(W/γ), -1, 1) · γ; gradyansız, fp32."""
    with torch.no_grad():
        g = absmean_scale(w)
        return torch.clamp(torch.round(w.detach().float() / g), -1, 1) * g


def ternary_ste(w: torch.Tensor) -> torch.Tensor:
    """İleri: W_q; geri: dL/dW = dL/dW_q (STE)."""
    return w + (ternary_quantize(w).to(w.dtype) - w).detach()


def act_quant_ste(x: torch.Tensor, bits: int = 8) -> torch.Tensor:
    """Token başına (son boyut) absmax kuantizasyonu, STE ile.

    Hesap fp32'de yapılır (bf16 autocast altında da), sonuç girdinin tipine döner.
    """
    qmax = 2 ** (bits - 1) - 1
    with torch.no_grad():
        xf = x.detach().float()
        s = qmax / xf.abs().amax(dim=-1, keepdim=True).clamp_min(EPS)
        xq = (torch.clamp(torch.round(xf * s), -qmax - 1, qmax) / s).to(x.dtype)
    return x + (xq - x).detach()


class BitLinear(nn.Linear):
    """Üç değerli ağırlıklı doğrusal katman (bias yok; Llama'da da yok).

    act_bits: None -> aktivasyon kuantizasyonu yok (yalnız ağırlık);
              8    -> token başına absmax 8 bit (K-14).
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = False,
                 act_bits: int | None = None, device=None, dtype=None) -> None:
        if bias:
            raise ValueError("BitLinear bias desteklemiyor (Llama doğrusal katmanlarında bias yok)")
        super().__init__(in_features, out_features, bias=False, device=device, dtype=dtype)
        self.act_bits = act_bits

    @classmethod
    def from_linear(cls, lin: nn.Linear, act_bits: int | None = None) -> "BitLinear":
        """Var olan nn.Linear'ın ağırlık parametresini (aynı nesneyi) devralır."""
        if lin.bias is not None:
            raise ValueError("bias'lı nn.Linear BitLinear'a çevrilemez")
        new = cls(lin.in_features, lin.out_features, act_bits=act_bits, device="meta")
        new.weight = lin.weight
        return new

    def quantized_weight(self) -> torch.Tensor:
        """Dışa aktarılacak ağırlık (W_q), gradyansız."""
        return ternary_quantize(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.act_bits is not None:
            x = act_quant_ste(x, self.act_bits)
        return F.linear(x, ternary_ste(self.weight))

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, ternary, act_bits={self.act_bits}"


class TernaryEmbedding(nn.Embedding):
    """Üç değerli embedding tablosu (tensör başına γ, STE).

    Bağlı (tied) modelde lm_head aynı parametreyi kullanan bir BitLinear'dır;
    ikisi aynı W_q'yu görür, llama.cpp'de de tek tensör yazılır.
    """

    @classmethod
    def from_embedding(cls, emb: nn.Embedding) -> "TernaryEmbedding":
        new = cls(emb.num_embeddings, emb.embedding_dim, padding_idx=emb.padding_idx, device="meta")
        new.weight = emb.weight
        return new

    def quantized_weight(self) -> torch.Tensor:
        return ternary_quantize(self.weight)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(ids, ternary_ste(self.weight), self.padding_idx)

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, ternary"


# ---------------------------------------------------------------- model düzeyi

def to_bitnet(model: nn.Module, act_bits: int | None = None, embedding: bool = True) -> nn.Module:
    """LlamaForCausalLM'deki doğrusal katmanları BitLinear ile değiştirir (yerinde).

    - Transformer bloklarındaki bütün nn.Linear'lar (q/k/v/o, gate/up/down) -> BitLinear
    - embedding=True: embed_tokens -> TernaryEmbedding ve lm_head -> BitLinear.
      Bağlı modelde lm_head embedding ile aynı parametreyi kullanmaya devam eder.
      embedding=False: embedding ve lm_head FP kalır (PLAN §2.1 yedek senaryosu).

    Parametre nesneleri korunur; optimizer'dan ve kontrol noktası yüklemeden
    önce çağrılmalı (torch.compile'dan da önce).
    """
    for layer in model.model.layers:
        for parent in (layer.self_attn, layer.mlp):
            for name, child in list(parent.named_children()):
                if type(child) is nn.Linear:
                    setattr(parent, name, BitLinear.from_linear(child, act_bits))

    if embedding:
        tied = model.config.tie_word_embeddings
        emb = model.model.embed_tokens
        model.model.embed_tokens = TernaryEmbedding.from_embedding(emb)
        model.lm_head = BitLinear.from_linear(model.lm_head, act_bits)
        if tied:
            model.lm_head.weight = model.model.embed_tokens.weight
    return model


def apply_quant(model: nn.Module, model_cfg: dict) -> nn.Module:
    """Model ayarındaki (configs/models/*.yaml) kuantizasyon alanlarını uygular.

      quant: ternary          # yoksa ya da none ise model değişmez
      act_bits: null          # null | 8 (K-14)
      quant_embedding: true   # tied embedding + lm_head da üç değerli
    """
    kind = model_cfg.get("quant", "none") or "none"
    if kind == "none":
        return model
    if kind != "ternary":
        raise ValueError(f"bilinmeyen quant: {kind}")
    act_bits = model_cfg.get("act_bits")
    if act_bits is not None and int(act_bits) != 8:
        raise ValueError(f"act_bits yalnız null ya da 8 olabilir (verilen {act_bits})")
    return to_bitnet(model, act_bits=None if act_bits is None else int(act_bits),
                     embedding=bool(model_cfg.get("quant_embedding", True)))


def ternary_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """state_dict, ama üç değerli katmanların ağırlığı yerine W_q.

    Düz LlamaForCausalLM'e yüklenip save_pretrained ile yazılabilir; böylece
    convert_hf_to_gguf gizli FP ağırlığı değil eğitimde görülen ağırlığı alır.
    Aktivasyon kuantizasyonu ağırlıkta saklanmaz (llama.cpp kendi 8 bitlik
    bloklarını kullanır; fark G-15'te ölçülür).
    """
    sd = model.state_dict()
    for name, mod in model.named_modules():
        if isinstance(mod, (BitLinear, TernaryEmbedding)):
            sd[f"{name}.weight"] = mod.quantized_weight().to(sd[f"{name}.weight"].dtype)
    return sd


def is_ternary(model: nn.Module) -> bool:
    return any(isinstance(m, (BitLinear, TernaryEmbedding)) for m in model.modules())
