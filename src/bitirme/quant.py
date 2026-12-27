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
    """W_q = clip(round(W / γ_fp32), -1, 1) · γ_fp16; gradyansız, fp32.

    Neden bölmede γ_fp32, çarpmada γ_fp16?
    torch.compile (Inductor) fp32 -> fp16 -> fp32 dönüşümünü gereksiz görüp silerek
    eğitim boyunca tamsayı eşiklerini γ_fp32 üzerinden seçer. Eager dışa aktarmada
    bölme γ_fp16 ile yapılırsa eşik kayar ve ±0,5·γ sınırında biriken ağırlıklar
    eğitim sonrasında ters döner (0 <-> ±1). Bölmede γ_fp32 kullanmak tamsayı kararını
    derlenmiş eğitimle birebir korur; çarpmadaki γ_fp16 ise TQ2_0 aktarımını kayıpsız tutar.
    """
    with torch.no_grad():
        wf = w.detach().float()
        g_div = wf.abs().mean().clamp_min(EPS)
        g_out = g_div.to(torch.float16).float().clamp_min(EPS)
        return torch.clamp(torch.round(wf / g_div), -1, 1) * g_out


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


# ---------------------------------------------------------------- Q4_K (G-13)
#
# llama.cpp Q4_K biçimi (ggml-quants.c, quantize_row_q4_K_ref):
#   süper blok = 256 ağırlık = 8 grup x 32
#   her grup: ölçek s_j ve min m_j  ->  w ≈ s_j * q - m_j,  q ∈ {0..15}
#   s_j ve m_j 6 bite sıkıştırılır: s_j = d * ls_j, m_j = dmin * lm_j,
#   ls_j, lm_j ∈ {0..63}; d, dmin süper blok başına fp16.
# Seçenek B (G-13, 12 Ara): grup ölçeği min-max ile (llama.cpp'nin ilk tahmini),
# aralık sıfırı içerir (min <= 0), ölçek ve min'ler llama.cpp'deki gibi 6 bite
# yuvarlanır, q llama.cpp'nin son adımıyla hesaplanır. Böylece eğitimde görülen
# ağırlık Q4_K'da birebir temsil edilir; normal dağılımlı ağırlıkta llama-quantize
# aynı değerleri üretir (aykırı değerli bloklarda küçük fark kalabilir; llama.cpp
# kendi çıktısında da aynı durum var).

Q4K_SUPER, Q4K_GROUP = 256, 32


def q4k_quantize(w: torch.Tensor) -> torch.Tensor:
    """Q4_K sahte kuantizasyonu; gradyansız, fp32, w ile aynı şekil.

    Satır uzunluğu (son boyut) 256'nın katı olmalı: llama.cpp satırları
    256'lık süper bloklara böler (PLAN B-2).
    """
    if w.shape[-1] % Q4K_SUPER:
        raise ValueError(f"Q4_K için satır uzunluğu 256'nın katı olmalı (verilen {w.shape[-1]})")
    with torch.no_grad():
        g = w.detach().float().reshape(-1, Q4K_SUPER // Q4K_GROUP, Q4K_GROUP)  # [blok, 8, 32]
        mn = g.amin(-1).clamp(max=0.0)             # grup aralığı sıfırı içermeli
        mx = g.amax(-1)
        scale = (mx - mn) / 15                     # grup ölçeği (16 seviye)
        mins = -mn                                 # >= 0, llama.cpp böyle saklıyor
        max_scale = scale.amax(-1, keepdim=True)   # süper blok içinde en büyükler
        max_min = mins.amax(-1, keepdim=True)
        inv_s = torch.where(max_scale > 0, 63.0 / max_scale, torch.zeros_like(max_scale))
        inv_m = torch.where(max_min > 0, 63.0 / max_min, torch.zeros_like(max_min))
        ls = torch.round(inv_s * scale).clamp(max=63)   # 6 bitlik grup ölçeği
        lm = torch.round(inv_m * mins).clamp(max=63)    # 6 bitlik grup min'i
        d = (max_scale / 63).half().float()             # süper blok ölçekleri fp16
        dmin = (max_min / 63).half().float()
        s_eff = (d * ls).unsqueeze(-1)                  # gerçekte kullanılan ölçek
        m_eff = (dmin * lm).unsqueeze(-1)
        q = torch.where(s_eff > 0, torch.round((g + m_eff) / torch.where(s_eff > 0, s_eff, 1.0)),
                        torch.zeros_like(g)).clamp(0, 15)
        return (s_eff * q - m_eff).reshape(w.shape)


def q4k_ste(w: torch.Tensor) -> torch.Tensor:
    """İleri: Q4_K'ya yuvarlanmış ağırlık; geri: gradyan olduğu gibi (STE)."""
    return w + (q4k_quantize(w).to(w.dtype) - w).detach()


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


class Q4KLinear(nn.Linear):
    """Ağırlığı Q4_K sahte kuantizasyonlu doğrusal katman (QAT, G-13). Bias yok."""

    @classmethod
    def from_linear(cls, lin: nn.Linear) -> "Q4KLinear":
        if lin.bias is not None:
            raise ValueError("bias'lı nn.Linear Q4KLinear'a çevrilemez")
        new = cls(lin.in_features, lin.out_features, bias=False, device="meta")
        new.weight = lin.weight
        return new

    def quantized_weight(self) -> torch.Tensor:
        return q4k_quantize(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, q4k_ste(self.weight))

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, q4_k"


class Q4KEmbedding(nn.Embedding):
    """Q4_K sahte kuantizasyonlu embedding (bağlı modelde lm_head ile aynı parametre)."""

    @classmethod
    def from_embedding(cls, emb: nn.Embedding) -> "Q4KEmbedding":
        new = cls(emb.num_embeddings, emb.embedding_dim, padding_idx=emb.padding_idx, device="meta")
        new.weight = emb.weight
        return new

    def quantized_weight(self) -> torch.Tensor:
        return q4k_quantize(self.weight)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(ids, q4k_ste(self.weight), self.padding_idx)

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, q4_k"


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


def to_q4k(model: nn.Module, embedding: bool = True) -> nn.Module:
    """Doğrusal katmanları (ve embedding=True ise embedding + lm_head'i) Q4_K QAT
    katmanlarıyla değiştirir (yerinde). Parametre nesneleri ve state_dict anahtarları
    korunur: Q4_0 koşusunun kontrol noktası doğrudan yüklenebilir (G-13 dallanması)."""
    for layer in model.model.layers:
        for parent in (layer.self_attn, layer.mlp):
            for name, child in list(parent.named_children()):
                if type(child) is nn.Linear:
                    setattr(parent, name, Q4KLinear.from_linear(child))
    if embedding:
        tied = model.config.tie_word_embeddings
        model.model.embed_tokens = Q4KEmbedding.from_embedding(model.model.embed_tokens)
        model.lm_head = Q4KLinear.from_linear(model.lm_head)
        if tied:
            model.lm_head.weight = model.model.embed_tokens.weight
    return model


def apply_quant(model: nn.Module, model_cfg: dict) -> nn.Module:
    """Model ayarındaki (configs/models/*.yaml) kuantizasyon alanlarını uygular.

      quant: ternary | q4k    # yoksa ya da none ise model değişmez
      act_bits: null          # null | 8 (K-14)
      quant_embedding: true   # tied embedding + lm_head da üç değerli
    """
    kind = model_cfg.get("quant", "none") or "none"
    if kind == "none":
        return model
    if kind == "q4k":
        if model_cfg.get("act_bits") is not None:
            raise ValueError("q4k ile act_bits kullanılmaz (yalnız ağırlık QAT, §2.1)")
        return to_q4k(model, embedding=bool(model_cfg.get("quant_embedding", True)))
    if kind != "ternary":
        raise ValueError(f"bilinmeyen quant: {kind}")
    act_bits = model_cfg.get("act_bits")
    if act_bits is not None and int(act_bits) != 8:
        raise ValueError(f"act_bits yalnız null ya da 8 olabilir (verilen {act_bits})")
    return to_bitnet(model, act_bits=None if act_bits is None else int(act_bits),
                     embedding=bool(model_cfg.get("quant_embedding", True)))


def ternary_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """state_dict, ama kuantize katmanların (üç değerli ve Q4_K) ağırlığı yerine W_q.

    Düz LlamaForCausalLM'e yüklenip save_pretrained ile yazılabilir; böylece
    convert_hf_to_gguf gizli FP ağırlığı değil eğitimde görülen ağırlığı alır.
    Aktivasyon kuantizasyonu ağırlıkta saklanmaz (llama.cpp kendi 8 bitlik
    bloklarını kullanır; fark G-15'te ölçülür).
    """
    sd = model.state_dict()
    for name, mod in model.named_modules():
        if isinstance(mod, QUANT_MODULES):
            sd[f"{name}.weight"] = mod.quantized_weight().to(sd[f"{name}.weight"].dtype)
    return sd


def is_ternary(model: nn.Module) -> bool:
    """Modelde kuantize (QAT) katman var mı. Adı tarihsel: Q4_K katmanlarını da kapsar;
    save_hf bu durumda gizli ağırlık yerine kuantize ağırlığı yazar."""
    return any(isinstance(m, QUANT_MODULES) for m in model.modules())


QUANT_MODULES = (BitLinear, TernaryEmbedding, Q4KLinear, Q4KEmbedding)


# ------------------------------------------- llama.cpp aktivasyon kuantizasyonu (yalnız değerlendirme)
#
# llama.cpp CPU'da kuantize ağırlıklı matris çarpımında girdiyi (aktivasyonu) ağırlık tipinin
# "vec_dot_type"ına çevirir (ggml-cpu, type_traits_cpu):
#   Q4_K, TQ2_0 -> Q8_K: 256'lık blok, ölçek fp32, d = max/(-127) (max: mutlakça en büyük, işaretli)
#   Q8_0, Q4_0  -> Q8_0: 32'lik blok, ölçek fp16, d = amax/127, q = roundf(x/d)
# Eğitimde aktivasyon kuantizasyonu yok (D-17); bu kancalar yalnız PyTorch/llama.cpp PPL farkının
# nedenini ayırmak için PyTorch değerlendirmesine eklenir (scripts/eval_ppl.py --act).

def q8k_act(x: torch.Tensor) -> torch.Tensor:
    """ggml quantize_row_q8_K_ref + dequantize: son boyut 256'lık bloklara bölünür."""
    shp = x.shape
    xb = x.float().reshape(-1, 256)
    idx = xb.abs().argmax(dim=1, keepdim=True)
    mx = xb.gather(1, idx)                                   # işaretli, mutlakça en büyük
    iscale = torch.where(mx != 0, -127.0 / mx, torch.zeros_like(mx))
    q = torch.clamp(torch.round(iscale * xb), max=127)       # nearest_int: yarıda çifte yuvarlar
    d = torch.where(mx != 0, 1.0 / iscale, torch.zeros_like(mx))
    return (q * d).reshape(shp).to(x.dtype)


def q80_act(x: torch.Tensor) -> torch.Tensor:
    """ggml quantize_row_q8_0_ref + dequantize: 32'lik blok, fp16 ölçek, roundf (sıfırdan uzağa)."""
    shp = x.shape
    xb = x.float().reshape(-1, 32)
    d = xb.abs().amax(dim=1, keepdim=True) / 127.0
    inv = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))
    v = xb * inv
    q = torch.sign(v) * torch.floor(v.abs() + 0.5)
    return (q * d.half().float()).reshape(shp).to(x.dtype)


ACT_QUANT = {"q8_k": q8k_act, "q8_0": q80_act}


def add_act_quant_hooks(model: nn.Module, kind: str) -> list:
    """Her nn.Linear'ın (lm_head dahil) girdisini llama.cpp gibi kuantize eden kancalar ekler."""
    fn = ACT_QUANT[kind]
    return [m.register_forward_pre_hook(lambda _m, args: (fn(args[0]),) + args[1:])
            for m in model.modules() if isinstance(m, nn.Linear)]
