"""GGUF dosya boyutunu, model eğitilmeden önce config'ten hesaplar (G-16).

Ara rapordaki Tablo 1.2 bütün ağırlıkların aynı biçimde olduğunu varsayıyordu.
Gerçekte llama-quantize embedding ve çıkış katmanına başka tip veriyor (PLAN B-1),
normlar F32 kalıyor ve dosyada tokenizer + metadata da var. Bu betik bunları
tensör tensör hesaplar.

Kullanım:
    python scripts/model_size.py configs/models/fp-ref.yaml --format f16
    python scripts/model_size.py configs/models/x.yaml --format tq2_0 \
        --embd-type q8_0 --out-type q8_0
    python scripts/model_size.py configs/models/x.yaml --format tq2_0 --gguf runs/x/x-tq2_0.gguf

--gguf verilirse hesap gerçek dosyayla karşılaştırılır (G-16'nın kabul ölçütü).

İso-byte kolları (§2.1, ~16,6 MB; 10 Ara'da belgeyle karşılaştırıldı, tensör baytları birebir):
    iso-f16  --format f16                      16.561.920 bayt
    iso-q8   --format q8_0                     16.499.712 bayt
    iso-q4   --format q4_0 --out-type q4_0     16.549.888 bayt
    iso-q4   --format q4_k --out-type q4_k     16.549.888 bayt
    tq2-64m  --format tq2_0 --out-type tq2_0   16.677.888 bayt
Bağlı embedding'de tip --out-type ile verilir. Q4_0/Q4_K/TQ2_0'da verilmezse llama-quantize
embedding'i Q6_K yapar ve bütçe aşılır (TQ2_0'da 18,45 MB). Dışa aktarmada (G-14)
llama-quantize'a aynı tip --output-tensor-type / --token-embedding-type ile verilmeli.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

# Tip -> (blok başına bayt, blok uzunluğu). ggml-common.h'deki block_* yapılarından.
TYPES = {
    "f32": (4, 1),
    "f16": (2, 1),
    "q8_0": (34, 32),    # fp16 ölçek + 32 x int8
    "q4_0": (18, 32),    # fp16 ölçek + 32 x 4 bit
    "q4_k": (144, 256),
    "q6_k": (210, 256),
    "tq2_0": (66, 256),  # 256 x 2 bit + fp16 ölçek
    "tq1_0": (54, 256),
}

# llama-quantize varsayılanları (third_party/llama.cpp/src/llama-quant.cpp, b12004; PLAN B-1).
# (token_embd, output). Bağlı embedding'de output yok, token_embd output'un tipini alır.
# Q8_0 ve Q4_0 satırlarındaki token_embd tipi gguf-dump ile doğrulanmalı.
DEFAULTS = {
    "f16": ("f16", "f16"),
    "q8_0": ("q8_0", "q8_0"),
    "q4_0": ("q4_0", "q6_k"),
    "q4_k": ("q4_k", "q6_k"),
    "tq2_0": ("q4_k", "q6_k"),
    "tq1_0": ("q4_k", "q6_k"),
}

# Tensör dışı pay (GGUF başlığı, metadata, 4096'lık tokenizer, tensör bilgileri, hizalama).
# fp-ref-f16.gguf'tan ölçüldü (28 Kas): 11.115.264 - 11.019.264 = 96.000 bayt.
# Katman sayısıyla biraz değişir (tensör başına ~100 bayt); --gguf ile kontrol edilir.
OVERHEAD = 96_000

VOCAB = 4096  # configs/data.yaml; tokenizer değişirse güncelle


def nbytes(n_elems: int, row: int, typ: str) -> int:
    per_block, block = TYPES[typ]
    if row % block:
        # llama-quantize böyle bir tensörü sessizce başka tipe düşürür (PLAN B-2).
        raise ValueError(f"satır uzunluğu {row}, {typ} blok boyu {block}'nın katı değil")
    return n_elems // block * per_block


def tensors(cfg: dict) -> list[tuple[str, int, int, str]]:
    """(ad, eleman sayısı, satır uzunluğu, rol). rol: embd / out / linear / norm."""
    d, f, n_layers = cfg["hidden_size"], cfg["intermediate_size"], cfg["num_hidden_layers"]
    heads = cfg["num_attention_heads"]
    kv = cfg.get("num_key_value_heads", heads)
    kv_dim = d // heads * kv
    out = [("token_embd", VOCAB * d, d, "embd")]
    for i in range(n_layers):
        p = f"blk.{i}"
        out += [
            (f"{p}.attn_norm", d, d, "norm"),
            (f"{p}.attn_q", d * d, d, "linear"),
            (f"{p}.attn_k", kv_dim * d, d, "linear"),
            (f"{p}.attn_v", kv_dim * d, d, "linear"),
            (f"{p}.attn_output", d * d, d, "linear"),
            (f"{p}.ffn_norm", d, d, "norm"),
            (f"{p}.ffn_gate", f * d, d, "linear"),
            (f"{p}.ffn_up", f * d, d, "linear"),
            (f"{p}.ffn_down", d * f, f, "linear"),  # girdi f: satır uzunluğu f
        ]
    out.append(("output_norm", d, d, "norm"))
    if not cfg.get("tie_word_embeddings", False):
        out.append(("output", VOCAB * d, d, "out"))
    return out


def estimate(cfg: dict, fmt: str, embd_type: str | None, out_type: str | None) -> dict:
    d_embd, d_out = DEFAULTS[fmt]
    embd_type, out_type = embd_type or d_embd, out_type or d_out
    if cfg.get("tie_word_embeddings", False):
        embd_type = out_type  # bağlıysa tek tensör, çıkış katmanının tipini alır
    role_type = {"linear": fmt, "norm": "f32", "embd": embd_type, "out": out_type}

    by_role = {"embd": [0, 0], "out": [0, 0], "linear": [0, 0], "norm": [0, 0]}  # [param, bayt]
    for _, n, row, role in tensors(cfg):
        by_role[role][0] += n
        by_role[role][1] += nbytes(n, row, role_type[role])
    tensor_bytes = sum(b for _, b in by_role.values())
    return {
        "types": role_type,
        "by_role": by_role,
        "params": sum(p for p, _ in by_role.values()),
        "tensor_bytes": tensor_bytes,
        "file_bytes": tensor_bytes + OVERHEAD,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--format", required=True, choices=sorted(DEFAULTS))
    ap.add_argument("--embd-type", choices=sorted(TYPES))
    ap.add_argument("--out-type", choices=sorted(TYPES))
    ap.add_argument("--gguf", type=Path, help="gerçek dosyayla karşılaştır")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    r = estimate(cfg, args.format, args.embd_type, args.out_type)
    MiB = 2**20
    print(f"{args.config.name}  biçim={args.format}  tipler={r['types']}")
    for role, (p, b) in r["by_role"].items():
        if p:
            print(f"  {role:7s} {p:>12,} param  {b:>12,} bayt  ({b / r['tensor_bytes']:6.1%})")
    print(f"  toplam  {r['params']:>12,} param  {r['tensor_bytes']:>12,} bayt tensör")
    print(f"  dosya ≈ {r['file_bytes']:,} bayt = {r['file_bytes'] / MiB:.3f} MiB (tensör dışı {OVERHEAD:,})")

    if args.gguf:
        real = args.gguf.stat().st_size
        diff = (r["file_bytes"] - real) / real
        print(f"  gerçek  {real:,} bayt  fark {diff:+.2%}")
        if abs(diff) > 0.02:  # R-1 erken uyarı eşiği
            sys.exit("!! hesap gerçek dosyadan %2'den fazla sapıyor: tensör tiplerini gguf-dump ile kontrol et")


if __name__ == "__main__":
    main()
