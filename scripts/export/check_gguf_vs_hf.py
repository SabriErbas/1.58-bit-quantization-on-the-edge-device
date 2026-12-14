#!/usr/bin/env python3
"""GGUF dosyasındaki ağırlıkların eğitilen modelle (hf/) birebir aynı olduğunu sınar (G-14).

Eğitim sonunda kaydedilen hf/ klasörü üç değerli modelde kuantize ağırlığı (W_q·γ)
içerir. llama-quantize bunu TQ2_0'a paketler. Bu betik GGUF'u açar, her tensörü
geri sayıya çevirir ve hf/'deki karşılığıyla karşılaştırır. TQ2_0'da fark tam 0
olmalıdır (γ fp16'da birebir temsil edilir, blok ölçeği de fp16).

Kullanım (depo kökünden):
  .venv/bin/python scripts/export/check_gguf_vs_hf.py runs/p01-tq2-lr1e-3/hf \
      runs/p01-tq2-lr1e-3/p01-tq2-lr1e-3-tq2_0.gguf

Çıkış kodu: 0 = bütün tensörler birebir aynı (ya da --max-mismatch-frac içinde); 1 = fark
ya da eksik tensör var.

Q4_K QAT: llama-quantize, bazı (aykırı değerli) bloklarda ölçek/min aramasında bizim min-max
Q4_K'mızdan farklı bir sonuç bulabiliyor. --max-mismatch-frac F, her tensörde farklı eleman
oranı F'yi aşmadıkça bunu kabul eder; asıl ölçüt PyTorch/llama.cpp PPL farkıdır (≤ %0,1).
Not: Q8_0/Q4_0/Q4_K (PTQ) dosyalarında fark 0 OLMAZ; orada yuvarlama hatası beklenir.
Bu betik o biçimlerde farkın büyüklüğünü raporlar ama "kayıpsız" demez.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def load_hf_weights(path: Path) -> dict[str, np.ndarray]:
    """hf/model.safetensors'u float32 numpy dizileri olarak okur.
    Önce numpy ile dener (torch gerekmez); dosya bf16 ise torch'a düşer."""
    try:
        from safetensors.numpy import load_file
        return {k: v.astype(np.float32) for k, v in load_file(path).items()}
    except (TypeError, ValueError):
        from safetensors.torch import load_file
        return {k: v.float().numpy() for k, v in load_file(path).items()}


def rope_permute(w: np.ndarray, n_head: int) -> np.ndarray:
    """convert_hf_to_gguf q/k satırlarını RoPE düzeni için yeniden sıralar (PLAN B-10).
    Karşılaştırmadan önce hf/ tarafına aynı sıralama uygulanır."""
    return w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def hf_to_gguf_names(cfg: dict) -> dict[str, tuple[str, int | None]]:
    """hf/ tensör adı -> (GGUF tensör adı, q/k ise başlık sayısı, değilse None)."""
    n_head = cfg["num_attention_heads"]
    n_kv = cfg.get("num_key_value_heads", n_head)
    names = {
        "model.embed_tokens.weight": ("token_embd.weight", None),
        "model.norm.weight": ("output_norm.weight", None),
    }
    if not cfg.get("tie_word_embeddings", False):
        names["lm_head.weight"] = ("output.weight", None)
    per_layer = {
        "self_attn.q_proj": ("attn_q", n_head),
        "self_attn.k_proj": ("attn_k", n_kv),
        "self_attn.v_proj": ("attn_v", None),
        "self_attn.o_proj": ("attn_output", None),
        "mlp.gate_proj": ("ffn_gate", None),
        "mlp.up_proj": ("ffn_up", None),
        "mlp.down_proj": ("ffn_down", None),
        "input_layernorm": ("attn_norm", None),
        "post_attention_layernorm": ("ffn_norm", None),
    }
    for i in range(cfg["num_hidden_layers"]):
        for hf_part, (gg_part, heads) in per_layer.items():
            names[f"model.layers.{i}.{hf_part}.weight"] = (f"blk.{i}.{gg_part}.weight", heads)
    return names


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("hf_dir", type=Path, help="eğitim sonunda kaydedilen hf/ klasörü")
    p.add_argument("gguf", type=Path, help="llama-quantize çıktısı")
    p.add_argument("--verbose", action="store_true", help="her tensörü ayrı satırda yaz")
    p.add_argument("--max-mismatch-frac", type=float, default=0.0,
                   help="tensör başına izin verilen farklı eleman oranı (varsayılan 0: birebir)")
    args = p.parse_args()

    import gguf  # llama.cpp/gguf-py (setup.sh ile .venv'e kurulu)
    from gguf.quants import dequantize

    cfg = json.loads((args.hf_dir / "config.json").read_text())
    hf = load_hf_weights(args.hf_dir / "model.safetensors")
    names = hf_to_gguf_names(cfg)

    reader = gguf.GGUFReader(str(args.gguf))
    gg = {t.name: t for t in reader.tensors}

    ok, rows = True, []
    missing_gg = [g for g, _ in names.values() if g not in gg]
    extra_gg = sorted(set(gg) - {g for g, _ in names.values()})
    for hf_name, (gg_name, heads) in names.items():
        if hf_name not in hf or gg_name not in gg:
            continue
        want = hf[hf_name]
        if heads is not None:
            want = rope_permute(want, heads)
        t = gg[gg_name]
        got = dequantize(t.data, t.tensor_type).astype(np.float32).reshape(want.shape)
        absd = np.abs(got - want)
        diff = float(absd.max())
        frac = float((absd > 0).mean())
        n_unique = int(np.unique(want).size) if want.ndim == 2 else None
        rows.append((gg_name, t.tensor_type.name, n_unique, diff, frac))

    # Özet: tipe göre tensör sayısı ve en büyük fark
    by_type: dict[str, list] = {}
    for name, typ, n_unique, diff, _ in rows:
        by_type.setdefault(typ, []).append((name, n_unique, diff))
    print(f"GGUF: {args.gguf}  ({args.gguf.stat().st_size:,} bayt)")
    print(f"hf  : {args.hf_dir}  ({len(hf)} tensör)\n")
    print(f"{'tip':8s} {'tensör':>6s} {'farklı değer (hf)':>18s} {'maks. fark':>12s}")
    for typ, items in sorted(by_type.items()):
        uniq = sorted({u for _, u, _ in items if u is not None})
        uniq_txt = ",".join(map(str, uniq)) if uniq else "-"
        print(f"{typ:8s} {len(items):6d} {uniq_txt:>18s} {max(d for _, _, d in items):12.3g}")

    if args.verbose:
        print()
        for name, typ, n_unique, diff, frac in rows:
            print(f"  {name:32s} {typ:7s} farklı={n_unique if n_unique is not None else '-':>5}  fark={diff:.3g}  oran={frac:.3g}")

    worst = [r for r in rows if r[3] != 0.0]
    tol = args.max_mismatch_frac
    if worst:
        over = [r for r in worst if r[4] > tol]
        ok = not over
        print(f"\nFARK VAR: {len(worst)} tensör (tolerans: tensör başına farklı eleman oranı ≤ {tol:g}). İlk 5:")
        for name, typ, _, diff, frac in worst[:5]:
            print(f"  {name}  {typ}  maks. fark {diff:.3g}  farklı eleman oranı {frac:.3g}"
                  f"  {'-> tolerans içinde' if frac <= tol else '-> AŞIYOR'}")
    if missing_gg:
        ok = False
        print(f"\nGGUF'ta eksik tensör: {missing_gg[:5]}{' …' if len(missing_gg) > 5 else ''}")
    if extra_gg:
        print(f"\nGGUF'ta beklenmeyen tensör (bilgi): {extra_gg[:5]}")

    verdict = ("BİREBİR AYNI (kayıpsız)" if not worst else "TOLERANS İÇİNDE") if ok else "FARK VAR / EKSİK"
    print("\nSONUÇ: " + verdict)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
