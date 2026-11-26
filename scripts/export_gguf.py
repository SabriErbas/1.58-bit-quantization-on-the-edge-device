#!/usr/bin/env python3
"""Eğitilmiş modeli F16 GGUF'a aktarır (G-05).

Kullanım:
  python scripts/export_gguf.py runs/fp-ref                     # runs/fp-ref/hf -> runs/fp-ref/fp-ref-f16.gguf
  python scripts/export_gguf.py runs/fp-ref --ckpt ckpt_0.90.pt # önce kontrol noktasını HF'ye çevirir

Biçimlere (Q8_0, Q4_0, TQ2_0) kuantizasyon G-14'te bu betiğe eklenecek; o
adımda embedding ve çıkış katmanının tipi llama-quantize'a açıkça verilecek (K-01).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bitirme.config import ROOT, resolve  # noqa: E402
from bitirme.train import checkpoint_to_hf  # noqa: E402

LLAMA_DIR = Path(os.environ.get("LLAMA_CPP_DIR", ROOT / "third_party" / "llama.cpp"))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path, help="ör. runs/fp-ref")
    p.add_argument("--ckpt", default=None, help="run_dir içindeki kontrol noktası; verilirse hf_<ad>/ üretilir")
    p.add_argument("--out", type=Path, default=None, help="varsayılan: <run_dir>/<ad>-f16.gguf")
    args = p.parse_args()

    run_dir = resolve(args.run_dir)
    name = run_dir.name
    if args.ckpt:
        stem = Path(args.ckpt).stem
        hf = checkpoint_to_hf(run_dir / args.ckpt, run_dir / f"hf_{stem}")
        name = f"{name}-{stem}"
    else:
        hf = run_dir / "hf"
    if not (hf / "config.json").exists():
        sys.exit(f"HATA: {hf} yok; eğitim bitmemiş olabilir (ya da --ckpt ver)")

    out = resolve(args.out) if args.out else run_dir / f"{name}-f16.gguf"
    subprocess.run([sys.executable, str(LLAMA_DIR / "convert_hf_to_gguf.py"), str(hf),
                    "--outtype", "f16", "--outfile", str(out)], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"{out}  ({out.stat().st_size / 2**20:.2f} MiB)")


if __name__ == "__main__":
    main()
