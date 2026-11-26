#!/usr/bin/env python3
"""Bir koşuyu eğitir ya da kaldığı yerden devam ettirir (G-06).

Kullanım:
  python scripts/train.py configs/runs/fp-ref.yaml
  python scripts/train.py configs/runs/fp-ref.yaml --out-dir /content/drive/MyDrive/runs/fp-ref --require-gpu A100

Aynı komut tekrar çalıştırılırsa <out-dir>/latest.pt'den devam eder.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bitirme.config import ROOT, load_yaml, resolve  # noqa: E402
from bitirme.train import train  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_config", type=Path)
    p.add_argument("--out-dir", type=Path, default=None, help="varsayılan: runs/<run_id>")
    p.add_argument("--log", type=Path, default=None, help="varsayılan: results/logs/<run_id>.jsonl")
    p.add_argument("--device", default=None, help="varsayılan: cuda varsa cuda, yoksa cpu")
    p.add_argument("--require-gpu", default=None, help='GPU adı bunu içermiyorsa başlama (ör. "A100")')
    p.add_argument("--stop-after-steps", type=int, default=None, help="bu adımda kaydet ve dur (deneme için)")
    args = p.parse_args()

    cfg = load_yaml(resolve(args.run_config))
    out_dir = resolve(args.out_dir) if args.out_dir else ROOT / "runs" / cfg["run_id"]
    log = resolve(args.log) if args.log else ROOT / "results" / "logs" / f"{cfg['run_id']}.jsonl"
    train(cfg, out_dir, log, device=args.device, stop_after_steps=args.stop_after_steps,
          require_gpu=args.require_gpu)


if __name__ == "__main__":
    main()
