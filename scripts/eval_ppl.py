#!/usr/bin/env python3
"""PyTorch'ta perplexity: llama-perplexity ile birebir aynı pencereleme (G-07).

Kullanım:
  python scripts/eval_ppl.py runs/fp-ref/hf
  python scripts/eval_ppl.py runs/fp-ref/hf --chunks 200      # hızlı deneme (llama_ppl.py --chunks ile aynı)

Çıktı: results/ppl/<ad>_pt.json   (ad: HF klasörünün bir üstündeki koşu klasörü)
Pencereleme ayrıntısı: src/bitirme/eval.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bitirme.config import ROOT, data_paths, resolve  # noqa: E402
from bitirme.eval import llamacpp_perplexity, load_tokens  # noqa: E402
from bitirme.model import load_hf  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("hf_dir", type=Path)
    p.add_argument("--split", default="test", choices=["test", "val"])
    p.add_argument("--ctx", type=int, default=512)
    p.add_argument("--chunks", type=int, default=None, help="yalnız ilk N parça")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--act", default=None, choices=["q8_k", "q8_0"],
                   help="doğrusal katman girdilerini llama.cpp CPU gibi kuantize et (yalnız tanı)")
    args = p.parse_args()

    hf = resolve(args.hf_dir)
    model = load_hf(hf, args.device)
    if args.act:
        from bitirme.quant import add_act_quant_hooks
        add_act_quant_hooks(model, args.act)
    tokens = load_tokens(data_paths()[f"{args.split}_bin"])
    t0 = time.time()
    # fp32'de değerlendirilir; llama.cpp'nin F16 ağırlıklarıyla fark ağırlık yuvarlamasından gelir.
    res = llamacpp_perplexity(model, tokens, bos_id=model.config.bos_token_id, n_ctx=args.ctx,
                              batch_size=args.batch, max_chunks=args.chunks, device=args.device, progress=True)
    res.update({"engine": "pytorch", "model": str(hf), "split": args.split, "elapsed_s": round(time.time() - t0, 2),
                "device": args.device, "act": args.act})

    name = hf.parent.name if hf.name.startswith("hf") else hf.name
    suffix = "" if hf.name == "hf" else f"-{hf.name.removeprefix('hf_')}"
    suffix += f"-act{args.act}" if args.act else ""
    suffix += f"-c{args.chunks}" if args.chunks else ""
    out = resolve(args.out) if args.out else ROOT / "results" / "ppl" / f"{name}{suffix}_{args.split}_pt.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(f"PPL = {res['ppl']:.4f}  ({res['n_chunks']} parça, {res['n_scored']} token)  -> {out}")


if __name__ == "__main__":
    main()
