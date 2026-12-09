#!/usr/bin/env python3
"""llama.cpp'de perplexity (G-08): llama-perplexity'yi çalıştırıp sonucu JSON'a yazar.

Kullanım:
  python scripts/llama_ppl.py runs/fp-ref/fp-ref-f16.gguf
  python scripts/llama_ppl.py runs/fp-ref/fp-ref-f16.gguf --chunks 200
  python scripts/llama_ppl.py ... --compare results/ppl/fp-ref_test_pt.json   # PyTorch ile farkı yazdır

Komut: llama-perplexity -m <gguf> -f data/fineweb/splits/test.txt -c 512 --no-escape
--no-escape her zaman verilir (PLAN D-09). Süre ölçülür (K-11 için).
Çıktı: results/ppl/<gguf adı>_test_llama.json; ham çıktı yanında .log olarak.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bitirme.config import ROOT, data_paths, resolve  # noqa: E402

LLAMA_DIR = Path(os.environ.get("LLAMA_CPP_DIR", ROOT / "third_party" / "llama.cpp"))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("gguf", type=Path)
    p.add_argument("--ctx", type=int, default=512)
    p.add_argument("--chunks", type=int, default=None, help="yalnız ilk N parça")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--compare", type=Path, default=None, help="PyTorch sonucu (eval_ppl.py çıktısı)")
    args = p.parse_args()

    gguf = resolve(args.gguf)
    exe = LLAMA_DIR / "build" / "bin" / "llama-perplexity"
    cmd = [str(exe), "-m", str(gguf), "-f", str(data_paths()["test_txt"]), "-c", str(args.ctx), "--no-escape"]
    if args.chunks:
        cmd += ["--chunks", str(args.chunks)]
    if args.threads:
        cmd += ["-t", str(args.threads)]

    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.time() - t0
    raw = proc.stdout + proc.stderr

    out = resolve(args.out) if args.out else ROOT / "results" / "ppl" / f"{gguf.stem}_test_llama.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".log").write_text(raw)
    m = re.search(r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)", raw)
    if proc.returncode != 0 or not m:
        sys.exit(f"HATA: llama-perplexity başarısız (çıkış {proc.returncode}); ayrıntı: {out.with_suffix('.log')}")
    chunks = re.search(r"calculating perplexity over (\d+) chunks", raw)

    res = {"engine": "llama.cpp", "ppl": float(m.group(1)), "ppl_err": float(m.group(2)),
           "n_chunks": int(chunks.group(1)) if chunks else None, "n_ctx": args.ctx, "model": str(gguf),
           "gguf_bytes": gguf.stat().st_size, "elapsed_s": round(elapsed, 2), "cmd": cmd[1:]}
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(f"PPL = {res['ppl']:.4f} +/- {res['ppl_err']:.4f}  ({res['n_chunks']} parça, {elapsed:.1f} s)  -> {out}")

    if args.compare:
        pt = json.loads(resolve(args.compare).read_text())
        if pt["n_chunks"] != res["n_chunks"]:
            print(f"UYARI: parça sayıları farklı (PyTorch {pt['n_chunks']}, llama.cpp {res['n_chunks']})")
        diff = (res["ppl"] - pt["ppl"]) / pt["ppl"] * 100
        print(f"PyTorch {pt['ppl']:.4f}  llama.cpp {res['ppl']:.4f}  fark {diff:+.4f} %  (K-08 FP eşiği: < 0,1 %)")


if __name__ == "__main__":
    main()
