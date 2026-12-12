#!/usr/bin/env python3
"""Bir kolun eğitim akışı: LR taraması -> (uçtaysa dur) -> tam eğitim -> (q4) Q4_K QAT -> PyTorch PPL.

Colab defteri (colab_train.ipynb) aynı işi src/bitirme/pipeline.py'yi çağırarak yapar; bu betik
yerelde (ör. RTX 3050) aynı akışı koşturmak ve durumu görmek içindir.

Kullanım (depo kökünden):
  python scripts/pipeline.py q4 --root ~/bitirme-colab --dry-run     # ne yapılacak, hiçbir şey koşmaz
  python scripts/pipeline.py q4 --root ~/bitirme-colab               # tarama -> tam -> QAT -> PPL
  python scripts/pipeline.py q4 --root ~/bitirme-colab --ek-lr 3e-4  # uç uyarısından sonra
  python scripts/pipeline.py q4 --root ~/bitirme-colab --summary     # tablo + grafik

--root altında runs/, logs/, configs/, ppl/ klasörleri kullanılır (Colab'daki Drive düzeni).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bitirme.pipeline import ARMS, LREdgeStop, PipelineError, package, run_arm, summary  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("kol", choices=sorted(ARMS))
    p.add_argument("--root", type=Path, required=True, help="runs/, logs/, configs/, ppl/ klasörlerinin kökü")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--grid", default="", help="LR ızgarası (boş = kolun varsayılanı)")
    p.add_argument("--ek-lr", default="", help="ızgaraya eklenecek LR'ler (uç uyarısından sonra)")
    p.add_argument("--no-full", action="store_true", help="taramadan sonra dur")
    p.add_argument("--no-qat", action="store_true", help="q4'te Q4_K QAT dalını koşturma")
    p.add_argument("--no-ppl", action="store_true")
    p.add_argument("--micro-batch", type=int, default=0, help="0 = GPU'ya göre otomatik / config")
    p.add_argument("--require-gpu", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--ppl-chunks", type=int, default=None, help="hızlı deneme için yalnız ilk N parça")
    p.add_argument("--dry-run", action="store_true", help="hiçbir şey koşturmadan yapılacakları yaz")
    p.add_argument("--summary", action="store_true", help="yalnız özet tablo ve grafik")
    p.add_argument("--package", action="store_true", help="kolun log/ppl/config dosyalarını zip'le")
    a = p.parse_args()

    if a.summary:
        summary(a.root, a.kol)
        return 0
    if a.package:
        package(a.root, a.kol)
        return 0
    try:
        run_arm(a.kol, a.root, seed=a.seed, grid=a.grid or None, extra=a.ek_lr or None, full=not a.no_full,
                qat=not a.no_qat, micro_batch=a.micro_batch, require_gpu=a.require_gpu, device=a.device,
                dry_run=a.dry_run, ppl=not a.no_ppl, ppl_chunks=a.ppl_chunks)
    except LREdgeStop as e:
        print(f"\n*** UÇ UYARISI ***\n{e}", file=sys.stderr)
        return 2
    except PipelineError as e:
        print(f"\n*** HATA ***\n{e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
