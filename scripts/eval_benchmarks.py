#!/usr/bin/env python3
"""GGUF modellerinde Paket B + SciQ benchmark değerlendirmesi (SABRI_GOREVLER Madde 4).

Her GGUF dosyasını src/bitirme/gguf_load.py ile GPU'ya kayıpsız yükler, llama.cpp'nin
aktivasyon kuantizasyonu kancalarını (q8_k / q8_0) otomatik ekler ve seçilen görevleri koşar.

Kullanım (depo kökünden):
  .venv/bin/python scripts/eval_benchmarks.py runs/iso-tq2/iso-tq2-tq2_0.gguf
  .venv/bin/python scripts/eval_benchmarks.py --all                     # mevcut tüm ana GGUF'lar
  .venv/bin/python scripts/eval_benchmarks.py --all --only-missing      # yalnız eksik modeller/görevler
  .venv/bin/python scripts/eval_benchmarks.py model.gguf --tasks piqa,arc_easy --template-style qa
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import sentencepiece as spm
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bitirme.benchmarks import ALL_TASKS, run_task  # noqa: E402
from bitirme.config import ROOT, data_paths, resolve  # noqa: E402
from bitirme.gguf_load import load_gguf  # noqa: E402

OUT_DIR = ROOT / "results" / "benchmarks"

# Varsayılan değerlendirme listesi (AS1 iso-byte + AS1 iso-param + AS2 QAT dalları, 2 tohum)
DEFAULT_GGUFS = [
    # AS1 iso-byte (~16,6 MB)
    "runs/iso-f16-lr3e-3/iso-f16-lr3e-3-f16.gguf",
    "runs/iso-f16-lr3e-3-s2/iso-f16-lr3e-3-s2-f16.gguf",
    "runs/iso-q8/iso-q8-q8_0.gguf",
    "runs/iso-q8-lr1e-3-s2/iso-q8-lr1e-3-s2-q8_0.gguf",
    "runs/iso-q4-lr1.5e-3/iso-q4-lr1.5e-3-q4_0.gguf",
    "runs/iso-q4-lr1.5e-3-s2/iso-q4-lr1.5e-3-s2-q4_0.gguf",
    "runs/iso-q4k-lr1.5e-3/iso-q4k-lr1.5e-3-q4_k.gguf",
    "runs/iso-q4k-lr1.5e-3-s2/iso-q4k-lr1.5e-3-s2-q4_k.gguf",
    "runs/iso-tq2/iso-tq2-tq2_0.gguf",
    "runs/iso-tq2-lr1e-3-s2/iso-tq2-lr1e-3-s2-tq2_0.gguf",
    # AS1 iso-param (64,5 M)
    "runs/iso-p65-f16-lr2e-3/iso-p65-f16-lr2e-3-f16.gguf",
    "runs/iso-p65-f16-lr2e-3-s2/iso-p65-f16-lr2e-3-s2-f16.gguf",
    "runs/iso-p65-f16-lr2e-3/iso-p65-f16-lr2e-3-q8_0.gguf",
    "runs/iso-p65-f16-lr2e-3-s2/iso-p65-f16-lr2e-3-s2-q8_0.gguf",
    "runs/iso-p65-f16-lr2e-3/iso-p65-f16-lr2e-3-q4_0.gguf",
    "runs/iso-p65-f16-lr2e-3-s2/iso-p65-f16-lr2e-3-s2-q4_0.gguf",
    "runs/iso-p65-f16-lr2e-3/iso-p65-f16-lr2e-3-q4_k.gguf",
    "runs/iso-p65-f16-lr2e-3-s2/iso-p65-f16-lr2e-3-s2-q4_k.gguf",
    "runs/iso-p65-q4k-lr2e-3/iso-p65-q4k-lr2e-3-q4_k.gguf",
    "runs/iso-p65-q4k-lr2e-3-s2/iso-p65-q4k-lr2e-3-s2-q4_k.gguf",
    # AS2 QAT dalları (64,5 M TQ2_0)
    "runs/a2-tq2-qat-lr2e-3/a2-tq2-qat-lr2e-3-tq2_0.gguf",
    "runs/a2-tq2-qat-lr2e-3-s2/a2-tq2-qat-lr2e-3-s2-tq2_0.gguf",
    "runs/a2-tq2-paretoq-lr2e-3/a2-tq2-paretoq-lr2e-3-tq2_0.gguf",
    "runs/a2-tq2-paretoq-lr2e-3-s2/a2-tq2-paretoq-lr2e-3-s2-tq2_0.gguf",
]


def write_summary_csv(out_dir: Path = OUT_DIR) -> Path | None:
    files = sorted(p for p in out_dir.glob("*.json"))
    if not files:
        return None
    rows = []
    for p in files:
        d = json.loads(p.read_text(encoding="utf-8"))
        t = d.get("tasks", {})
        info = d.get("model_info", {})
        row = {
            "model": p.stem,
            "weight_type": info.get("weight_type", ""),
            "act_quant": info.get("act_quant") or "none",
            "n_params": info.get("n_params", ""),
            "gguf_bytes": info.get("gguf_bytes", ""),
            "template_style": d.get("template_style", ""),
            "wt103_bpb": t.get("wikitext103", {}).get("bpb", ""),
            "wt103_bpb_ci": t.get("wikitext103", {}).get("bpb_ci95", ""),
            "blimp_acc": t.get("blimp", {}).get("acc", ""),
            "blimp_ci": t.get("blimp", {}).get("acc_ci95", ""),
            "blimp_margin": t.get("blimp", {}).get("margin_nats", ""),
            "lambada_ppl": t.get("lambada", {}).get("ppl", ""),
            "lambada_acc": t.get("lambada", {}).get("acc", ""),
            "lambada_acc_ci": t.get("lambada", {}).get("acc_ci95", ""),
            "hellaswag_acc_norm": t.get("hellaswag", {}).get("acc_norm", ""),
            "hellaswag_ci": t.get("hellaswag", {}).get("acc_norm_ci95", ""),
            "hellaswag_gold_bpb": t.get("hellaswag", {}).get("gold_bpb", ""),
            "piqa_acc_norm": t.get("piqa", {}).get("acc_norm", ""),
            "piqa_ci": t.get("piqa", {}).get("acc_norm_ci95", ""),
            "piqa_gold_bpb": t.get("piqa", {}).get("gold_bpb", ""),
            "arc_easy_acc_norm": t.get("arc_easy", {}).get("acc_norm", ""),
            "arc_easy_ci": t.get("arc_easy", {}).get("acc_norm_ci95", ""),
            "arc_easy_gold_bpb": t.get("arc_easy", {}).get("gold_bpb", ""),
            "sciq_sup_acc_norm": t.get("sciq_support", {}).get("acc_norm", ""),
            "sciq_sup_ci": t.get("sciq_support", {}).get("acc_norm_ci95", ""),
            "sciq_sup_gold_bpb": t.get("sciq_support", {}).get("gold_bpb", ""),
            "sciq_nosup_acc_norm": t.get("sciq_nosupport", {}).get("acc_norm", ""),
            "sciq_nosup_ci": t.get("sciq_nosupport", {}).get("acc_norm_ci95", ""),
            "sciq_nosup_gold_bpb": t.get("sciq_nosupport", {}).get("gold_bpb", ""),
        }
        rows.append(row)
    csv_path = out_dir / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return csv_path


def _brief_metric(task: str, res: dict) -> str:
    if task == "wikitext103":
        return f"bpb={res['bpb']:.4f}±{res['bpb_ci95']:.4f}  ppl={res['ppl']:.2f}"
    if task == "blimp":
        return f"acc={res['acc']*100:.2f}%±{res['acc_ci95']*100:.2f}%  marj={res['margin_nats']:+.3f}"
    if task == "lambada":
        return f"ppl={res['ppl']:.2f}  acc={res['acc']*100:.2f}%±{res['acc_ci95']*100:.2f}%"
    return (f"acc={res['acc']*100:.2f}%  acc_norm={res['acc_norm']*100:.2f}%±{res['acc_norm_ci95']*100:.2f}%  "
            f"gold_bpb={res['gold_bpb']:.4f}  p_gold={res['gold_prob_norm']*100:.2f}%")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ggufs", nargs="*", type=Path, help="değerlendirilecek .gguf dosyaları")
    p.add_argument("--all", action="store_true", help="DEFAULT_GGUFS listesindeki mevcut tüm GGUF'ları koş")
    p.add_argument("--tasks", default=",".join(ALL_TASKS), help=f"virgülle ayrılmış görevler (varsayılan: tümü)")
    p.add_argument("--template-style", default="base_opt", choices=["base_opt", "natural", "qa"],
                   help="PIQA/ARC/SciQ bağlam biçimi (varsayılan: base_opt)")
    p.add_argument("--max-items", type=int, default=None, help="hızlı test için görev başına en çok N örnek")
    p.add_argument("--only-missing", action="store_true", help="sonuç dosyasında zaten olan görevleri atla")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--act", default="auto", help="aktivasyon kuantizasyonu: auto | none | q8_k | q8_0")
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args()

    paths: list[Path] = [resolve(g) for g in args.ggufs]
    if args.all:
        for rel in DEFAULT_GGUFS:
            cand = ROOT / rel
            if cand.exists() and cand not in paths:
                paths.append(cand)
    if not paths:
        sys.exit("HATA: en az bir .gguf ver ya da --all kullan")

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    sp = spm.SentencePieceProcessor(model_file=str(data_paths()["tokenizer_model"]))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for idx, gpath in enumerate(paths, 1):
        out_json = args.out_dir / f"{gpath.stem}.json"
        existing = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {}
        done_tasks = existing.get("tasks", {}) if (args.only_missing and existing.get("template_style") == args.template_style) else {}
        todo = [t for t in tasks if t not in done_tasks]
        if not todo:
            print(f"[{idx}/{len(paths)}] [atlandı] {gpath.stem} (tüm görevler mevcut)")
            continue

        print(f"\n[{idx}/{len(paths)}] Yükleniyor: {gpath.name} ({args.device})")
        t_load = time.time()
        model, info = load_gguf(gpath, device=args.device, act_quant=args.act)
        print(f"    tip={info['weight_type']}  act={info['act_quant']}  "
              f"N={info['n_params']/1e6:.2f}M  boyut={info['gguf_bytes']/1e6:.2f} MB  ({time.time()-t_load:.1f}s)")

        task_results = dict(existing.get("tasks", {})) if args.only_missing else {}
        for task in todo:
            t0 = time.time()
            res = run_task(task, model, sp, device=args.device,
                           template_style=args.template_style, max_items=args.max_items)
            res["elapsed_s"] = round(time.time() - t0, 2)
            task_results[task] = res
            print(f"    {task:15s}  {_brief_metric(task, res)}  ({res['elapsed_s']:.1f}s)", flush=True)

        payload = {
            "model_stem": gpath.stem,
            "template_style": args.template_style,
            "max_items": args.max_items,
            "device": args.device,
            "model_info": info,
            "tasks": task_results,
        }
        out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        del model
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    csv_p = write_summary_csv(args.out_dir)
    if csv_p:
        print(f"\nÖzet CSV yazıldı: {csv_p}")


if __name__ == "__main__":
    main()
