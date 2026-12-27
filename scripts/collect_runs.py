#!/usr/bin/env python3
"""Tamamlanan tüm eğitim koşularını tek bir results/runs.csv tablosunda toplar (G-22).

Özellikler:
  - results/logs/*.jsonl + results/ppl/*.json + configs/models/*.yaml dosyalarını birleştirir.
  - Kesin bpb hesabı (Denetim E10): test.bin + tokenizer mevcutsa llama-perplexity'nin fiilen
    puanladığı 5620 parçanın ikinci yarısının (1.433.100 token) gerçek UTF-8 bayt/token oranını
    hesaplar (3,395763); değilse manifests/data-fineweb.json değerine düşer.
  - Kesin FLOP hesabı (Denetim E8): 6*(N_linear + N_emb) + 12*L*d*T.
  - RTX 3050 tahmini süresi (PLAN D-16): E-05 ölçümlerinden kalibreli.

Kullanım (depo kökünden):
  .venv/bin/python scripts/collect_runs.py                 # results/runs.csv üretir ve tabloyu basar
  .venv/bin/python scripts/collect_runs.py --include-sweeps  # LR tarama koşularını da ekler
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bitirme.config import ROOT, data_paths, load_yaml, resolve  # noqa: E402
from bitirme.pipeline import read_log, run_status  # noqa: E402

# E-05 (10 Ara, Excalibur RTX 3050 4 GB) ölçülen etkin TFLOP/s değerleri (PLAN §2.1, D-16)
RTX3050_TFLOPS = {
    "iso-f16.yaml": 6.8,
    "iso-q8.yaml": 7.7,
    "iso-q4.yaml": 8.8,
    "iso-q4k.yaml": 8.8,
    "tq2-64m.yaml": 9.3,
    "iso-p65-f16.yaml": 9.3,
    "iso-p65-q4k.yaml": 9.3,
    "fp-50m.yaml": 9.0,
}

COLUMNS = [
    "run_id", "soru", "bicim", "model_yaml", "param_toplam", "param_dogrusal", "param_emb",
    "tohum", "T", "D_N", "lr", "git_commit", "gpu", "egitim_suresi_s", "rtx3050_tahmini_sa",
    "tepe_vram_gb", "flops_per_tok", "toplam_flops", "son_val_loss", "dal_basi_val",
    "ppl_pt_test", "ppl_pt_act_test", "ppl_llama_test", "ppl_fark_pct",
    "bpb_pt", "bpb_llama", "gguf_bayt", "not",
]


def scored_bytes_per_token(n_ctx: int = 512) -> tuple[float, str]:
    """llama-perplexity'nin fiilen puanladığı dilimin (ikinci yarı, 255 tok/parça) UTF-8 bayt/token oranı."""
    paths = data_paths()
    test_bin, tok_model = paths["test_bin"], paths["tokenizer_model"]
    if test_bin.exists() and tok_model.exists():
        import numpy as np
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor(model_file=str(tok_model))
        toks = np.memmap(test_bin, dtype=np.uint16, mode="r")
        n_chunks = len(toks) // n_ctx
        first = n_ctx // 2
        scored_ids: list[int] = []
        for i in range(n_chunks):
            chunk = toks[i * n_ctx:(i + 1) * n_ctx]
            scored_ids.extend(chunk[first + 1:].tolist())
        scored_bytes = len(sp.decode(scored_ids).encode("utf-8"))
        return scored_bytes / len(scored_ids), f"exact_scored({len(scored_ids)} tok, {scored_bytes} B)"
    manifest = json.loads((ROOT / "manifests" / "data-fineweb.json").read_text())
    return float(manifest["tokens"]["test_bytes_per_token"]), "manifest_full_test"


def classify(run_id: str, model_name: str) -> tuple[str, str]:
    """(soru, biçim) etiketi."""
    if run_id.startswith("p0"):
        return "pilot-LR", model_name.removesuffix(".yaml")
    if run_id.startswith("fp-ref"):
        return "M1-ref", "F16"
    if run_id.startswith("iso-p65-f16"):
        return "AS1-iso-param", "F16"
    if run_id.startswith("iso-p65-q4k"):
        return "AS1-iso-param", "Q4_K"
    if run_id.startswith("a2-tq2-paretoq"):
        return "AS2-QAT-ParetoQ", "TQ2_0"
    if run_id.startswith("a2-tq2-qat"):
        return "AS2-QAT-WSD", "TQ2_0"
    if run_id.startswith("iso-f16"):
        return "AS1-iso-byte", "F16"
    if run_id.startswith("iso-q8"):
        return "AS1-iso-byte", "Q8_0"
    if run_id.startswith("iso-q4k"):
        return "AS1-iso-byte", "Q4_K"
    if run_id.startswith("iso-q4"):
        return "AS1-iso-byte", "Q4_0"
    if run_id.startswith("iso-tq2"):
        return "AS1-iso-byte", "TQ2_0"
    if run_id.startswith("fp-50m"):
        return "ek-50m", "F16"
    return "diger", model_name.removesuffix(".yaml")


def load_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def find_ppl(run_id: str, bicim: str) -> dict:
    """run_id için PyTorch, aktivasyonlu PyTorch ve llama.cpp PPL dosyalarını bulur."""
    ppl_dir = ROOT / "results" / "ppl"
    pt = load_json(ppl_dir / f"{run_id}_test_pt.json")
    act_tag = "q8_k" if bicim in ("Q4_K", "TQ2_0") else ("q8_0" if bicim in ("Q8_0", "Q4_0") else None)
    pt_act = load_json(ppl_dir / f"{run_id}-act{act_tag}_test_pt.json") if act_tag else None
    fmt_tag = bicim.lower()
    llama = load_json(ppl_dir / f"{run_id}-{fmt_tag}_test_llama.json")
    return {"pt": pt, "pt_act": pt_act, "llama": llama}


EXTRA_PTQ_FORMATS = ("q8_0", "q4_0", "q4_k", "tq2_0")


def bpb(ppl: float | None, bpt: float) -> float | None:
    if ppl is None or ppl <= 0:
        return None
    return math.log(ppl) / (math.log(2.0) * bpt)


def collect(include_sweeps: bool = False) -> tuple[list[dict], float, str]:
    bpt, bpt_src = scored_bytes_per_token()
    rows: list[dict] = []
    for log_path in sorted((ROOT / "results" / "logs").glob("*.jsonl")):
        rid = log_path.stem
        if rid.startswith("e05-"):
            continue
        if not include_sweeps and rid.startswith("p0"):
            continue
        st = run_status(ROOT / "results", rid)
        if st.state != "bitti":
            continue
        recs = read_log(log_path)
        meta = next((r for r in recs if r.get("type") == "meta"), {})
        cfg = meta.get("cfg", {})
        tr = cfg.get("train", {})
        params = meta.get("params", {})
        model_rel = cfg.get("model", "")
        model_name = Path(model_rel).name
        mcfg = load_yaml(resolve(model_rel)) if model_rel and resolve(model_rel).exists() else {}

        L = int(mcfg.get("num_hidden_layers", 0))
        d = int(mcfg.get("hidden_size", 0))
        ctx = int(tr.get("ctx", 512))
        n_tot = int(params.get("total", 0))
        n_lin = int(params.get("linear", 0))
        n_emb = int(params.get("embedding", 0))
        n_no_norm = n_lin + n_emb + int(params.get("output", 0))
        fpt = 6 * n_no_norm + 12 * L * d * ctx if L and d else 0

        # Dallanmalarda fiilen yeni eğitilen token sayısı (toplam değil dal uzunluğu)
        branch = next((r for r in recs if r.get("type") == "branch"), None)
        end_rec = [r for r in recs if r.get("type") == "end"][-1]
        total_tok = int(end_rec.get("tokens", tr.get("tokens", 0)))
        trained_tok = total_tok - int(branch["tokens"]) if branch else total_tok
        tot_flops = fpt * trained_tok if fpt else 0

        tflops_3050 = RTX3050_TFLOPS.get(model_name)
        est_3050_h = (tot_flops / (tflops_3050 * 1e12) / 3600.0) if (tot_flops and tflops_3050) else None

        soru, bicim = classify(rid, model_name)
        ppls = find_ppl(rid, bicim)
        pt_ppl = ppls["pt"]["ppl"] if ppls["pt"] else None
        act_ppl = ppls["pt_act"]["ppl"] if ppls["pt_act"] else None
        ll_ppl = ppls["llama"]["ppl"] if ppls["llama"] else None
        gguf_bytes = ppls["llama"].get("gguf_bytes") if ppls["llama"] else None

        ref_pt = act_ppl if act_ppl is not None else pt_ppl
        diff_pct = ((ll_ppl - ref_pt) / ref_pt * 100.0) if (ll_ppl and ref_pt) else None

        # TinyStories (fp-ref) için FineWeb bpb hesaplama
        use_bpt = bpt if soru != "M1-ref" else None
        bval = next((r["val_loss"] for r in recs if r.get("type") == "val" and r.get("branch_start")), None)
        git = meta.get("git", {})
        commit = git.get("commit", "")[:7] + ("*" if git.get("dirty") else "")

        note_parts = []
        if rid == "iso-f16":
            note_parts.append("eski Kaplan LR=1e-3 (yerine iso-f16-lr3e-3)")
        if branch and branch.get("reset_opt"):
            note_parts.append(f"ParetoQ reset (src_step={branch.get('src_step')})")
        elif branch:
            note_parts.append(f"WSD dal (src_step={branch.get('step')})")
        if soru in ("AS1-iso-byte", "AS1-iso-param") and bicim in ("Q8_0", "Q4_0") and ll_ppl is None:
            note_parts.append("PTQ GGUF + llama PPL bekleniyor")

        rows.append({
            "run_id": rid,
            "soru": soru,
            "bicim": bicim,
            "model_yaml": model_name,
            "param_toplam": n_tot,
            "param_dogrusal": n_lin,
            "param_emb": n_emb,
            "tohum": cfg.get("seed", ""),
            "T": trained_tok,
            "D_N": f"{trained_tok / n_tot:.2f}" if n_tot else "",
            "lr": f"{st.lr:.2e}" if st.lr is not None else "",
            "git_commit": commit,
            "gpu": st.gpu or "",
            "egitim_suresi_s": f"{st.seconds:.1f}" if st.seconds is not None else "",
            "rtx3050_tahmini_sa": f"{est_3050_h:.2f}" if est_3050_h is not None else "",
            "tepe_vram_gb": f"{st.max_mem_gb:.2f}" if st.max_mem_gb is not None else "",
            "flops_per_tok": fpt,
            "toplam_flops": f"{tot_flops:.3e}" if tot_flops else "",
            "son_val_loss": f"{st.last_val:.4f}" if st.last_val is not None else "",
            "dal_basi_val": f"{bval:.4f}" if bval is not None else "",
            "ppl_pt_test": f"{pt_ppl:.4f}" if pt_ppl is not None else "",
            "ppl_pt_act_test": f"{act_ppl:.4f}" if act_ppl is not None else "",
            "ppl_llama_test": f"{ll_ppl:.4f}" if ll_ppl is not None else "",
            "ppl_fark_pct": f"{diff_pct:+.4f}" if diff_pct is not None else "",
            "bpb_pt": f"{bpb(pt_ppl, use_bpt):.4f}" if (pt_ppl and use_bpt) else "",
            "bpb_llama": f"{bpb(ll_ppl, use_bpt):.4f}" if (ll_ppl and use_bpt) else "",
            "gguf_bayt": gguf_bytes if gguf_bytes is not None else "",
            "not": "; ".join(note_parts),
        })

        # Aynı gövdeden PTQ ile üretilmiş ek GGUF ölçümleri (ör. iso-p65-f16 -> q8_0, q4_0, tq2_0)
        ppl_dir = ROOT / "results" / "ppl"
        for fmt_tag in EXTRA_PTQ_FORMATS:
            if fmt_tag == bicim.lower():
                continue
            extra = load_json(ppl_dir / f"{rid}-{fmt_tag}_test_llama.json")
            if not extra:
                continue
            ex_ppl = extra["ppl"]
            ex_bytes = extra.get("gguf_bytes")
            base_ppl = ll_ppl or pt_ppl
            ex_note = f"PTQ (kaynak: {rid}"
            if base_ppl:
                ex_note += f"; {bicim}'ya {(ex_ppl - base_ppl) / base_ppl * 100.0:+.2f}%"
            ex_note += ")"
            rows.append({
                "run_id": f"{rid}-{fmt_tag}",
                "soru": f"{soru}-PTQ",
                "bicim": fmt_tag.upper(),
                "model_yaml": model_name,
                "param_toplam": n_tot,
                "param_dogrusal": n_lin,
                "param_emb": n_emb,
                "tohum": cfg.get("seed", ""),
                "T": trained_tok,
                "D_N": f"{trained_tok / n_tot:.2f}" if n_tot else "",
                "lr": f"{st.lr:.2e}" if st.lr is not None else "",
                "git_commit": commit,
                "gpu": "",
                "egitim_suresi_s": "",
                "rtx3050_tahmini_sa": "",
                "tepe_vram_gb": "",
                "flops_per_tok": fpt,
                "toplam_flops": "",
                "son_val_loss": "",
                "dal_basi_val": "",
                "ppl_pt_test": "",
                "ppl_pt_act_test": "",
                "ppl_llama_test": f"{ex_ppl:.4f}",
                "ppl_fark_pct": "",
                "bpb_pt": "",
                "bpb_llama": f"{bpb(ex_ppl, use_bpt):.4f}" if use_bpt else "",
                "gguf_bayt": ex_bytes if ex_bytes is not None else "",
                "not": ex_note,
            })
    return rows, bpt, bpt_src


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "runs.csv")
    ap.add_argument("--include-sweeps", action="store_true")
    args = ap.parse_args()

    rows, bpt, bpt_src = collect(include_sweeps=args.include_sweeps)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)

    print(f"Yazıldı: {args.out} ({len(rows)} satır | bpb paydası: {bpt:.6f} bayt/token [{bpt_src}])\n")
    hdr = f"{'run_id':26s} {'soru':17s} {'biçim':6s} {'N(M)':>6s} {'lr':>8s} {'val':>7s} {'PT PPL':>8s} {'LL PPL':>10s} {'bpb':>7s} {'GGUF MB':>8s}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        nm = f"{r['param_toplam']/1e6:.2f}" if r["param_toplam"] else "-"
        gb = f"{r['gguf_bayt']/1e6:.2f}" if r["gguf_bayt"] else "-"
        bp = r["bpb_llama"] or r["bpb_pt"] or "-"
        print(f"{r['run_id']:26s} {r['soru']:17s} {r['bicim']:6s} {nm:>6s} {r['lr']:>8s} "
              f"{r['son_val_loss'] or '-':>7s} {r['ppl_pt_test'] or '-':>8s} {r['ppl_llama_test'] or '-':>10s} "
              f"{bp:>7s} {gb:>8s}")


if __name__ == "__main__":
    main()
