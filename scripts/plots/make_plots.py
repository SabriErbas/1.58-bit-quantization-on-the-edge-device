#!/usr/bin/env python3
"""Tez grafiklerini results/runs.csv, logs, benchmarks ve raspi-a verilerinden üretir (PLAN G-27).

Üretilen grafikler (results/figures/):
  1) 01_iso_byte_pareto.png     AS1 iso-byte (~16,6 MB, 2 tohum ort. ± aralık) ve N–bpb eğrisi
  2) 02_as2_egitim_yontemleri.png  AS2 (64,5M): sıfırdan vs WSD QAT vs ParetoQ QAT vs BF16 tavan (2 tohum)
  3) 03_ogrenme_egrileri.png    Ana kolların doğrulama kaybı eğrileri (2 tohum, WSD faz etiketli)
  4) 04_iso_param_pareto.png    AS1 iso-param (64,5M, 2 tohum): boyut–kalite eğrisi (Q4_K PTQ/QAT dahil) ve ΔPPL %
  5) 05_downstream_benchmarks.png  Paket B + SciQ (2 tohum ort. ± aralık): WT103, BLiMP, LAMBADA, MC görevleri
  6) 06_raspi_pareto.png        Raspberry Pi 3 B+ (raspi-a): kalite (bpb) – hız (tg256 tok/s) & tepe RAM Pareto

Kullanım (depo kökünden):
  .venv/bin/python scripts/plots/make_plots.py
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

OUT_DIR = ROOT / "results" / "figures"
LOGS_DIR = ROOT / "results" / "logs"
RUNS_CSV = ROOT / "results" / "runs.csv"
BENCH_CSV = ROOT / "results" / "benchmarks" / "summary.csv"
# Göreli yol çalışma dizinine göredir: DEVICE_CSV=results/device/raspi-a-molali/summary.csv
DEVICE_CSV = Path(os.environ.get("DEVICE_CSV", ROOT / "results" / "device" / "raspi-a" / "summary.csv"))

# Temiz, renk-körlüğü dostu palet (Okabe-Ito türevi)
COLORS = {
    "F16": "#64748b",
    "Q8_0": "#2563eb",
    "Q4_0": "#0891b2",
    "Q4_K_PTQ": "#10b981",
    "Q4_K": "#059669",
    "TQ2_0": "#ea580c",
    "P65-F16": "#1e293b",
    "WSD-QAT": "#d97706",
    "ParetoQ": "#9333ea",
}


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.edgecolor": "#666666",
        "axes.labelcolor": "#191919",
        "xtick.color": "#444444",
        "ytick.color": "#444444",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def clean_ax(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def load_runs() -> dict[str, dict]:
    with RUNS_CSV.open(encoding="utf-8") as f:
        return {row["run_id"]: row for row in csv.DictReader(f)}


def load_csv_by(path: Path, key: str) -> dict[str, dict]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        return {row[key]: row for row in csv.DictReader(f)}


def read_vals(run_id: str) -> list[tuple[int, float, float]]:
    """[(step, tokens_billion, val_loss), ...]"""
    p = LOGS_DIR / f"{run_id}.jsonl"
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("type") == "val":
            out.append((int(r["step"]), float(r.get("tokens", 0)) / 1e9, float(r["val_loss"])))
    return out


def fval(row: dict | None, key: str) -> float | None:
    if not row:
        return None
    v = row.get(key, "")
    return float(v) if v else None


def mean_half_range(vals: list[float]) -> tuple[float, float]:
    """Ortalama ve yarı-aralık ((max - min) / 2); 2 tohum için ± yayılım çubuğu."""
    mean = sum(vals) / len(vals)
    half = (max(vals) - min(vals)) / 2.0 if len(vals) > 1 else 0.0
    return mean, half


def arm_metric(runs: dict[str, dict], ids: list[str], key: str, fallback: str | None = None) -> tuple[float | None, float, int]:
    """Belirli koşu listesi için (ortalama, yarı-aralık, n_tohum) döndürür."""
    vals = [fval(runs.get(r), key) for r in ids]
    vals = [v for v in vals if v is not None]
    if not vals and fallback:
        vals = [fval(runs.get(r), fallback) for r in ids]
        vals = [v for v in vals if v is not None]
    if not vals:
        return None, 0.0, 0
    m, h = mean_half_range(vals)
    return m, h, len(vals)


def plot_iso_byte_pareto(runs: dict[str, dict]) -> Path:
    """Şekil 1: AS1 iso-byte (~16,6 MB, 2 tohum) çubuk grafik + N vs bpb."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.7), gridspec_kw={"width_ratios": [1.15, 1.0]})
    for ax in (ax1, ax2):
        clean_ax(ax)

    arms = [
        ("F16\n(8,3M)", ["iso-f16-lr3e-3", "iso-f16-lr3e-3-s2"], "F16"),
        ("Q8_0\n(15,5M)", ["iso-q8", "iso-q8-lr1e-3-s2"], "Q8_0"),
        ("Q4_0\n(29,4M)", ["iso-q4-lr1.5e-3", "iso-q4-lr1.5e-3-s2"], "Q4_0"),
        ("Q4_K QAT\n(29,4M)", ["iso-q4k-lr1.5e-3", "iso-q4k-lr1.5e-3-s2"], "Q4_K"),
        ("TQ2_0 QAT\n(64,5M)", ["iso-tq2", "iso-tq2-lr1e-3-s2"], "TQ2_0"),
    ]
    xs, heights, errs, colors, tags = [], [], [], [], []
    for i, (label, ids, fmt) in enumerate(arms):
        val, half, n = arm_metric(runs, ids, "bpb_llama", fallback="bpb_pt")
        if val is None:
            continue
        xs.append(i)
        heights.append(val)
        errs.append(half)
        colors.append(COLORS[fmt])
        tags.append(f"{val:.3f}")

    bars = ax1.bar(xs, heights, width=0.58, color=colors, edgecolor="white", linewidth=1.2, zorder=3)
    ax1.errorbar(xs, heights, yerr=errs, fmt="none", ecolor="#111111", elinewidth=1.4, capsize=4, zorder=4)
    for b, e, t in zip(bars, errs, tags):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + e + 0.008, t,
                 ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#191919")
    ax1.set_xticks(range(len(arms)))
    ax1.set_xticklabels([a[0] for a in arms])
    ax1.set_ylim(0.95, 1.25)
    ax1.set_ylabel("Test bits-per-byte (bpb, llama.cpp)  ↓ daha iyi")
    ax1.set_title("AS1 İso-byte (~16,6 MB · 2 tohum ort. ± aralık)", loc="left", fontsize=10.8, fontweight="bold")

    # Sağ panel: Parametre (M) vs bpb — iso-byte eğrisi + 64,5M iso-param kontrolü
    px, py = [], []
    for label, ids, fmt in arms:
        val, half, _ = arm_metric(runs, ids, "bpb_llama", fallback="bpb_pt")
        r0 = runs.get(ids[0])
        if val is None or not r0:
            continue
        n_m = float(r0["param_toplam"]) / 1e6
        name = label.split("\n")[0].replace(" QAT", "")
        px.append(n_m)
        py.append(val)
        ax2.errorbar(n_m, val, yerr=half, fmt="o", markersize=8.5, color=COLORS[fmt],
                     markeredgecolor="white", markeredgewidth=1.2, ecolor="#333333", capsize=3, zorder=4)
        offset = (0, 9) if name != "Q4_K" else (0, -15)
        ax2.annotate(name, (n_m, val), xytext=offset, textcoords="offset points",
                     ha="center", fontsize=8.5, color="#222222", fontweight="bold")
    ax2.plot(px, py, color="#94a3b8", linewidth=1.3, linestyle="--", zorder=2, label="İso-byte (~16,6 MB)")

    b65, _, _ = arm_metric(runs, ["iso-p65-f16-lr2e-3", "iso-p65-f16-lr2e-3-s2"], "bpb_llama", fallback="bpb_pt")
    btq, _, _ = arm_metric(runs, ["iso-tq2", "iso-tq2-lr1e-3-s2"], "bpb_llama", fallback="bpb_pt")
    if b65 and btq:
        n65 = 64.5
        ax2.scatter(n65, b65, s=120, color=COLORS["P65-F16"], marker="*", zorder=5,
                    label="İso-param BF16 (129 MB)")
        ax2.plot([n65, n65], [b65, btq], color="#64748b", linestyle=":", linewidth=1.5, zorder=3)
        ax2.annotate(f"64,5M BF16\n({b65:.3f} bpb)", (n65, b65), xytext=(-10, 0),
                     textcoords="offset points", ha="right", va="center",
                     fontsize=8.5, fontweight="bold", color=COLORS["P65-F16"])
        ax2.annotate(f"Δ = +{btq - b65:.3f} bpb\n(7,7× küçük dosya)", (n65, (b65 + btq) / 2),
                     xytext=(-10, 0), textcoords="offset points", ha="right", va="center",
                     fontsize=8.0, color="#475569")

    ax2.set_xscale("log")
    ax2.set_xticks([8, 16, 30, 65])
    ax2.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax2.set_xlim(6.5, 85)
    ax2.set_ylim(0.98, 1.24)
    ax2.set_xlabel("Parametre sayısı N (milyon, log ölçek)")
    ax2.set_ylabel("Test bpb ↓")
    ax2.set_title("Parametre – Kalite (İso-byte + İso-param)", loc="left", fontsize=10.8, fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.5, loc="upper right")

    fig.tight_layout()
    out = OUT_DIR / "01_iso_byte_pareto.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_as2_methods(runs: dict[str, dict]) -> Path:
    """Şekil 2: AS2 (64,5M) dallanma yakın plan (3430-5120) + 2 tohum yöntem bazlı test PPL."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.7), gridspec_kw={"width_ratios": [1.28, 1.0]})
    for ax in (ax1, ax2):
        clean_ax(ax)

    # Sol panel: 3430..5120 arası val loss (tohum 1 koyu + tohum 2 ince/şeffaf)
    series = [
        ("iso-p65-f16-lr2e-3", "iso-p65-f16-lr2e-3-s2", "BF16 tavan (iso-p65-f16)", COLORS["P65-F16"], "o-", 0),
        ("iso-tq2", "iso-tq2-lr1e-3-s2", "Sıfırdan Ternary (1,34B tok)", COLORS["TQ2_0"], "o-", 0),
        ("a2-tq2-paretoq-lr2e-3", "a2-tq2-paretoq-lr2e-3-s2", "0,9T→0,1T ParetoQ Reset (Dal B)", COLORS["ParetoQ"], "^--", 4608),
        ("a2-tq2-qat-lr2e-3", "a2-tq2-qat-lr2e-3-s2", "0,9T→0,1T WSD QAT (Dal A)", COLORS["WSD-QAT"], "s-", 0),
    ]
    for rid1, rid2, label, color, style, offset in series:
        v1 = [(s + offset, v) for s, _, v in read_vals(rid1) if s + offset >= 3430 and v < 4.5]
        v2 = [(s + offset, v) for s, _, v in read_vals(rid2) if s + offset >= 3430 and v < 4.5]
        if v1:
            ax1.plot(*zip(*v1), style, color=color, linewidth=2.0, markersize=4.2, label=label, zorder=4)
        if v2:
            ax1.plot(*zip(*v2), style, color=color, linewidth=1.2, markersize=2.8, alpha=0.45, zorder=3)

    ax1.axvline(4608, color="#64748b", linestyle=":", linewidth=1.2)
    ax1.annotate("Adım 4608 (0,90T)\nAbsmean PTQ şoku:\nval ≈ 8,0–8,5 (PPL > 100k)",
                 xy=(4608, 3.22), xytext=(3900, 3.12),
                 arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.3),
                 fontsize=8.2, color="#b91c1c", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#fef2f2", ec="#fca5a5"))
    ax1.set_xlim(3400, 5180)
    ax1.set_ylim(2.35, 3.28)
    ax1.set_xlabel("Eğitim adımı (WSD soğuma ve 0,90T dallanma; ince eğri = tohum 2)")
    ax1.set_ylabel("Doğrulama kaybı (val loss, nat) ↓")
    ax1.set_title("AS2 (64,5M): 0,90T Dallanma Toparlanması", loc="left", fontsize=10.8, fontweight="bold")
    ax1.legend(frameon=False, fontsize=8.2, loc="lower left")

    # Sağ panel: 2 tohum ortalama Test PPL karşılaştırması
    items = [
        ("BF16 Tavan\n(129 MB)", ["iso-p65-f16-lr2e-3", "iso-p65-f16-lr2e-3-s2"], COLORS["P65-F16"]),
        ("ParetoQ QAT\n(0,1T · 8 dk)", ["a2-tq2-paretoq-lr2e-3", "a2-tq2-paretoq-lr2e-3-s2"], COLORS["ParetoQ"]),
        ("Sıfırdan TQ2\n(1,34B · 100 dk)", ["iso-tq2", "iso-tq2-lr1e-3-s2"], COLORS["TQ2_0"]),
        ("WSD QAT\n(0,1T · 8 dk)", ["a2-tq2-qat-lr2e-3", "a2-tq2-qat-lr2e-3-s2"], COLORS["WSD-QAT"]),
    ]
    labels, ppls, errs, cols = [], [], [], []
    for lab, ids, col in items:
        m, h, _ = arm_metric(runs, ids, "ppl_llama_test", fallback="ppl_pt_act_test")
        if m is None:
            continue
        labels.append(lab)
        ppls.append(m)
        errs.append(h)
        cols.append(col)
    xs = list(range(len(labels)))
    bars = ax2.bar(xs, ppls, width=0.55, color=cols, edgecolor="white", linewidth=1.2, zorder=3)
    ax2.errorbar(xs, ppls, yerr=errs, fmt="none", ecolor="#111111", elinewidth=1.4, capsize=4, zorder=4)
    for b, p, e in zip(bars, ppls, errs):
        ax2.text(b.get_x() + b.get_width() / 2, p + e + 0.28, f"{p:.2f}",
                 ha="center", va="bottom", fontsize=9.4, fontweight="bold", color="#191919")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(labels, fontsize=8.6)
    ax2.set_ylim(0, max(ppls) * 1.20)
    ax2.set_ylabel("Test Perplexity (llama.cpp, 2 tohum ort. ± aralık) ↓")
    ptq_m, _, _ = arm_metric(runs, ["iso-p65-f16-lr2e-3-tq2_0", "iso-p65-f16-lr2e-3-s2-tq2_0"], "ppl_llama_test")
    ptq_note = f"TQ2_0 PTQ ≈ {ptq_m:,.0f}".replace(",", ".") if ptq_m else "TQ2_0 PTQ çöküş"
    ax2.set_title(f"AS2 Test PPL ({ptq_note}, grafik dışı)", loc="left", fontsize=10.3, fontweight="bold")

    fig.tight_layout()
    out = OUT_DIR / "02_as2_egitim_yontemleri.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_learning_curves() -> Path:
    """Şekil 3: Tüm ana kolların doğrulama kaybı eğrileri (2 tohum, WSD faz etiketli, E11)."""
    fig, ax = plt.subplots(figsize=(9.8, 4.9))
    clean_ax(ax)

    curves = [
        ("iso-f16-lr3e-3", "iso-f16-lr3e-3-s2", "F16 (8,3M, 16,7 MB, LR 3e-3)", COLORS["F16"], "-"),
        ("iso-q8", "iso-q8-lr1e-3-s2", "Q8_0 gövde (15,5M, LR 1e-3)", COLORS["Q8_0"], "-"),
        ("iso-q4-lr1.5e-3", "iso-q4-lr1.5e-3-s2", "Q4_0 gövde (29,4M, LR 1,5e-3)", COLORS["Q4_0"], "-"),
        ("iso-tq2", "iso-tq2-lr1e-3-s2", "TQ2_0 sıfırdan (64,5M, 16,8 MB, LR 1e-3)", COLORS["TQ2_0"], "-"),
        ("iso-p65-f16-lr2e-3", "iso-p65-f16-lr2e-3-s2", "İso-param BF16 (64,5M, 129 MB, LR 2e-3)", COLORS["P65-F16"], "--"),
    ]
    for rid1, rid2, label, color, ls in curves:
        v1 = [(t, v) for s, t, v in read_vals(rid1) if s >= 256]
        v2 = [(t, v) for s, t, v in read_vals(rid2) if s >= 256]
        if v1:
            ax.plot(*zip(*v1), ls, color=color, linewidth=2.1, label=label, zorder=4)
        if v2:
            ax.plot(*zip(*v2), ls, color=color, linewidth=1.2, alpha=0.45, zorder=3)

    decay_tok = 3430 * 262_144 / 1e9  # ~0,899 B token
    ax.axvspan(decay_tok, 1.35, color="#f1f5f9", alpha=0.8, zorder=1)
    ax.axvline(decay_tok, color="#64748b", linestyle=":", linewidth=1.2, zorder=2)
    ax.text(0.45, 3.92, "Sabit LR fazı\n(ara noktalar soğumamış / un-annealed)",
            ha="center", va="top", fontsize=8.5, color="#475569")
    ax.text(1.12, 3.92, "WSD soğuma fazı\n(son %33 -> 0)",
            ha="center", va="top", fontsize=8.5, color="#334155", fontweight="bold")

    ax.set_xlim(0.05, 1.36)
    ax.set_ylim(2.45, 4.05)
    ax.set_xlabel("Tüketilen eğitim token'ı (milyar, tek epoch FineWeb-Edu; ince eğri = tohum 2)")
    ax.set_ylabel("Doğrulama kaybı (val loss, nat) ↓")
    ax.set_title("Ana Deney Kolları Öğrenme Eğrileri (D = 1,342 Milyar Token · 2 Tohum)", loc="left", fontsize=11.2, fontweight="bold")
    ax.legend(frameon=False, fontsize=8.6, loc="upper right", bbox_to_anchor=(0.99, 0.86))

    fig.tight_layout()
    out = OUT_DIR / "03_ogrenme_egrileri.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_iso_param_pareto(runs: dict[str, dict]) -> Path:
    """Şekil 4: AS1 iso-param (N = 64,5M sabit, 2 tohum) boyut vs bpb + F16'ya göre ΔPPL %."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.9), gridspec_kw={"width_ratios": [1.12, 1.08]})
    clean_ax(ax1)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    ax2.set_axisbelow(True)

    frontier_specs = [
        ("F16 (tavan)", ["iso-p65-f16-lr2e-3", "iso-p65-f16-lr2e-3-s2"], COLORS["P65-F16"], "o", (0, -11), "center", "top"),
        ("Q8_0 PTQ", ["iso-p65-f16-lr2e-3-q8_0", "iso-p65-f16-lr2e-3-s2-q8_0"], COLORS["Q8_0"], "o", (0, -11), "center", "top"),
        ("Q4_K QAT", ["iso-p65-q4k-lr2e-3", "iso-p65-q4k-lr2e-3-s2"], COLORS["Q4_K"], "o", (0, -13), "center", "top"),
        ("TQ2_0 ParetoQ", ["a2-tq2-paretoq-lr2e-3", "a2-tq2-paretoq-lr2e-3-s2"], COLORS["ParetoQ"], "^", (26, -12), "left", "center"),
    ]
    fx, fy = [], []
    for label, ids, col, mk, offset, ha, va in frontier_specs:
        bp, half, _ = arm_metric(runs, ids, "bpb_llama", fallback="bpb_pt")
        mb_b, _, _ = arm_metric(runs, ids, "gguf_bayt")
        if not (bp and mb_b):
            continue
        mb = mb_b / 1e6
        fx.append(mb)
        fy.append(bp)
        ax1.errorbar(mb, bp, yerr=half, fmt=mk, markersize=8.5, color=col,
                     markeredgecolor="white", markeredgewidth=1.2, ecolor="#333333", capsize=3, zorder=5)
        arrow = dict(arrowstyle="-", color="#94a3b8", lw=0.9) if mb < 20 else None
        ax1.annotate(f"{label}\n{bp:.3f} bpb", (mb, bp), xytext=offset, textcoords="offset points",
                     ha=ha, va=va, fontsize=8.0, fontweight="bold", color="#191919", arrowprops=arrow)
    if len(fx) >= 2:
        ax1.plot(fx, fy, color="#94a3b8", linestyle="--", linewidth=1.5, zorder=2, label="Pareto sınırı (64,5M)")

    extras = [
        ("Q4_K PTQ", ["iso-p65-f16-lr2e-3-q4_k", "iso-p65-f16-lr2e-3-s2-q4_k"], COLORS["Q4_K_PTQ"], "D", (12, 10)),
        ("Q4_0 PTQ", ["iso-p65-f16-lr2e-3-q4_0", "iso-p65-f16-lr2e-3-s2-q4_0"], COLORS["Q4_0"], "s", (12, 24)),
        ("TQ2_0 Sıfırdan", ["iso-tq2", "iso-tq2-lr1e-3-s2"], COLORS["TQ2_0"], "o", (26, 3)),
        ("TQ2_0 WSD QAT", ["a2-tq2-qat-lr2e-3", "a2-tq2-qat-lr2e-3-s2"], COLORS["WSD-QAT"], "s", (26, 17)),
    ]
    for label, ids, col, mk, offset in extras:
        bp, half, _ = arm_metric(runs, ids, "bpb_llama", fallback="bpb_pt")
        mb_b, _, _ = arm_metric(runs, ids, "gguf_bayt")
        if not (bp and mb_b):
            continue
        mb = mb_b / 1e6
        ax1.scatter(mb, bp, s=68, color=col, marker=mk, edgecolor="white", linewidth=1.1, zorder=4, label=label)
        ax1.annotate(f"{label} ({bp:.3f})", (mb, bp), xytext=offset, textcoords="offset points",
                     ha="left", va="center", fontsize=7.8, color=col, fontweight="bold",
                     arrowprops=dict(arrowstyle="-", color=col, lw=0.75, alpha=0.6))

    ptq_ppl, _, _ = arm_metric(runs, ["iso-p65-f16-lr2e-3-tq2_0", "iso-p65-f16-lr2e-3-s2-tq2_0"], "ppl_llama_test")
    ptq_txt = (f"TQ2_0 PTQ (16,8 MB)\nÇÖKÜŞ: PPL ≈ {ptq_ppl:,.0f}".replace(",", ".")
               if ptq_ppl else "TQ2_0 PTQ (16,8 MB)\nÇÖKÜŞ (PPL > 100k)")
    ax1.annotate(ptq_txt, xy=(16.8, 1.215), xytext=(29, 1.198),
                 arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.3),
                 fontsize=7.9, color="#b91c1c", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#fef2f2", ec="#fca5a5"))

    ax1.set_xscale("log")
    ax1.set_xticks([16, 32, 64, 128])
    ax1.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax1.set_xlim(13, 175)
    ax1.set_ylim(1.00, 1.23)
    ax1.set_xlabel("GGUF dosya boyutu (MB, log ölçek)")
    ax1.set_ylabel("Test bits-per-byte (bpb, llama.cpp · 2 tohum) ↓")
    ax1.set_title("AS1 İso-param (64,5M): Boyut – Kalite Ödünleşimi", loc="left", fontsize=10.6, fontweight="bold")
    ax1.legend(frameon=False, fontsize=7.6, loc="lower left")

    # Sağ panel: F16 tabanına göre ΔPPL % yatay çubuk grafiği (2 tohum ort.)
    base_ppl, _, _ = arm_metric(runs, ["iso-p65-f16-lr2e-3", "iso-p65-f16-lr2e-3-s2"], "ppl_llama_test")
    base_mb_b, _, _ = arm_metric(runs, ["iso-p65-f16-lr2e-3", "iso-p65-f16-lr2e-3-s2"], "gguf_bayt")
    base_mb = (base_mb_b or 0) / 1e6
    bar_specs = [
        ("Q8_0 PTQ", ["iso-p65-f16-lr2e-3-q8_0", "iso-p65-f16-lr2e-3-s2-q8_0"], COLORS["Q8_0"]),
        ("Q4_K QAT", ["iso-p65-q4k-lr2e-3", "iso-p65-q4k-lr2e-3-s2"], COLORS["Q4_K"]),
        ("Q4_K PTQ", ["iso-p65-f16-lr2e-3-q4_k", "iso-p65-f16-lr2e-3-s2-q4_k"], COLORS["Q4_K_PTQ"]),
        ("Q4_0 PTQ", ["iso-p65-f16-lr2e-3-q4_0", "iso-p65-f16-lr2e-3-s2-q4_0"], COLORS["Q4_0"]),
        ("TQ2_0 ParetoQ", ["a2-tq2-paretoq-lr2e-3", "a2-tq2-paretoq-lr2e-3-s2"], COLORS["ParetoQ"]),
        ("TQ2_0 Sıfırdan", ["iso-tq2", "iso-tq2-lr1e-3-s2"], COLORS["TQ2_0"]),
        ("TQ2_0 WSD QAT", ["a2-tq2-qat-lr2e-3", "a2-tq2-qat-lr2e-3-s2"], COLORS["WSD-QAT"]),
    ]
    blabs, bvals, bcols, bppls = [], [], [], []
    if base_ppl and base_mb:
        for name, ids, col in bar_specs:
            p, _, _ = arm_metric(runs, ids, "ppl_llama_test")
            mb_b, _, _ = arm_metric(runs, ids, "gguf_bayt")
            if not (p and mb_b):
                continue
            mb = mb_b / 1e6
            ratio = base_mb / mb
            blabs.append(f"{name}\n({mb:.1f} MB · {ratio:.1f}×)")
            bvals.append((p - base_ppl) / base_ppl * 100.0)
            bcols.append(col)
            bppls.append(p)

    if blabs:
        ys = list(range(len(blabs)))
        bars = ax2.barh(ys, bvals, height=0.58, color=bcols, edgecolor="white", linewidth=1.2, zorder=3)
        for b, v, p in zip(bars, bvals, bppls):
            ax2.text(v + 0.6, b.get_y() + b.get_height() / 2, f"+{v:.2f}%  (PPL {p:.2f})",
                     va="center", ha="left", fontsize=8.1, fontweight="bold", color="#191919")
        ax2.set_yticks(ys)
        ax2.set_yticklabels(blabs, fontsize=8.0)
        ax2.invert_yaxis()
        ax2.set_xlim(0, max(bvals) * 1.50)
    ax2.set_xlabel(f"64,5M F16 tabanına göre PPL artışı (%, F16 = {base_ppl:.2f}) ↓" if base_ppl else "ΔPPL (%)")
    ax2.set_title("Küçülme Oranı vs Kalite Kaybı (2 Tohum Ort.)", loc="left", fontsize=10.6, fontweight="bold")

    fig.tight_layout()
    out = OUT_DIR / "04_iso_param_pareto.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_downstream_benchmarks() -> Path | None:
    """Şekil 5: Paket B + SciQ (2 tohum ort. ± aralık) — WT103 bpb, BLiMP, LAMBADA PPL."""
    bench = load_csv_by(BENCH_CSV, "model")
    if not bench:
        return None

    groups = [
        ("F16\n8,3M", ["iso-f16-lr3e-3-f16", "iso-f16-lr3e-3-s2-f16"], COLORS["F16"]),
        ("Q8_0\n15,5M", ["iso-q8-q8_0", "iso-q8-lr1e-3-s2-q8_0"], COLORS["Q8_0"]),
        ("Q4_0\n29,4M", ["iso-q4-lr1.5e-3-q4_0", "iso-q4-lr1.5e-3-s2-q4_0"], COLORS["Q4_0"]),
        ("Q4_K\n29,4M", ["iso-q4k-lr1.5e-3-q4_k", "iso-q4k-lr1.5e-3-s2-q4_k"], COLORS["Q4_K"]),
        ("TQ2\n64,5M", ["iso-tq2-tq2_0", "iso-tq2-lr1e-3-s2-tq2_0"], COLORS["TQ2_0"]),
        ("ParetoQ\n64,5M", ["a2-tq2-paretoq-lr2e-3-tq2_0", "a2-tq2-paretoq-lr2e-3-s2-tq2_0"], COLORS["ParetoQ"]),
        ("WSD\n64,5M", ["a2-tq2-qat-lr2e-3-tq2_0", "a2-tq2-qat-lr2e-3-s2-tq2_0"], COLORS["WSD-QAT"]),
        ("Q4_K*\n64,5M", ["iso-p65-q4k-lr2e-3-q4_k", "iso-p65-q4k-lr2e-3-s2-q4_k"], COLORS["Q4_K"]),
        ("F16*\n64,5M", ["iso-p65-f16-lr2e-3-f16", "iso-p65-f16-lr2e-3-s2-f16"], COLORS["P65-F16"]),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.7))
    panels = [
        ("wt103_bpb", 1.0, "WikiText-103 OOD (bpb ↓)", (1.20, 1.56), "{:.3f}"),
        ("blimp_acc", 100.0, "BLiMP Dilbilgisi (%, ↑)", (68, 81.5), "{:.1f}%"),
        ("lambada_ppl", 1.0, "LAMBADA OpenAI (PPL ↓)", (0, 1020), "{:.0f}"),
    ]

    for ax, (col, scale, title, ylim, fmt) in zip(axes, panels):
        clean_ax(ax)
        xs, ys, es, cols, labs = [], [], [], [], []
        for i, (lab, ids, c) in enumerate(groups):
            vals = [fval(bench.get(k), col) for k in ids]
            vals = [v * scale for v in vals if v is not None]
            if not vals:
                continue
            m, h = mean_half_range(vals)
            xs.append(i)
            ys.append(m)
            es.append(h)
            cols.append(c)
            labs.append(lab)
        bars = ax.bar(xs, ys, width=0.64, color=cols, edgecolor="white", linewidth=1.0, zorder=3)
        ax.errorbar(xs, ys, yerr=es, fmt="none", ecolor="#111111", elinewidth=1.2, capsize=3, zorder=4)
        ax.axvline(6.5, color="#94a3b8", linestyle=":", linewidth=1.2, zorder=2)
        for b, y, e in zip(bars, ys, es):
            pad = (ylim[1] - ylim[0]) * 0.02
            ax.text(b.get_x() + b.get_width() / 2, y + e + pad, fmt.format(y),
                    ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#191919")
        ax.set_xticks(xs)
        ax.set_xticklabels(labs, fontsize=7.3)
        ax.set_ylim(*ylim)
        ax.set_title(title, loc="left", fontsize=10.2, fontweight="bold")

    fig.suptitle("Paket B Aşağı Akış Görevleri — 2 Tohum Ort. ± Aralık (Sol: ~16,6 MB · Sağ*: 36–129 MB Referans)",
                 fontsize=10.8, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = OUT_DIR / "05_downstream_benchmarks.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_raspi_pareto(runs: dict[str, dict]) -> Path | None:
    """Şekil 6: Raspberry Pi 3 B+ (raspi-a) kalite (bpb) – decode hızı (tg256) ve tepe RAM Pareto."""
    if not DEVICE_CSV.exists():
        return None
    dev: dict[tuple[str, int, int, int], dict] = {}
    with DEVICE_CSV.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            dev[(r["model"], int(r["threads"]), int(r["pp"]), int(r["tg"]))] = r

    # (etiket, raspi model dosya adı, runs.csv id listesi, renk, işaretçi, (off1, ha1), (off2, ha2))
    specs = [
        ("F16 (8,3M)", "iso-f16-lr3e-3-f16.gguf", ["iso-f16-lr3e-3", "iso-f16-lr3e-3-s2"], COLORS["F16"], "o", ((-6, 8), "right"), ((7, 6), "left")),
        ("Q8_0 (15,5M)", "iso-q8-q8_0.gguf", ["iso-q8", "iso-q8-lr1e-3-s2"], COLORS["Q8_0"], "o", ((7, 6), "left"), ((7, 6), "left")),
        ("Q4_0 (29,4M)", "iso-q4-lr1.5e-3-q4_0.gguf", ["iso-q4-lr1.5e-3", "iso-q4-lr1.5e-3-s2"], COLORS["Q4_0"], "o", ((8, 5), "left"), ((8, 5), "left")),
        ("Q4_K QAT (29,4M)", "iso-q4k-lr1.5e-3-q4_k.gguf", ["iso-q4k-lr1.5e-3", "iso-q4k-lr1.5e-3-s2"], COLORS["Q4_K"], "o", ((8, -11), "left"), ((8, -11), "left")),
        ("TQ2_0 QAT (64,5M)", "iso-tq2-tq2_0.gguf", ["iso-tq2", "iso-tq2-lr1e-3-s2"], COLORS["TQ2_0"], "o", ((-7, 9), "right"), ((8, 7), "left")),
        ("TQ1_0 (64,5M)", "iso-tq2-tq1_0.gguf", ["iso-tq2", "iso-tq2-lr1e-3-s2"], COLORS["TQ2_0"], "^", ((-8, -9), "right"), ((20, -6), "left")),
        ("64,5M Q4_K QAT*", "iso-p65-f16-lr2e-3-q4_k.gguf", ["iso-p65-q4k-lr2e-3", "iso-p65-q4k-lr2e-3-s2"], COLORS["Q4_K"], "s", ((8, -10), "left"), ((0, -14), "center")),
        ("64,5M Q4_K PTQ", "iso-p65-f16-lr2e-3-q4_k.gguf", ["iso-p65-f16-lr2e-3-q4_k", "iso-p65-f16-lr2e-3-s2-q4_k"], COLORS["Q4_K_PTQ"], "D", ((8, 9), "left"), ((7, 9), "left")),
        ("64,5M Q8_0 PTQ", "iso-p65-f16-lr2e-3-q8_0.gguf", ["iso-p65-f16-lr2e-3-q8_0", "iso-p65-f16-lr2e-3-s2-q8_0"], COLORS["Q8_0"], "D", ((0, -14), "center"), ((0, 11), "center")),
        ("64,5M F16", "iso-p65-f16-lr2e-3-f16.gguf", ["iso-p65-f16-lr2e-3", "iso-p65-f16-lr2e-3-s2"], COLORS["P65-F16"], "*", ((0, 12), "center"), ((0, 12), "center")),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8))
    for ax in (ax1, ax2):
        clean_ax(ax)

    for label, gname, ids, col, mk, (off1, ha1), (off2, ha2) in specs:
        tg4 = dev.get((gname, 4, 0, 256))
        bp, _, _ = arm_metric(runs, ids, "bpb_llama", fallback="bpb_pt")
        if not (tg4 and bp):
            continue
        spd = float(tg4["median_ts"])
        rss = float(tg4["rss_auto_mib"])
        sz = 125 if mk == "*" else 85
        ax1.scatter(spd, bp, s=sz, color=col, marker=mk, edgecolor="white", linewidth=1.1, zorder=4)
        ax1.annotate(label, (spd, bp), xytext=off1, textcoords="offset points",
                     ha=ha1, va="center", fontsize=7.9, fontweight="bold", color="#222222")

        ax2.scatter(rss, bp, s=sz, color=col, marker=mk, edgecolor="white", linewidth=1.1, zorder=4)
        ax2.annotate(label, (rss, bp), xytext=off2, textcoords="offset points",
                     ha=ha2, va="center", fontsize=7.9, fontweight="bold", color="#222222")

    ax1.set_xlim(5, 132)
    ax1.set_ylim(1.01, 1.23)
    ax1.set_xlabel("Raspberry Pi 3 B+ üretim hızı — tg256, 4 çekirdek (token/s ↑)")
    ax1.set_ylabel("Test bpb (llama.cpp, 2 tohum ort. ↓)")
    ax1.set_title("Cihaz Üstü Hız – Kalite Ödünleşimi (raspi-a)", loc="left", fontsize=10.6, fontweight="bold")

    ax2.set_xlim(22, 160)
    ax2.set_ylim(1.01, 1.23)
    ax2.set_xlabel("Tepe RAM kullanımı — RSS (MiB ↓)")
    ax2.set_ylabel("Test bpb (llama.cpp, 2 tohum ort. ↓)")
    ax2.set_title("Bellek (RAM) – Kalite Ödünleşimi (raspi-a)", loc="left", fontsize=10.6, fontweight="bold")

    fig.text(0.01, 0.005, "* 64,5M Q4_K QAT aynı mimari ve Q4_K_S biçimine sahip 64,5M Q4_K PTQ'nun Pi 3 hız/RAM ölçümünü paylaşır.",
             fontsize=7.8, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = OUT_DIR / "06_raspi_pareto.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def main() -> None:
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    for fn in (
        lambda: plot_iso_byte_pareto(runs),
        lambda: plot_as2_methods(runs),
        plot_learning_curves,
        lambda: plot_iso_param_pareto(runs),
        plot_downstream_benchmarks,
        lambda: plot_raspi_pareto(runs),
    ):
        p = fn()
        if p:
            print("Üretildi:", p)


if __name__ == "__main__":
    main()
