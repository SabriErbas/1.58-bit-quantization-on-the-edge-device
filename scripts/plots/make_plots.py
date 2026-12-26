#!/usr/bin/env python3
"""Tez grafiklerini results/runs.csv ve results/logs/*.jsonl'den üretir (PLAN G-27).

Üretilen grafikler (results/figures/):
  1) 01_iso_byte_pareto.png     AS1 iso-byte (~16,6 MB) ve iso-param (64,5M) kalite karşılaştırması
  2) 02_as2_egitim_yontemleri.png  AS2 (64,5M): sıfırdan vs WSD QAT vs ParetoQ QAT vs BF16 tavan
  3) 03_ogrenme_egrileri.png    Ana kolların doğrulama kaybı eğrileri (un-annealed / WSD faz etiketli)
  4) 04_iso_param_pareto.png    AS1 iso-param (64,5M): boyut–kalite eğrisi ve F16'ya göre ΔPPL %

Kullanım (depo kökünden):
  .venv/bin/python scripts/plots/make_plots.py
"""

from __future__ import annotations

import csv
import json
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

# Temiz, renk-körlüğü dostu palet (Okabe-Ito türevi)
COLORS = {
    "F16": "#64748b",
    "Q8_0": "#2563eb",
    "Q4_0": "#0891b2",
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


def fval(row: dict, key: str) -> float | None:
    v = row.get(key, "")
    return float(v) if v else None


def plot_iso_byte_pareto(runs: dict[str, dict]) -> Path:
    """Şekil 1: AS1 iso-byte (~16,6 MB) çubuk grafik + N vs bpb (iso-byte + iso-param)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.15, 1.0]})
    for ax in (ax1, ax2):
        clean_ax(ax)

    # Sol panel: 5 iso-byte kolu (tohum 1; Q4/Q4K'da s1 ve s2 ortalaması + aralık)
    arms = [
        ("F16\n(8,3M)", ["iso-f16-lr3e-3"], "F16"),
        ("Q8_0\n(15,5M)", ["iso-q8"], "Q8_0"),
        ("Q4_0\n(29,4M)", ["iso-q4-lr1.5e-3", "iso-q4-lr1.5e-3-s2"], "Q4_0"),
        ("Q4_K QAT\n(29,4M)", ["iso-q4k-lr1.5e-3", "iso-q4k-lr1.5e-3-s2"], "Q4_K"),
        ("TQ2_0 QAT\n(64,5M)", ["iso-tq2"], "TQ2_0"),
    ]
    xs, heights, colors, hatches, tags = [], [], [], [], []
    for i, (label, ids, fmt) in enumerate(arms):
        ll_vals = [fval(runs[r], "bpb_llama") for r in ids if r in runs and fval(runs[r], "bpb_llama")]
        pt_vals = [fval(runs[r], "bpb_pt") for r in ids if r in runs and fval(runs[r], "bpb_pt")]
        if ll_vals:
            val = sum(ll_vals) / len(ll_vals)
            hatch, tag = "", f"{val:.3f}"
        elif pt_vals:
            val = sum(pt_vals) / len(pt_vals)
            hatch, tag = "//", f"{val:.3f}\n(ham PT)"
        else:
            continue
        xs.append(i)
        heights.append(val)
        colors.append(COLORS[fmt])
        hatches.append(hatch)
        tags.append(tag)

    bars = ax1.bar(xs, heights, width=0.58, color=colors, edgecolor="white", linewidth=1.2, zorder=3)
    for b, h, t in zip(bars, hatches, tags):
        if h:
            b.set_hatch(h)
            b.set_alpha(0.55)
            b.set_edgecolor("#333333")
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.008, t,
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#191919")
    ax1.set_xticks(range(len(arms)))
    ax1.set_xticklabels([a[0] for a in arms])
    ax1.set_ylim(0.95, 1.27)
    ax1.set_ylabel("Test bits-per-byte (bpb, llama.cpp)  ↓ daha iyi")
    ax1.set_title("AS1 İso-byte (~16,6 MB, D = 1,34B token)", loc="left", fontsize=11, fontweight="bold")
    if any(hatches):
        ax1.text(0.0, -0.19, "* Taralı çubuklar: PTQ öncesi ham BF16 PyTorch (GGUF PTQ bekleniyor)",
                 transform=ax1.transAxes, fontsize=8, color="#555555")

    # Sağ panel: Parametre (M) vs bpb — iso-byte eğrisi + 64,5M iso-param kontrolü
    iso_pts = [
        ("F16", "iso-f16-lr3e-3", "F16"),
        ("Q8_0", "iso-q8", "Q8_0"),
        ("Q4_0", "iso-q4-lr1.5e-3", "Q4_0"),
        ("Q4_K", "iso-q4k-lr1.5e-3", "Q4_K"),
        ("TQ2_0", "iso-tq2", "TQ2_0"),
    ]
    px, py = [], []
    for name, rid, fmt in iso_pts:
        if rid not in runs:
            continue
        r = runs[rid]
        n_m = float(r["param_toplam"]) / 1e6
        bp_ll = fval(r, "bpb_llama")
        bp = bp_ll or fval(r, "bpb_pt")
        is_raw = bp_ll is None
        if bp is None:
            continue
        lbl = f"{name}*" if is_raw else name
        px.append(n_m)
        py.append(bp)
        ax2.scatter(n_m, bp, s=85, color=COLORS[fmt], marker="o" if not is_raw else "D",
                    alpha=0.6 if is_raw else 1.0, edgecolor="white", linewidth=1.2, zorder=4)
        offset = (0, 9) if name != "Q4_K" else (0, -14)
        ax2.annotate(lbl, (n_m, bp), xytext=offset, textcoords="offset points",
                     ha="center", fontsize=8.5, color="#222222", fontweight="bold")
    ax2.plot(px, py, color="#94a3b8", linewidth=1.3, linestyle="--", zorder=2, label="İso-byte (~16,6 MB)")

    # İso-param 64,5M BF16 noktası
    if "iso-p65-f16-lr2e-3" in runs and "iso-tq2" in runs:
        r65 = runs["iso-p65-f16-lr2e-3"]
        n65 = float(r65["param_toplam"]) / 1e6
        b65 = fval(r65, "bpb_llama") or fval(r65, "bpb_pt")
        btq = fval(runs["iso-tq2"], "bpb_llama") or fval(runs["iso-tq2"], "bpb_pt")
        if b65 and btq:
            ax2.scatter(n65, b65, s=110, color=COLORS["P65-F16"], marker="*", zorder=5,
                        label="İso-param BF16 (129 MB)")
            ax2.plot([n65, n65], [b65, btq], color="#64748b", linestyle=":", linewidth=1.5, zorder=3)
            ax2.annotate(f"64,5M BF16\n({b65:.3f} bpb)", (n65, b65), xytext=(-10, 0),
                         textcoords="offset points", ha="right", va="center",
                         fontsize=8.5, fontweight="bold", color=COLORS["P65-F16"])
            ax2.annotate(f"Δ = +{btq - b65:.3f} bpb\n(7,7× küçük dosya)", (n65, (b65 + btq) / 2),
                         xytext=(-10, 0), textcoords="offset points", ha="right", va="center",
                         fontsize=8, color="#475569")

    ax2.set_xscale("log")
    ax2.set_xticks([8, 16, 30, 65])
    ax2.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax2.set_xlim(6.5, 85)
    ax2.set_ylim(0.98, 1.24)
    ax2.set_xlabel("Parametre sayısı N (milyon, log ölçek)")
    ax2.set_ylabel("Test bpb ↓")
    ax2.set_title("Parametre – Kalite (İso-byte + İso-param)", loc="left", fontsize=11, fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.5, loc="upper right")

    fig.tight_layout()
    out = OUT_DIR / "01_iso_byte_pareto.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_as2_methods(runs: dict[str, dict]) -> Path:
    """Şekil 2: AS2 (64,5M) dallanma yakın plan (3430-5120) + yöntem bazlı test PPL."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.3, 1.0]})
    for ax in (ax1, ax2):
        clean_ax(ax)

    # Sol panel: 3430..5120 arası val loss eğrileri (zoom: 2,45..3,30; 4608'deki 7,96 şoku anotasyonla)
    series = [
        ("iso-p65-f16-lr2e-3", "BF16 tavan (iso-p65-f16)", COLORS["P65-F16"], "o-", 0),
        ("iso-tq2", "Sıfırdan Ternary (iso-tq2)", COLORS["TQ2_0"], "o-", 0),
        ("a2-tq2-qat-lr2e-3", "0,9T→0,1T WSD QAT (Dal A)", COLORS["WSD-QAT"], "s-", 0),
        ("a2-tq2-paretoq-lr2e-3", "0,9T→0,1T ParetoQ Reset (Dal B)", COLORS["ParetoQ"], "^--", 4608),
    ]
    for rid, label, color, style, offset in series:
        vals = [(s + offset, v) for s, _, v in read_vals(rid) if s + offset >= 3430 and v < 4.5]
        if vals:
            ax1.plot(*zip(*vals), style, color=color, linewidth=2.0, markersize=4.5, label=label, zorder=3)

    ax1.axvline(4608, color="#64748b", linestyle=":", linewidth=1.2)
    ax1.annotate("Adım 4608 (0,90T)\nAbsmean PTQ şoku:\nval = 7,96 (test ≈ 3.501)",
                 xy=(4608, 3.22), xytext=(3930, 3.12),
                 arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.3),
                 fontsize=8.3, color="#b91c1c", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#fef2f2", ec="#fca5a5"))
    ax1.set_xlim(3400, 5180)
    ax1.set_ylim(2.30, 3.28)
    ax1.set_xlabel("Eğitim adımı (WSD soğuma ve 0,90T dallanma bölgesi)")
    ax1.set_ylabel("Doğrulama kaybı (val loss, nat) ↓")
    ax1.set_title("AS2 (64,5M): 0,90T Dallanma Toparlanması", loc="left", fontsize=11, fontweight="bold")
    ax1.legend(frameon=False, fontsize=8.4, loc="lower left")

    # Sağ panel: Test PPL karşılaştırması (varsa resmi llama.cpp, yoksa PyTorch)
    items = [
        ("BF16 Tavan\n(129 MB)", "iso-p65-f16-lr2e-3", COLORS["P65-F16"]),
        ("Sıfırdan TQ2\n(16,8 MB)", "iso-tq2", COLORS["TQ2_0"]),
        ("WSD QAT\n(0,1T · 8 dk)", "a2-tq2-qat-lr2e-3", COLORS["WSD-QAT"]),
        ("ParetoQ QAT\n(0,1T · 8 dk)", "a2-tq2-paretoq-lr2e-3", COLORS["ParetoQ"]),
    ]
    labels, ppls, cols = [], [], []
    all_llama = True
    for lab, rid, col in items:
        if rid not in runs:
            continue
        p_ll = fval(runs[rid], "ppl_llama_test")
        p_pt = fval(runs[rid], "ppl_pt_test")
        p = p_ll or p_pt
        if p:
            if p_ll is None:
                all_llama = False
            labels.append(lab)
            ppls.append(p)
            cols.append(col)
    bars = ax2.bar(range(len(labels)), ppls, width=0.55, color=cols, edgecolor="white", linewidth=1.2, zorder=3)
    for b, p in zip(bars, ppls):
        ax2.text(b.get_x() + b.get_width() / 2, p + 0.25, f"{p:.2f}",
                 ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#191919")
    ax2.set_xticks(range(len(labels)))
    ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.set_ylim(0, max(ppls) * 1.18)
    ax2.set_ylabel("Test Perplexity (llama.cpp, 5620 parça) ↓" if all_llama else "Test Perplexity (PPL) ↓")
    ptq_row = runs.get("iso-p65-f16-lr2e-3-tq2_0")
    ptq_ll = fval(ptq_row, "ppl_llama_test") if ptq_row else None
    ptq_note = f"TQ2_0 PTQ = {ptq_ll:,.0f}".replace(",", ".") if ptq_ll else "absmean PTQ ≈ 3.501"
    ax2.set_title(f"AS2 Test PPL ({ptq_note}, grafik dışı)", loc="left", fontsize=10.5, fontweight="bold")

    fig.tight_layout()
    out = OUT_DIR / "02_as2_egitim_yontemleri.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_learning_curves() -> Path:
    """Şekil 3: Tüm ana kolların doğrulama kaybı eğrileri (un-annealed / WSD faz etiketli, E11)."""
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    clean_ax(ax)

    curves = [
        ("iso-f16-lr3e-3", "F16 (8,3M, 16,7 MB, LR 3e-3)", COLORS["F16"], "-"),
        ("iso-q8", "Q8_0 gövde (15,5M, LR 1e-3)", COLORS["Q8_0"], "-"),
        ("iso-q4-lr1.5e-3", "Q4_0 gövde (29,4M, LR 1,5e-3)", COLORS["Q4_0"], "-"),
        ("iso-tq2", "TQ2_0 sıfırdan (64,5M, 16,8 MB, LR 1e-3)", COLORS["TQ2_0"], "-"),
        ("iso-p65-f16-lr2e-3", "İso-param BF16 (64,5M, 129 MB, LR 2e-3)", COLORS["P65-F16"], "--"),
    ]
    for rid, label, color, ls in curves:
        vals = [(t, v) for s, t, v in read_vals(rid) if s >= 256]
        if vals:
            ax.plot(*zip(*vals), ls, color=color, linewidth=2.1, label=label, zorder=3)

    decay_tok = 3430 * 262_144 / 1e9  # ~0,899 B token
    ax.axvspan(decay_tok, 1.35, color="#f1f5f9", alpha=0.8, zorder=1)
    ax.axvline(decay_tok, color="#64748b", linestyle=":", linewidth=1.2, zorder=2)
    ax.text(0.45, 3.92, "Sabit LR fazı\n(ara noktalar soğumamış / un-annealed)",
            ha="center", va="top", fontsize=8.5, color="#475569")
    ax.text(1.12, 3.92, "WSD soğuma fazı\n(son %33 -> 0)",
            ha="center", va="top", fontsize=8.5, color="#334155", fontweight="bold")

    ax.set_xlim(0.05, 1.36)
    ax.set_ylim(2.45, 4.05)
    ax.set_xlabel("Tüketilen eğitim token'ı (milyar, tek epoch FineWeb-Edu)")
    ax.set_ylabel("Doğrulama kaybı (val loss, nat) ↓")
    ax.set_title("Ana Deney Kolları Öğrenme Eğrileri (D = 1,342 Milyar Token)", loc="left", fontsize=11.5, fontweight="bold")
    ax.legend(frameon=False, fontsize=8.8, loc="upper right", bbox_to_anchor=(0.99, 0.86))

    fig.tight_layout()
    out = OUT_DIR / "03_ogrenme_egrileri.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_iso_param_pareto(runs: dict[str, dict]) -> Path:
    """Şekil 4: AS1 iso-param (N = 64,5M sabit) dosya boyutu vs bpb + F16'ya göre ΔPPL %."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), gridspec_kw={"width_ratios": [1.15, 1.05]})
    clean_ax(ax1)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    ax2.set_axisbelow(True)

    # Sol panel: Sabit 64,5M parametrede GGUF boyutu (MB) vs Test bpb (llama.cpp)
    frontier_specs = [
        ("F16 (tavan)", "iso-p65-f16-lr2e-3", COLORS["P65-F16"], "o", (0, -10), "center", "top"),
        ("Q8_0 PTQ", "iso-p65-f16-lr2e-3-q8_0", COLORS["Q8_0"], "o", (0, 10), "center", "bottom"),
        ("Q4_0 PTQ", "iso-p65-f16-lr2e-3-q4_0", COLORS["Q4_0"], "o", (0, 10), "center", "bottom"),
        ("TQ2_0 Sıfırdan", "iso-tq2", COLORS["TQ2_0"], "o", (0, -14), "center", "top"),
    ]
    fx, fy = [], []
    for label, rid, col, mk, offset, ha, va in frontier_specs:
        r = runs.get(rid)
        if not r:
            continue
        mb = (fval(r, "gguf_bayt") or 0) / 1e6
        bp = fval(r, "bpb_llama")
        if not (mb and bp):
            continue
        fx.append(mb)
        fy.append(bp)
        ax1.scatter(mb, bp, s=95, color=col, marker=mk, edgecolor="white", linewidth=1.2, zorder=4)
        arrow = dict(arrowstyle="-", color="#94a3b8", lw=0.9) if rid == "iso-tq2" else None
        ax1.annotate(f"{label}\n{bp:.3f} bpb", (mb, bp), xytext=offset, textcoords="offset points",
                     ha=ha, va=va, fontsize=8.2, fontweight="bold", color="#191919", arrowprops=arrow)
    if len(fx) >= 2:
        ax1.plot(fx, fy, color="#94a3b8", linestyle="--", linewidth=1.5, zorder=2, label="Pareto sınırı (64,5M)")

    # AS2 QAT dalları (16,8 MB'de sıfırdan TQ2_0'ın hemen üstünde)
    extra_qat = [
        ("WSD QAT (0,1T)", "a2-tq2-qat-lr2e-3", COLORS["WSD-QAT"], "s", (24, 2)),
        ("ParetoQ (0,1T)", "a2-tq2-paretoq-lr2e-3", COLORS["ParetoQ"], "^", (24, 14)),
    ]
    for label, rid, col, mk, offset in extra_qat:
        r = runs.get(rid)
        if not r:
            continue
        mb = (fval(r, "gguf_bayt") or 0) / 1e6
        bp = fval(r, "bpb_llama")
        if not (mb and bp):
            continue
        ax1.scatter(mb, bp, s=80, color=col, marker=mk, edgecolor="white", linewidth=1.1, zorder=5, label=label)
        ax1.annotate(f"{label} ({bp:.3f})", (mb, bp), xytext=offset, textcoords="offset points",
                     ha="left", va="center", fontsize=8.0, color=col, fontweight="bold",
                     arrowprops=dict(arrowstyle="-", color=col, lw=0.8, alpha=0.6))

    # TQ2_0 PTQ çöküş notu (16,8 MB sütununun üstünde)
    ptq_r = runs.get("iso-p65-f16-lr2e-3-tq2_0")
    ptq_ppl = fval(ptq_r, "ppl_llama_test") if ptq_r else None
    ptq_txt = (f"TQ2_0 PTQ (16,8 MB)\nÇÖKÜŞ: PPL = {ptq_ppl:,.0f}".replace(",", ".")
               if ptq_ppl else "TQ2_0 PTQ (16,8 MB)\nÇÖKÜŞ (PPL > 100k / absmean 3.501)")
    ax1.annotate(ptq_txt, xy=(16.8, 1.225), xytext=(28, 1.208),
                 arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.3),
                 fontsize=8.0, color="#b91c1c", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#fef2f2", ec="#fca5a5"))

    ax1.set_xscale("log")
    ax1.set_xticks([16, 32, 64, 128])
    ax1.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax1.set_xlim(13, 175)
    ax1.set_ylim(1.00, 1.24)
    ax1.set_xlabel("GGUF dosya boyutu (MB, log ölçek)")
    ax1.set_ylabel("Test bits-per-byte (bpb, llama.cpp) ↓")
    ax1.set_title("AS1 İso-param (64,5M): Boyut – Kalite Ödünleşimi", loc="left", fontsize=10.8, fontweight="bold")
    ax1.legend(frameon=False, fontsize=8.0, loc="lower left")

    # Sağ panel: F16 tabanına göre ΔPPL % yatay çubuk grafiği
    base = runs.get("iso-p65-f16-lr2e-3")
    base_ppl = fval(base, "ppl_llama_test") if base else None
    base_mb = (fval(base, "gguf_bayt") or 0) / 1e6 if base else 0
    bar_specs = [
        ("Q8_0 PTQ", "iso-p65-f16-lr2e-3-q8_0", COLORS["Q8_0"]),
        ("Q4_0 PTQ", "iso-p65-f16-lr2e-3-q4_0", COLORS["Q4_0"]),
        ("TQ2_0 Sıfırdan QAT", "iso-tq2", COLORS["TQ2_0"]),
        ("TQ2_0 WSD QAT", "a2-tq2-qat-lr2e-3", COLORS["WSD-QAT"]),
        ("TQ2_0 ParetoQ", "a2-tq2-paretoq-lr2e-3", COLORS["ParetoQ"]),
    ]
    blabs, bvals, bcols, bppls = [], [], [], []
    if base_ppl and base_mb:
        for name, rid, col in bar_specs:
            r = runs.get(rid)
            if not r:
                continue
            p = fval(r, "ppl_llama_test")
            mb = (fval(r, "gguf_bayt") or 0) / 1e6
            if not (p and mb):
                continue
            ratio = base_mb / mb
            blabs.append(f"{name}\n({mb:.1f} MB · {ratio:.1f}×)")
            bvals.append((p - base_ppl) / base_ppl * 100.0)
            bcols.append(col)
            bppls.append(p)

    if blabs:
        ys = list(range(len(blabs)))
        bars = ax2.barh(ys, bvals, height=0.56, color=bcols, edgecolor="white", linewidth=1.2, zorder=3)
        for b, v, p in zip(bars, bvals, bppls):
            ax2.text(v + 0.8, b.get_y() + b.get_height() / 2, f"+{v:.2f}%  (PPL {p:.2f})",
                     va="center", ha="left", fontsize=8.4, fontweight="bold", color="#191919")
        ax2.set_yticks(ys)
        ax2.set_yticklabels(blabs, fontsize=8.4)
        ax2.invert_yaxis()
        ax2.set_xlim(0, max(bvals) * 1.48)
    ax2.set_xlabel(f"64,5M F16 tabanına göre PPL artışı (%, F16 = {base_ppl:.2f}) ↓" if base_ppl else "ΔPPL (%)")
    ax2.set_title("Küçülme Oranı vs Kalite Kaybı (PTQ & QAT)", loc="left", fontsize=10.8, fontweight="bold")

    fig.tight_layout()
    out = OUT_DIR / "04_iso_param_pareto.png"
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
    ):
        p = fn()
        print("Üretildi:", p)


if __name__ == "__main__":
    main()
