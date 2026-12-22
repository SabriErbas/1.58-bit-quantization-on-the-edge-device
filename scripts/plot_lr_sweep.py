"""P-01 tepe LR taraması grafiği: son val kaybı - LR ve val eğrileri.

Kullanım: python scripts/plot_lr_sweep.py p01-f16 [--out results/figures/p01-f16-lr.png]
results/logs/<önek>-lr*.jsonl dosyalarını okur.
"""
import argparse
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

KOK = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK / "src"))
from bitirme.pipeline import lr_label  # noqa: E402
from bitirme.train import wsd_decay_start  # noqa: E402
# Sıralı mavi rampa (250..700 basamakları; LR küçükten büyüğe açıktan koyuya). n seri için
# eşit aralıklı n basamak seçilir; 4 ve 5 seri beyaz zeminde --ordinal ile doğrulandı.
BASAMAK = ["#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0",
           "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]


def rampa(n: int) -> list[str]:
    if n == 1:
        return [BASAMAK[6]]
    return [BASAMAK[round(i * (len(BASAMAK) - 1) / (n - 1))] for i in range(n)]


MUREKKEP, IKINCIL, IZGARA = "#191919", "#666666", "#e6e6e6"


def oku(yol: pathlib.Path) -> dict:
    kayitlar = [json.loads(s) for s in yol.read_text().splitlines() if s.strip()]
    meta = kayitlar[0]
    val = [(r["step"], r["val_loss"]) for r in kayitlar if r["type"] == "val"]
    return {"lr": float(meta["cfg"]["train"]["lr"]), "val": val, "plan": meta["plan"],
            "tr": meta["cfg"]["train"], "bitti": any(r["type"] == "end" for r in kayitlar)}


def lr_yazi(lr: float) -> str:
    return lr_label(lr).replace(".", ",")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("onek")
    ap.add_argument("--out")
    a = ap.parse_args()
    kosular = sorted((oku(p) for p in (KOK / "results/logs").glob(f"{a.onek}-lr*.jsonl")), key=lambda k: k["lr"])
    if not kosular:
        raise SystemExit(f"results/logs/{a.onek}-lr*.jsonl bulunamadı")
    if len(kosular) > 5:
        raise SystemExit("en çok 5 LR çizilir (rampa 5 seriye kadar doğrulandı)")
    RAMPA = rampa(len(kosular))
    out = pathlib.Path(a.out) if a.out else KOK / "results/figures" / f"{a.onek}-lr.png"
    out.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": IKINCIL,
                         "axes.labelcolor": MUREKKEP, "xtick.color": IKINCIL, "ytick.color": IKINCIL})
    fig, (sol, sag) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.35]})
    for ax in (sol, sag):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=IZGARA, linewidth=0.8)
        ax.set_axisbelow(True)

    # Sol: son val kaybı - tepe LR (log x)
    lrs = [k["lr"] for k in kosular]
    son = [k["val"][-1][1] for k in kosular]
    eniyi = min(range(len(son)), key=son.__getitem__)
    sol.plot(lrs, son, color=BASAMAK[6], linewidth=2, zorder=2)
    for i, (x, y) in enumerate(zip(lrs, son)):
        en = i == eniyi
        sol.scatter(x, y, s=90 if en else 55, color=BASAMAK[9] if en else BASAMAK[6],
                    edgecolor="white", linewidth=2, zorder=3)
        sol.annotate(f"{y:.4f}".replace(".", ","), (x, y), textcoords="offset points",
                     xytext=(0, -16 if en else 9), ha="center", fontsize=9,
                     color=MUREKKEP if en else IKINCIL, fontweight="bold" if en else "normal")
    sol.set_xscale("log")
    sol.xaxis.set_major_locator(FixedLocator(lrs))
    sol.xaxis.set_minor_locator(NullLocator())
    sol.set_xticklabels([lr_yazi(x) for x in lrs])
    pay = (max(son) - min(son)) * 0.18
    sol.set_ylim(min(son) - pay, max(son) + pay)
    sol.set_xlabel("tepe LR (log ölçek)")
    sol.set_ylabel("son val kaybı")
    sol.set_title(f"Son val kaybı  ·  en iyi {lr_yazi(lrs[eniyi])}", loc="left", color=MUREKKEP, fontsize=11)

    # Sağ: val eğrileri
    plan, tr = kosular[0]["plan"], kosular[0]["tr"]
    for x, ad in [(plan["warmup"], "ısınma biter"), (wsd_decay_start(plan, tr), "WSD düşüş başlar")]:
        sag.axvline(x, color=IKINCIL, linewidth=1, linestyle=(0, (3, 3)), zorder=1)
        sag.text(x + 5, 0.03, ad, transform=sag.get_xaxis_transform(), fontsize=8.5, color=IKINCIL, va="bottom")
    for k, renk in zip(kosular, RAMPA):
        adim, kayip = zip(*k["val"])
        sag.plot(adim, kayip, color=renk, linewidth=2, marker="o", markersize=4.5,
                 markeredgecolor="white", markeredgewidth=1, label=f"LR {lr_yazi(k['lr'])}", zorder=2)
    sag.set_xlim(0, plan["total"] + 8)
    sag.set_xlabel(f"adım (adım başına {plan['tok_per_step']:,} token)".replace(",", "."))
    sag.set_ylabel("val kaybı")
    sag.set_title("Val kaybı eğrileri", loc="left", color=MUREKKEP, fontsize=11)
    sag.legend(frameon=False, fontsize=9, labelcolor=MUREKKEP)

    fig.suptitle(f"{a.onek}: tepe LR taraması ({plan['total']} adım, WSD, ısınma {plan['warmup']} adım)",
                 x=0.01, ha="left", fontsize=12, color=MUREKKEP)
    fig.tight_layout()
    fig.savefig(out, dpi=160, facecolor="white")
    print(out)
    for k in kosular:
        print(f"lr {lr_yazi(k['lr']):<7s}  son val {k['val'][-1][1]:.4f}" + ("" if k["bitti"] else "  (bitmedi)"))


if __name__ == "__main__":
    main()
