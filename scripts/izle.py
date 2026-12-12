"""Eğitim koşusunu terminalden izlemek için özet ekran.

Kullanım (depo kökünden):
  python scripts/izle.py iso-f16-lr3e-3                 # tek sefer yazdır
  python scripts/izle.py iso-f16-lr3e-3 --ref iso-f16   # val loss'u başka koşuyla karşılaştır
  watch -n 30 .venv/bin/python scripts/izle.py iso-f16-lr3e-3 --ref iso-f16   # 30 sn'de bir yenile

results/logs/<run_id>.jsonl dosyasını okur; hiçbir şeye yazmaz.
"""
import argparse
import json
import subprocess
import time
from pathlib import Path


def oku(run_id):
    p = Path("results/logs") / f"{run_id}.jsonl"
    if not p.exists():
        return None, p
    rows = []
    for line in p.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # yazılmakta olan son satır
    return rows, p


def sure(s):
    s = int(s)
    return f"{s // 3600}sa {s % 3600 // 60:02d}dk" if s >= 3600 else f"{s // 60}dk {s % 60:02d}sn"


def gpu():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout.strip()
        t, w, u, m, mt = [x.strip() for x in out.split(",")]
        return f"{t} °C  {float(w):.0f} W  kullanım %{u}  bellek {m}/{mt} MiB"
    except Exception:
        return "nvidia-smi okunamadı"


def servis(run_id):
    try:
        return subprocess.run(["systemctl", "--user", "is-active", f"{run_id}-train"],
                              capture_output=True, text=True, timeout=5).stdout.strip() or "?"
    except Exception:
        return "?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_id")
    ap.add_argument("--ref", default=None, help="val loss karşılaştırması için ikinci koşu")
    ap.add_argument("--son", type=int, default=6, help="gösterilecek son train satırı sayısı")
    a = ap.parse_args()

    rows, p = oku(a.run_id)
    if rows is None:
        print(f"log yok: {p}")
        return
    meta = next((r for r in rows if r["type"] == "meta"), {})
    plan = meta.get("plan", {})
    toplam = plan.get("total", 0)
    tps = plan.get("tok_per_step", 262144)
    train = [r for r in rows if r["type"] == "train"]
    val = [r for r in rows if r["type"] == "val"]
    bitti = any(r["type"] == "end" for r in rows)
    spike = [r for r in rows if r["type"] == "spike"]

    adim = train[-1]["step"] if train else 0
    if bitti and val:
        adim = max(adim, val[-1]["step"])
    oran = adim / toplam if toplam else 0
    bar = "█" * int(oran * 40) + "░" * (40 - int(oran * 40))
    yas = time.time() - p.stat().st_mtime

    print(f"Koşu: {a.run_id}   servis: {servis(a.run_id)}   {'BİTTİ' if bitti else ''}")
    print(f"[{bar}] {adim}/{toplam} adım (%{oran * 100:.1f})")
    if train and not bitti:
        t = train[-1]
        kalan = (toplam - adim) * tps / max(t["tok_per_s"], 1)
        bitis = time.strftime("%H:%M", time.localtime(time.time() + kalan))
        print(f"hız {t['tok_per_s'] / 1000:.0f}k tok/s   kalan ~{sure(kalan)}   bitiş ~{bitis}"
              f"   son log {sure(yas)} önce")
        if yas > 300:
            print("!! log 5 dakikadır güncellenmedi: koşu durmuş olabilir")
    print(f"GPU: {gpu()}")
    print(f"spike: {len(spike)}")

    print("\nSon train adımları")
    print(f"{'adım':>6} {'loss':>8} {'lr':>10} {'grad_norm':>10}")
    for t in train[-a.son:]:
        print(f"{t['step']:>6} {t['loss']:>8.4f} {t['lr']:>10.2e} {t['grad_norm']:>10.3f}")

    ref = {}
    if a.ref:
        rrows, _ = oku(a.ref)
        ref = {r["step"]: r["val_loss"] for r in (rrows or []) if r["type"] == "val"}
    print("\nVal loss" + (f" (karşılaştırma: {a.ref})" if a.ref else ""))
    print(f"{'adım':>6} {'val':>8}" + (f" {a.ref[:10]:>10} {'fark':>8}" if a.ref else ""))
    for v in val:
        s = f"{v['step']:>6} {v['val_loss']:>8.4f}"
        if a.ref and v["step"] in ref:
            s += f" {ref[v['step']]:>10.4f} {v['val_loss'] - ref[v['step']]:>+8.4f}"
        print(s)


if __name__ == "__main__":
    main()
