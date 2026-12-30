#!/usr/bin/env python3
"""E-A: veri ölçeklemesi — TQ2_0 ile Q4 kollarının farkı token sayısıyla nasıl değişiyor?

Ana koşular (5120 adım, D = 1,342 B token, WSD: düşüş 3430. adımda, son %33) sabit evrede
ckpt_0.25.pt (1280. adım) ve ckpt_0.50.pt (2560. adım) kaydetti. Bu kayıtlardan aynı WSD
biçiminde kısa soğuma dalları açılır (train.init_shorten): dal, aynı ısınma ve sabit evreyle
daha az token'da biten bir koşunun birebir aynısıdır (tests/test_train.py).

  nokta   kaynak kayıt     toplam adım   düşüş        token
  0.50b   ckpt_0.25.pt     1910          1280-1910    500.695.040
  1.00b   ckpt_0.50.pt     3820          2560-3820    1.001.390.080
  1.34b   (ana koşu)       5120          3430-5120    1.342.177.280

Düşüş payı 630/1910 = 1260/3820 = %32,98 (ana koşularda %33,01). 0,9T noktaları tam adıma
denk gelir (1719, 3438): Q4_K QAT dalları ana koşulardaki gibi son %10'da açılır.

Koşular (tohum başına):
  ea-q4-<nokta>    29,4 M BF16 gövde (iso-q4-lr1.5e-3[-s2]); Q4_0 PTQ yerelde
  ea-q4k-<nokta>   ea-q4-<nokta>'nın ckpt_0.90.pt'sinden Q4_K QAT dalı (iso-q4k gibi)
  ea-tq2-<nokta>   64,5 M ternary QAT (iso-tq2 / iso-tq2-lr1e-3-s2)
Tohum 2'nin koşu adları -s2 ile biter.

Kullanım (Colab, repo /content/repo, Drive DRIVE_ROOT):
  python scripts/ea_data_scaling.py run --root /content/drive/MyDrive/bitirme --seeds 1,2 --require-gpu A100
  python scripts/ea_data_scaling.py run --root ... --seeds 1 --dry-run      # yalnız planı yaz
  python scripts/ea_data_scaling.py summary --root ...                      # val loss tablosu
Yerelde koşturmak (RTX 3050; kaynak kayıtlar depodaki runs/'ta, çıktılar ayrı bir köke):
  python scripts/ea_data_scaling.py run --root ea_yerel --src-runs runs --seeds 1
Yerelde (Drive'dan runs/ea-*/hf, logs/ea-*.jsonl ve ppl/ea-*_test_pt.json indirildikten sonra):
  python scripts/ea_data_scaling.py local                 # GGUF'a aktar + llama.cpp test PPL
  python scripts/ea_data_scaling.py summary --root .      # val + llama.cpp bpb tablosu
Biten koşular atlanır; yarım kalan Drive'daki latest.pt'den sürer (aynı komutu tekrar çalıştır).

Kaynak kayıtlar root/runs/<kaynak>/ckpt_0.25.pt ve ckpt_0.50.pt'de olmalı. iso-tq2 (tohum 1)
yerelde (RTX 3050) koşulduğu için onun iki kaydı Drive'a elle yüklenmelidir.
"""

from __future__ import annotations

import argparse
import copy
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bitirme.config import ROOT, load_yaml  # noqa: E402

TPS = 262_144                     # adım başına token (512 dizi x 512 bağlam)
POINTS = {                        # nokta -> (kaynak kayıt adımı, toplam adım)
    "0.50b": (1280, 1910),
    "1.00b": (2560, 3820),
}
FULL_STEPS = 5120
SOURCES = {                       # (kol, tohum) -> ana koşu
    ("q4", 1): "iso-q4-lr1.5e-3",
    ("q4", 2): "iso-q4-lr1.5e-3-s2",
    ("tq2", 1): "iso-tq2",
    ("tq2", 2): "iso-tq2-lr1e-3-s2",
}
FULL_Q4K = {1: "iso-q4k-lr1.5e-3", 2: "iso-q4k-lr1.5e-3-s2"}
Q4K_MODEL = "configs/models/iso-q4k.yaml"
CKPT_NAME = {1280: "ckpt_0.25.pt", 2560: "ckpt_0.50.pt"}
ARM_OF = {"q4": "q4", "q4k": "q4", "tq2": "tq2"}   # micro-batch tablosundaki kol


def run_id(kind: str, point: str, seed: int) -> str:
    return f"ea-{kind}-{point}" + ("" if seed == 1 else f"-s{seed}")


def source_cfg(src: str) -> dict:
    """Ana koşunun ayarı (repo configs/runs/<src>.yaml)."""
    return load_yaml(ROOT / "configs" / "runs" / f"{src}.yaml")


def short_cfg(kind: str, point: str, seed: int, root: Path, src_runs: Path | None = None) -> dict:
    """Ana koşunun sabit evre kaydından kısa soğuma dalı (init_shorten).
    src_runs: kaynak kayıtların klasörü (varsayılan root/runs; yerelde depo runs/)."""
    src = SOURCES[(kind, seed)]
    start, total = POINTS[point]
    c = copy.deepcopy(source_cfg(src))
    c["run_id"] = run_id(kind, point, seed)
    tr = c["train"]
    tr["init_from"] = str(Path(src_runs or root / "runs") / src / CKPT_NAME[start])
    tr["init_shorten"] = True
    tr["tokens"] = total * TPS
    tr["wsd_decay_start_tokens"] = start * TPS
    # 0,9T kaydı yalnız Q4_K dalı için gerekir; TQ2'de kalıcı kayıt yok (Drive'da kayıt başına ~770 MB)
    c["checkpoint"]["at_fracs"] = [0.9] if kind == "q4" else []
    return c


def q4k_cfg(point: str, seed: int, root: Path, src_runs: Path | None = None) -> dict:
    """Kısa Q4 koşusunun 0,9T kaydından Q4_K QAT dalı (iso-q4k'nın kısa karşılığı)."""
    base = short_cfg("q4", point, seed, root, src_runs)
    c = copy.deepcopy(base)
    c["run_id"] = run_id("q4k", point, seed)
    c["model"] = Q4K_MODEL
    tr = c["train"]
    tr.pop("init_shorten")
    tr["init_from"] = str(root / "runs" / base["run_id"] / "ckpt_0.90.pt")
    c["eval"]["every_tokens"] = 16_777_216     # iso-q4k gibi: dalda 64 adımda bir val
    return c


def plan(seeds: list[int], root: Path, src_runs: Path | None = None) -> list[tuple[str, dict]]:
    """Koşturma sırası: önce kısa ve ucuz olanlar (sonuç erken gelsin)."""
    out = []
    for seed in seeds:
        for point in POINTS:
            out.append(("q4", short_cfg("q4", point, seed, root, src_runs)))
            out.append(("q4k", q4k_cfg(point, seed, root, src_runs)))
            out.append(("tq2", short_cfg("tq2", point, seed, root, src_runs)))
    return out


def cmd_run(args) -> None:
    import bitirme.pipeline as pl

    root = Path(args.root)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    jobs = plan(seeds, root, Path(args.src_runs).resolve() if args.src_runs else None)
    missing = sorted({c["train"]["init_from"] for k, c in jobs if k != "q4k"
                      and not Path(c["train"]["init_from"]).exists()})
    for k, c in jobs:
        st = pl.run_status(root, c["run_id"])
        print(f"  {c['run_id']:<22} {c['train']['tokens'] / 1e9:.3f} B token  <- "
              f"{Path(c['train']['init_from']).parent.name}/{Path(c['train']['init_from']).name}  [{st.describe()}]")
    if missing:
        print("\nEKSİK KAYNAK KAYITLAR:\n  " + "\n  ".join(missing))
        if not args.dry_run:
            sys.exit("HATA: önce bu kayıtları Drive'a koy")
    if args.dry_run:
        return

    gpu = pl.gpu_name(args.device)
    mbs: dict[str, int | None] = {}
    for kind, c in jobs:
        rid = c["run_id"]
        if pl.run_status(root, rid).state == "bitti":
            print(f"[atla] {rid}: bitti")
            continue
        cfg_path = pl.write_cfg(root, c, f"scripts/ea_data_scaling.py ({kind})")
        arm = ARM_OF[kind]
        mb = mbs.get(arm) or (args.micro_batch or pl.auto_micro_batch(arm, gpu))
        print(f"\n{'#' * 72}\n# {rid}  (micro-batch {mb or 'config'})\n{'#' * 72}")
        mbs[arm] = pl.run_train(cfg_path, c, root, mb, require_gpu=args.require_gpu, device=args.device)
        if not args.no_ppl:
            pl.run_ppl(root, rid, device=args.device)
    print("\nBitti. Özet: python scripts/ea_data_scaling.py summary --root", root)


def final_val(root: Path, rid: str) -> float | None:
    """Bitmiş koşunun son val loss'u: önce root/logs/, yoksa depodaki results/logs/ (ana koşular)."""
    import bitirme.pipeline as pl
    for r in (root, ROOT / "results"):
        st = pl.run_status(r, rid)
        if st.state == "bitti":
            return st.last_val
    return None


FORMAT_OF = {"q4": "q4_0", "q4k": "q4_k", "tq2": "tq2_0"}   # kısa koşunun ölçülecek GGUF biçimi


def full_gguf(kind: str, seed: int) -> str:
    """Ana koşunun (1,34 B) ölçülmüş GGUF adı (results/ppl/<ad>_test_llama.json)."""
    rid = {"q4": SOURCES[("q4", seed)], "q4k": FULL_Q4K[seed], "tq2": SOURCES[("tq2", seed)]}[kind]
    return f"{rid}-{FORMAT_OF[kind]}"


def cmd_local(args) -> None:
    """Yerelde: her bitmiş kısa koşuyu GGUF'a aktarır (kontrollerle) ve llama.cpp test PPL ölçer."""
    import subprocess
    py = sys.executable
    runs = Path(args.runs).resolve() if args.runs else ROOT / "runs"
    for kind, c in plan([1, 2], ROOT):
        rid = c["run_id"]
        run_dir = runs / rid
        if not (run_dir / "hf" / "config.json").exists():
            print(f"[atla] {rid}: {run_dir}/hf yok (bitmemiş ya da Drive'dan indirilmemiş)")
            continue
        fmt = FORMAT_OF[kind]
        gguf = run_dir / f"{rid}-{fmt}.gguf"
        out = ROOT / "results" / "ppl" / f"{gguf.stem}_test_llama.json"
        if (out.exists() or (ROOT / "results" / "ppl" / out.name).exists()) and not args.force:
            print(f"[atla] {rid}: {out.name} var")
            continue
        subprocess.run([py, str(ROOT / "scripts" / "export_gguf.py"), str(run_dir), "--format", fmt], check=True)
        cmd = [py, str(ROOT / "scripts" / "llama_ppl.py"), str(gguf), "--out", str(out)]
        if args.threads:
            cmd += ["--threads", str(args.threads)]
        subprocess.run(cmd, check=True)


def llama_bpb(name: str) -> float | None:
    """results/ppl/<name>_test_llama.json -> bpb (collect_runs.py ile aynı bayt/token)."""
    import json
    import math
    f = ROOT / "results" / "ppl" / f"{name}_test_llama.json"
    if not f.exists():
        return None
    ppl = json.loads(f.read_text())["ppl"]
    return math.log(ppl) / (BYTES_PER_TOKEN * math.log(2))


BYTES_PER_TOKEN = 3.395763   # test kümesinde puanlanan bayt/token (collect_runs.scored_bytes_per_token)


def cmd_summary(args) -> None:
    """Soğumuş modellerin son val loss'u (BF16 gövde / QAT model) ve TQ2 - Q4 farkı."""
    root = Path(args.root)
    rows = []
    for seed in (1, 2):
        for point, (_, total) in [*POINTS.items(), ("1.34b", (None, FULL_STEPS))]:
            tok = total * TPS
            if point == "1.34b":
                ids = {"q4": SOURCES[("q4", seed)], "q4k": FULL_Q4K[seed], "tq2": SOURCES[("tq2", seed)]}
            else:
                ids = {k: run_id(k, point, seed) for k in ("q4", "q4k", "tq2")}
            v = {k: final_val(root, i) for k, i in ids.items()}
            b = {k: llama_bpb(full_gguf(k, seed) if point == "1.34b" else f"{ids[k]}-{FORMAT_OF[k]}")
                 for k in ids}
            diff = lambda x, y: None if None in (x, y) else x - y  # noqa: E731
            rows.append({"tohum": seed, "nokta": point, "token": tok, **{f"val_{k}": v[k] for k in v},
                         "fark_val_tq2_q4": diff(v["tq2"], v["q4"]),
                         **{f"bpb_{k}": b[k] for k in b},
                         "fark_bpb_tq2_q4_0": diff(b["tq2"], b["q4"]),
                         "fark_bpb_tq2_q4_k": diff(b["tq2"], b["q4k"])})
    fmt = lambda x: "    —   " if x is None else f"{x:8.4f}"  # noqa: E731
    cols = ("val_q4", "val_q4k", "val_tq2", "bpb_q4", "bpb_q4k", "bpb_tq2", "fark_bpb_tq2_q4_0", "fark_bpb_tq2_q4_k")
    print("tohum  nokta  token(B)   val_q4  val_q4k  val_tq2   bpb_Q4_0 bpb_Q4_K bpb_TQ2   TQ2-Q4_0 TQ2-Q4_K")
    for r in rows:
        print(f"  {r['tohum']}    {r['nokta']:<6} {r['token'] / 1e9:6.3f}  " + " ".join(fmt(r[k]) for k in cols))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{out}")
    print("Not: val_q4 BF16 gövdenin kaybıdır (Q4_0 PTQ değil); kesin karşılaştırma bpb (llama.cpp, test) ile.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="kısa soğuma dallarını koştur")
    r.add_argument("--root", required=True, help="runs/, logs/, configs/, ppl/ kökü (Colab: DRIVE_ROOT)")
    r.add_argument("--seeds", default="1,2")
    r.add_argument("--micro-batch", type=int, default=0, help="0 = GPU'ya göre otomatik")
    r.add_argument("--require-gpu", default=None)
    r.add_argument("--device", default=None)
    r.add_argument("--no-ppl", action="store_true", help="PyTorch test PPL'i atla")
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--src-runs", default=None,
                   help="kaynak kayıtların klasörü (varsayılan <root>/runs; yerelde: runs)")
    r.set_defaults(func=cmd_run)
    lo = sub.add_parser("local", help="yerelde GGUF'a aktar + llama.cpp test PPL")
    lo.add_argument("--threads", type=int, default=None)
    lo.add_argument("--force", action="store_true", help="ölçülmüş olanları da yeniden ölç")
    lo.add_argument("--runs", default=None, help="kısa koşuların klasörü (varsayılan depo runs/; yerel koşu: ea_yerel/runs)")
    lo.set_defaults(func=cmd_local)
    s = sub.add_parser("summary", help="val loss + bpb tablosu (logs/ ve results/ppl/'den)")
    s.add_argument("--root", required=True)
    s.add_argument("--out", default=str(ROOT / "results" / "ea" / "val_summary.csv"))
    s.set_defaults(func=cmd_summary)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
