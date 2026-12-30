#!/usr/bin/env python3
"""Eğitilmiş modeli GGUF'a aktarır ve istenen biçime kuantize eder (G-05, G-14).

Akış:
  hf/  --convert_hf_to_gguf-->  <ad>-f16.gguf  --llama-quantize-->  <ad>-<biçim>.gguf
  ardından üç kontrol:
    1) tip:   her tensör beklenen tipte mi (normlar F32, geri kalanı hedef biçim)
    2) boyut: dosya, scripts/model_size.py hesabından %2'den fazla sapıyor mu
    3) kayıpsızlık (QAT modellerde: ternary -> tq2_0, q4k -> q4_k): GGUF, hf/'deki
       eğitimde görülen ağırlıklarla birebir aynı mı
  Kontrollerden biri tutmazsa betik hata koduyla (1) çıkar.

Kullanım (depo kökünden):
  python scripts/export_gguf.py runs/fp-ref                          # yalnız F16 (eski davranış)
  python scripts/export_gguf.py runs/p01-tq2-lr1e-3 --format tq2_0
  python scripts/export_gguf.py runs/iso-q4 --format q4_0
  python scripts/export_gguf.py runs/iso-q4 --ckpt ckpt_0.90.pt      # önce kontrol noktasını HF'ye çevirir

Biçimler ve llama-quantize ayarları (bkz. usermanuel/01-gguf-donusturme.md):
  f16    kuantizasyon yok
  q8_0   Q8_0    --pure, embedding/çıkış q8_0
  q4_0   Q4_0    --pure, embedding/çıkış q4_0
  q4_k   Q4_K_S  --pure, embedding/çıkış q4_k   (--pure ile hepsi Q4_K)
  tq2_0  TQ2_0   --pure, embedding/çıkış tq2_0
  tq1_0  TQ1_0   --pure, embedding/çıkış tq1_0   (E-C: aynı üç değerli model, 1,69 bit/ağırlık)
Embedding/çıkış tipi açıkça verilir; verilmezse llama-quantize Q6_K seçer ve bütçe aşılır (G-16).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bitirme.config import ROOT, resolve  # noqa: E402

LLAMA_DIR = Path(os.environ.get("LLAMA_CPP_DIR", ROOT / "third_party" / "llama.cpp"))
SCRIPTS = Path(__file__).resolve().parent

# biçim -> (llama-quantize tip adı, embedding/çıkış tipi, GGUF'ta beklenen tensör tipi)
FORMATS = {
    "f16": (None, None, "F16"),
    "q8_0": ("Q8_0", "q8_0", "Q8_0"),
    "q4_0": ("Q4_0", "q4_0", "Q4_0"),
    "q4_k": ("Q4_K_S", "q4_k", "Q4_K"),
    "tq2_0": ("TQ2_0", "tq2_0", "TQ2_0"),
    "tq1_0": ("TQ1_0", "tq1_0", "TQ1_0"),
}
SIZE_TOL = 0.02  # R-1: hesap ile gerçek dosya arasında izin verilen fark


def run(cmd: list[str], quiet: bool = True) -> str:
    """Komutu çalıştırır; hata olursa çıktısını gösterip durur."""
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout[-3000:], res.stderr[-3000:], sep="\n")
        sys.exit(f"HATA: komut başarısız: {' '.join(map(str, cmd[:2]))} …")
    return res.stdout + res.stderr


def to_gguf(hf: Path, out: Path, name: str, outtype: str = "f16") -> None:
    run([sys.executable, str(LLAMA_DIR / "convert_hf_to_gguf.py"), str(hf),
         "--outtype", outtype, "--outfile", str(out), "--model-name", name])


# Ara dosyanın tipi. Q4_K QAT ağırlıkları (ölçek x q - min) fp16'da birebir temsil edilmez;
# F16 ara dosya onları hafifçe kaydırırdı. F32 ara dosya llama-quantize'a eğitimdeki değerleri
# aynen verir. TQ2_0'da ±γ fp16'da birebir temsil edildiği için F16 yeterli (ve dosya yarı boyutta).
INTERMEDIATE = {"q4_k": "f32"}


def quantize(src: Path, dst: Path, fmt: str, threads: int) -> None:
    qtype, side, _ = FORMATS[fmt]
    tool = LLAMA_DIR / "build" / "bin" / "llama-quantize"
    log = run([str(tool), "--pure", "--token-embedding-type", side, "--output-tensor-type", side,
               str(src), str(dst), qtype, str(threads)])
    # llama-quantize bir tensörü istenen tipe çeviremezse "fallback" yazar (PLAN B-2)
    bad = [line for line in log.splitlines() if "fallback" in line.lower()]
    if bad:
        print("\n".join(bad[:10]))
        sys.exit("HATA: llama-quantize bazı tensörleri başka tipe düşürdü (yukarıda)")


def check_types(path: Path, fmt: str) -> bool:
    """Normlar F32, geri kalan her tensör hedef tipte olmalı."""
    import gguf
    want = FORMATS[fmt][2]
    wrong = []
    for t in gguf.GGUFReader(str(path)).tensors:
        expected = "F32" if t.name.endswith("norm.weight") else want
        if t.tensor_type.name != expected:
            wrong.append(f"{t.name}={t.tensor_type.name} (beklenen {expected})")
    counts: dict[str, int] = {}
    for t in gguf.GGUFReader(str(path)).tensors:
        counts[t.tensor_type.name] = counts.get(t.tensor_type.name, 0) + 1
    print(f"  tip     : {', '.join(f'{n} {k}' for k, n in sorted(counts.items()))}", end="")
    if wrong:
        print("  -> HATA")
        for w in wrong[:10]:
            print(f"            {w}")
        return False
    print("  -> tamam")
    return True


def check_size(path: Path, hf: Path, fmt: str) -> bool:
    """scripts/model_size.py'nin hesabıyla gerçek dosya boyutunu karşılaştırır."""
    spec = importlib.util.spec_from_file_location("model_size", SCRIPTS / "model_size.py")
    ms = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ms)
    cfg = json.loads((hf / "config.json").read_text())
    side = FORMATS[fmt][1] or "f16"
    est = ms.estimate(cfg, fmt, side, side)["file_bytes"]
    real = path.stat().st_size
    diff = (real - est) / est
    ok = abs(diff) <= SIZE_TOL
    print(f"  boyut   : {real:,} bayt ({real / 1e6:.2f} MB), hesap {est:,}, fark {diff:+.3%}"
          f"  -> {'tamam' if ok else 'HATA (%2 sınırı aşıldı)'}")
    return ok


def qat_kind(run_dir: Path) -> str | None:
    """Koşunun model ayarındaki quant alanı (ternary | q4k | None), logun meta kaydından.

    Eğitimde kuantize edilmiş (QAT) bir model hedef biçime çevriliyorsa dışa aktarma
    kayıpsız olmalı; düz eğitilmiş (PTQ) modelde fark beklenir.
    """
    import yaml
    logs = [ROOT / "results" / "logs" / f"{run_dir.name}.jsonl", *sorted(run_dir.glob("*.jsonl"))]
    log = next((p for p in logs if p.exists()), None)  # deneme koşularında log run_dir içinde olabilir
    if log is None:
        return None
    meta = json.loads(log.read_text().splitlines()[0])
    if meta.get("type") != "meta":
        return None
    model_yaml = resolve(meta["cfg"]["model"])
    return (yaml.safe_load(model_yaml.read_text()) or {}).get("quant")


# hangi QAT türü hangi biçimde kayıpsız olmalı
LOSSLESS = {"tq2_0": "ternary", "tq1_0": "ternary", "q4_k": "q4k"}
# tensör başına izin verilen farklı eleman oranı. TQ2_0 birebir olmalı. Q4_K'da llama-quantize
# nadir blokların ölçek/min'ini bizim min-max'tan farklı seçebiliyor (iso-q4k-lr1.5e-3:
# token_embd'de 8192 bloğun 1'i, 32 eleman); asıl ölçüt llama_ppl.py --compare (≤ %0,1).
MISMATCH_TOL = {"tq2_0": 0.0, "tq1_0": 0.0, "q4_k": 0.005}


def check_lossless(path: Path, hf: Path, tol: float = 0.0) -> bool:
    """scripts/export/check_gguf_vs_hf.py'yi çalıştırır; çıkış kodu 0 ise birebir aynı."""
    res = subprocess.run([sys.executable, str(SCRIPTS / "export" / "check_gguf_vs_hf.py"), str(hf), str(path),
                          "--max-mismatch-frac", str(tol)], capture_output=True, text=True)
    ok = res.returncode == 0
    within = "TOLERANS İÇİNDE" in res.stdout
    print(f"  kayıpsız: {('tolerans içinde (≤ %g) -> tamam' % tol) if within else 'birebir aynı -> tamam' if ok else 'FARK VAR -> HATA'}")
    if within:
        print("\n".join("            " + l.strip() for l in res.stdout.splitlines() if "farklı eleman oranı" in l))
    if not ok:
        print(res.stdout[-2000:], res.stderr[-2000:], sep="\n")
    return ok


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path, help="ör. runs/fp-ref")
    p.add_argument("--format", default="f16", choices=sorted(FORMATS), help="hedef biçim (varsayılan f16)")
    p.add_argument("--ckpt", default=None, help="run_dir içindeki kontrol noktası; verilirse hf_<ad>/ üretilir")
    p.add_argument("--out", type=Path, default=None, help="varsayılan: <run_dir>/<ad>-<biçim>.gguf")
    p.add_argument("--threads", type=int, default=6, help="llama-quantize iş parçacığı sayısı")
    args = p.parse_args()

    run_dir = resolve(args.run_dir)
    name = run_dir.name
    if args.ckpt:
        from bitirme.train import checkpoint_to_hf  # torch gerektirir; yalnız gerekirse yüklenir
        stem = Path(args.ckpt).stem
        hf = checkpoint_to_hf(run_dir / args.ckpt, run_dir / f"hf_{stem}")
        name = f"{name}-{stem}"
    else:
        hf = run_dir / "hf"
    if not (hf / "config.json").exists():
        sys.exit(f"HATA: {hf} yok; eğitim bitmemiş olabilir (ya da --ckpt ver)")

    mid = INTERMEDIATE.get(args.format, "f16")
    f16 = run_dir / f"{name}-{mid}.gguf"
    out = resolve(args.out) if args.out else run_dir / f"{name}-{args.format}.gguf"

    print(f"[1/2] hf -> {mid.upper()} GGUF: {f16.name}")
    to_gguf(hf, f16 if args.format != "f16" else out, name, mid if args.format != "f16" else "f16")
    if args.format != "f16":
        print(f"[2/2] {mid.upper()} -> {args.format.upper()}: {out.name}")
        quantize(f16, out, args.format, args.threads)

    print("Kontroller:")
    ok = check_types(out, args.format)
    ok &= check_size(out, hf, args.format)
    if args.format in LOSSLESS:
        kind = qat_kind(run_dir)
        if kind == LOSSLESS[args.format]:
            ok &= check_lossless(out, hf, MISMATCH_TOL[args.format])
        else:
            print(f"  kayıpsız: atlandı (model {kind or 'düz'} eğitilmiş; {args.format} PTQ, fark beklenir)")

    print(f"\n{out}  ({out.stat().st_size / 2**20:.2f} MiB)")
    if not ok:
        sys.exit("SONUÇ: kontrollerden en az biri tutmadı; dosyayı ölçümde kullanma")
    print("SONUÇ: hazır")


if __name__ == "__main__":
    main()
