"""Eğitim akışı: LR taraması -> uç kontrolü -> tam eğitim -> (q4'te) Q4_K QAT dalı -> PyTorch PPL.

Colab defteri (colab_train.ipynb) yalnız ayarları verir ve run_arm() / summary() / package()'ı
çağırır; bütün kararlar burada (yerelde: scripts/pipeline.py, testler: tests/test_pipeline.py).

Klasör düzeni (root; Colab'da DRIVE_ROOT = /content/drive/MyDrive/bitirme):
  root/runs/<run_id>/            kontrol noktaları ve hf/          (train.py --out-dir)
  root/logs/<run_id>.jsonl                                          (train.py --log)
  root/configs/<run_id>.yaml     bu modülün ürettiği koşu ayarı; sonuçlar yerele alınınca
                                 configs/runs/ altına commitlenir (tam ayar logun meta'sında da var)
  root/ppl/<run_id>_test_pt.json PyTorch test perplexity            (eval_ppl.py --out)

Protokol (bütün kollarda aynı; PLAN §2.1, P-01/P-02):
  Tarama: tam koşu şablonunun %10'u (512 adım), warmup 26 adım, aynı WSD oranları, val ve
    latest.pt 64 adımda bir; geri kalan her şey şablondan (repodaki p01-*/p02-* dosyalarıyla aynı,
    tests/test_pipeline.py sınar). Yalnız tohum 1'de koşar; tohum 2+ tohum 1'in sonucunu kullanır.
  Karar: yalnız biten koşular; en düşük son val kazanır. Kazanan istenen ızgaranın ucundaysa
    LREdgeStop ile durulur ve eklenecek LR önerilir (defterde EK_LR'ye yazılır). İki yandan
    sarılıysa tam eğitim o LR ile başlar.
  q4: tam eğitim bitince 0,90 kaydından Q4_K QAT dalı (configs/runs/iso-q4k.yaml şablonu; LR ve
    program kaynaktan, train.check_branch denetler).
  Micro-batch donanım ayarıdır (train.with_micro_batch): GPU'ya göre seçilir, bellek yetmezse
    yarıya inip latest.pt'den sürer; eğitim matematiği değişmez.
"""

from __future__ import annotations

import copy
import datetime as dt
import json
import math
import os
import re
import subprocess
import sys
import zipfile
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import yaml

from .config import ROOT, load_yaml, resolve


class PipelineError(RuntimeError):
    """Akış devam edemez (ayar çatışması, eksik kaynak, train.py hatası)."""


class LREdgeStop(PipelineError):
    """Taramanın kazananı ızgaranın ucunda: yeni LR eklenmeden tam eğitime geçilmez."""


@dataclass(frozen=True)
class Arm:
    """Bir deney kolu: tam koşu şablonu, tarama öneki ve varsayılan LR ızgarası."""
    name: str
    template: str                         # tam koşu şablonu (configs/runs/iso-*.yaml)
    sweep_prefix: str                     # tarama run_id öneki (mevcut adlarla aynı: Drive'dakiler tanınır)
    grid: tuple[str, ...]                 # varsayılan LR ızgarası
    qat_template: str | None = None       # varsa tam koşudan sonra 0,90'dan dallanan tek QAT şablonu
    qat_templates: tuple[str, ...] = ()   # birden çok QAT dalı (ör. p65-f16: WSD devam + ParetoQ reset)
    sweep_warmup: int | None = None       # taramada sabit ısınma adımı (None -> şablonun 1/10'u)

    def qats(self) -> tuple[str, ...]:
        out = [self.qat_template] if self.qat_template else []
        out += [t for t in self.qat_templates if t not in out]
        return tuple(out)


ARMS: dict[str, Arm] = {
    "f16": Arm("f16", "configs/runs/iso-f16.yaml", "p01-f16", ("1e-3", "2e-3", "3e-3", "5e-3")),
    "q8": Arm("q8", "configs/runs/iso-q8.yaml", "p01-q8", ("6e-4", "1e-3", "2e-3", "3e-3", "5e-3")),
    "q4": Arm("q4", "configs/runs/iso-q4.yaml", "p02-q4", ("5e-4", "8.5e-4", "1.5e-3", "2.5e-3"),
              qat_template="configs/runs/iso-q4k.yaml"),
    "tq2": Arm("tq2", "configs/runs/iso-tq2.yaml", "p01-tq2", ("6e-4", "1e-3", "1.5e-3")),
    # 64,5 M BF16 (tq2-64m mimarisi): AS1 iso-parameter + AS2 FP gövdesi (SABRI_GOREVLER Madde 1).
    # Tarama: sabit 128 adım ısınma (Denetim E1), 5 nokta (Kaplan 7,4e-4 .. Bertan adayı 3e-3).
    # QAT dalları: 0,90T (4608) kaydından (A) standart WSD ternary + (B) ParetoQ ternary + (C) Q4_K QAT.
    "p65-f16": Arm("p65-f16", "configs/runs/iso-p65-f16.yaml", "p05-p65-f16",
                   ("6e-4", "1e-3", "1.5e-3", "2e-3", "3e-3"),
                   qat_templates=("configs/runs/a2-tq2-qat.yaml",
                                  "configs/runs/a2-tq2-paretoq.yaml",
                                  "configs/runs/iso-p65-q4k.yaml"),
                   sweep_warmup=128),
    # ~50 M FP16, Chinchilla (25 x N, 4800 adım); iso-byte deneyinin dışında. Sabit 128 adım ısınma.
    "f16-50m": Arm("f16-50m", "configs/runs/fp-50m.yaml", "p04-f16-50m", ("6e-4", "1e-3", "1.5e-3", "2.5e-3"),
                   sweep_warmup=128),
}

SWEEP_DIV = 10          # tarama = tam koşunun 1/10'u (512 adım)
SWEEP_EVALS = 8         # taramada val (ve latest.pt) sayısı: 64 adımda bir
QAT_FRAC = 0.9          # QAT dalının kaynağı: ckpt_0.90.pt (4608. adım)
NICE = (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8)   # önerilen LR'ler bu "güzel" değerlere yuvarlanır

# GPU adında geçen ad -> kol başına micro-batch (512'yi tam bölmeli). Ölçü: L4'te Q8 128 x 4
# ~8 GB (12 Ara); Q4 ~1,5x, TQ2 ~2x bellek ister. Bellek yetmezse run_train yarıya indirir.
# Sıra önemli: ilk eşleşen anahtar (kolu içeren) kullanılır; "80GB" A100 80 GB'ı 40 GB'tan ayırır.
# f16-50m: dizi başına ~0,15 GB (tahmin: 14 katman x 512 genişlik x 512 ctx) + ~0,8 GB sabit.
# p65-f16: tq2-64m mimarisi (8 katman x 768 genişlik); A100 40 GB'ta 128 ~17-19 GB.
AUTO_MICRO_BATCH = {
    "80GB": {"f16-50m": 256, "p65-f16": 256},
    "L4": {"f16": 128, "q8": 128, "q4": 128, "tq2": 64, "f16-50m": 64, "p65-f16": 64},
    "A100": {"f16": 256, "q8": 256, "q4": 256, "tq2": 128, "f16-50m": 128, "p65-f16": 128},
    "H100": {"f16": 256, "q8": 256, "q4": 256, "tq2": 128, "f16-50m": 256, "p65-f16": 256},
}
OOM_PATTERNS = ("OutOfMemoryError", "CUDA out of memory")
QUIET_ENV = {"USE_TF": "0", "TF_CPP_MIN_LOG_LEVEL": "3", "PYTHONUNBUFFERED": "1",
             "TRANSFORMERS_NO_ADVISORY_WARNINGS": "1"}


# ---------------------------------------------------------------- LR yazımı ve öneri

def lr_label(x: str | float) -> str:
    """LR'nin run_id'deki yazımı: 0.00085 -> '8.5e-4', 1e-3 -> '1e-3' (mevcut adlarla aynı)."""
    v = float(x)
    if not v > 0:
        raise ValueError(f"LR pozitif olmalı: {x!r}")
    m, e = f"{v:.6e}".split("e")
    return f"{m.rstrip('0').rstrip('.')}e{int(e)}"


def lr_list(grid: str | tuple | list | None, extra: str | tuple | list | None = None) -> list[str]:
    """Izgara + ek LR'ler -> tekrarsız, küçükten büyüğe etiket listesi.
    Metin verilirse virgül, noktalı virgül ya da boşlukla ayrılır."""
    out = []
    for part in (grid, extra):
        if not part:
            continue
        items = re.split(r"[,;\s]+", part.strip()) if isinstance(part, str) else list(part)
        out += [lr_label(i) for i in items if str(i).strip()]
    return sorted(set(out), key=float)


def suggest_lr(best: str, side: str) -> str:
    """Uçtaki kazanan için eklenecek LR: alt uçta <= best/1,6, üst uçta >= best*1,6 olan en yakın
    güzel değer (5e-4 -> 3e-4, 1e-3 -> 6e-4, 2,5e-3 -> 4e-3, 5e-3 -> 8e-3)."""
    v = float(best)
    target = v / 1.6 if side == "alt" else v * 1.6
    e0 = math.floor(math.log10(target))
    cands = sorted(m * 10.0 ** e for e in range(e0 - 1, e0 + 2) for m in NICE)
    tol = 1e-9 * target
    pick = max(c for c in cands if c <= target + tol) if side == "alt" else min(c for c in cands if c >= target - tol)
    return lr_label(pick)


# ---------------------------------------------------------------- config türetme

def tok_per_step(cfg: dict) -> int:
    tr = cfg["train"]
    return int(tr["batch_size"]) * int(tr["grad_accum"]) * int(tr["ctx"])


def global_batch(cfg: dict) -> int:
    return int(cfg["train"]["batch_size"]) * int(cfg["train"]["grad_accum"])


def sweep_cfg(template: dict, lr: str, run_id: str, warmup_steps: int | None = None) -> dict:
    """Tarama koşusu: şablonun 1/10'u; WSD düşüş oranı korunur.
    warmup_steps verilirse sabit ısınma adımı kullanılır (ör. 128, Denetim E1);
    verilmezse şablon ısınmasının 1/10'u (eski P-01/P-02 kuralı: 26 adım)."""
    c = copy.deepcopy(template)
    tps = tok_per_step(c)
    steps = int(c["train"]["tokens"]) // tps
    if steps % SWEEP_DIV or (steps // SWEEP_DIV) % SWEEP_EVALS:
        raise ValueError(f"{steps} adım {SWEEP_DIV} x {SWEEP_EVALS}'e bölünmüyor")
    s_steps = steps // SWEEP_DIV
    warm = (int(warmup_steps) if warmup_steps is not None
            else round(int(c["train"].get("warmup_tokens", 0)) / tps / SWEEP_DIV))
    if warm < 0 or warm >= s_steps:
        raise ValueError(f"tarama ısınması ({warm}) [0, {s_steps}) aralığında olmalı")
    every = s_steps // SWEEP_EVALS * tps
    c["run_id"] = run_id
    c["train"].pop("init_from", None)
    c["train"].update(tokens=s_steps * tps, warmup_tokens=warm * tps, lr=float(lr))
    c["eval"]["every_tokens"] = every
    c["checkpoint"] = {"every_tokens": every, "at_fracs": []}
    return c


def full_cfg(template: dict, lr: str, run_id: str, seed: int) -> dict:
    """Tam koşu: şablon aynen; yalnız run_id, tepe LR ve init tohumu."""
    c = copy.deepcopy(template)
    c["run_id"], c["seed"] = run_id, int(seed)
    c["train"]["lr"] = float(lr)
    return c


def qat_cfg(template: dict, lr: str, run_id: str, seed: int, init_from: Path) -> dict:
    """QAT dalı: şablon aynen; run_id, tohum ve kaynağın kontrol noktası.
    Standart WSD devamında LR kaynaktan alınır (check_branch şartı); bağımsız ParetoQ
    dalında (init_reset_opt: true) şablonun kendi QAT LR'si korunur."""
    c = copy.deepcopy(template)
    c["run_id"], c["seed"] = run_id, int(seed)
    if not c["train"].get("init_reset_opt"):
        c["train"]["lr"] = float(lr)
    c["train"]["init_from"] = str(init_from)
    return c


def program(cfg: dict) -> dict:
    """Karşılaştırma için ayar: micro-batch (donanım ayarı) yerine global batch."""
    c = copy.deepcopy(cfg)
    gb = global_batch(c)
    c["train"].pop("batch_size", None)
    c["train"].pop("grad_accum", None)
    c["train"]["global_batch"] = gb
    c.get("eval", {}).pop("batch_size", None)
    return c


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True).stdout.strip() or "?"
    except OSError:
        return "?"


def write_cfg(root: Path, cfg: dict, source: str) -> Path:
    """Koşu ayarını root/configs/<run_id>.yaml'a yazar. Dosya varsa programı (micro-batch hariç)
    aynı olmalı: devam eden bir koşunun ayarı oturumlar arasında sessizce değişemez."""
    path = root / "configs" / f"{cfg['run_id']}.yaml"
    if path.exists():
        old = load_yaml(path)
        if program(old) != program(cfg):
            diffs = _dict_diff(program(old), program(cfg))
            raise PipelineError(f"{path} zaten var ve programı farklı (şablon ya da LR değişmiş olabilir):\n  "
                                + "\n  ".join(diffs))
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    head = (f"# Üreten: src/bitirme/pipeline.py (commit {_git_commit()}, {now})\n"
            f"# Kaynak: {source}\n")
    path.write_text(head + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def _dict_diff(a: dict, b: dict, pre: str = "") -> list[str]:
    out = []
    for k in sorted(set(a) | set(b), key=str):
        x, y = a.get(k), b.get(k)
        if isinstance(x, dict) and isinstance(y, dict):
            out += _dict_diff(x, y, f"{pre}{k}.")
        elif x != y:
            out.append(f"{pre}{k}: {x!r} -> {y!r}")
    return out


# ---------------------------------------------------------------- durum okuma

def read_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    recs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:
            continue   # yarım yazılmış son satır
    return recs


@dataclass
class RunStatus:
    run_id: str
    state: str                     # "bitti" | "yarım" | "yok"
    step: int | None = None
    total: int | None = None
    lr: float | None = None
    last_val: float | None = None
    seconds: float | None = None   # bütün başlatmaların toplam süresi
    gpu: str | None = None
    max_mem_gb: float | None = None

    def describe(self) -> str:
        if self.state == "bitti":
            return f"bitti (son val {self.last_val:.4f})"
        if self.state == "yarım":
            return f"yarım (adım {self.step or 0}/{self.total or '?'})"
        return "yok"


def run_status(root: Path, run_id: str) -> RunStatus:
    log, out = root / "logs" / f"{run_id}.jsonl", root / "runs" / run_id
    recs = read_log(log)
    meta = next((r for r in recs if r.get("type") == "meta"), None)
    vals = [r for r in recs if r.get("type") == "val"]
    steps = [r["step"] for r in recs if r.get("type") in ("train", "val", "end") and "step" in r]
    mems = [r["max_mem_gb"] for r in recs if r.get("type") == "train" and "max_mem_gb" in r]
    # "end" kaydı final.pt yazıldıktan sonra gelir; kontrol noktaları sonradan silinse de (Drive'da
    # yer açmak için) biten koşu bitmiş sayılır ve yeniden koşmaz.
    ended = any(r.get("type") == "end" for r in recs)
    if ended:
        state = "bitti"
    elif recs or (out / "latest.pt").exists():
        state = "yarım"
    else:
        state = "yok"
    seconds, seg = 0.0, 0.0
    for r in recs:                               # her başlatma (meta/resume) kendi saatini sıfırlar
        if r.get("type") in ("meta", "resume"):
            seconds, seg = seconds + seg, 0.0
        elif "elapsed_s" in r:
            seg = float(r["elapsed_s"])
    return RunStatus(
        run_id=run_id, state=state, step=max(steps) if steps else None,
        total=meta["plan"]["total"] if meta else None,
        lr=float(meta["cfg"]["train"]["lr"]) if meta else None,
        last_val=_finite(vals[-1]["val_loss"]) if vals else None,
        seconds=seconds + seg if recs else None,
        gpu=(meta or {}).get("gpu"), max_mem_gb=max(mems) if mems else None)


def _finite(x) -> float:
    x = float(x)
    return x if math.isfinite(x) else math.inf


@dataclass
class Decision:
    best: str | None               # kazanan LR etiketi (karar verilemediyse None)
    edge: str | None = None        # "alt" | "üst" | None
    suggestions: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()  # bitmemiş koşuların LR'leri


def decide(results: dict[str, RunStatus]) -> Decision:
    """Yalnız biten koşular; en düşük son val (eşitlikte küçük LR) kazanır; uçtaysa öneri."""
    labels = sorted(results, key=float)
    missing = tuple(lab for lab in labels if results[lab].state != "bitti")
    if missing or not labels:
        return Decision(best=None, missing=missing)
    best = min(labels, key=lambda lab: (results[lab].last_val, float(lab)))
    if len(labels) == 1:
        return Decision(best, "alt", (suggest_lr(best, "alt"), suggest_lr(best, "üst")))
    if best == labels[0]:
        return Decision(best, "alt", (suggest_lr(best, "alt"),))
    if best == labels[-1]:
        return Decision(best, "üst", (suggest_lr(best, "üst"),))
    return Decision(best)


def sweep_table(results: dict[str, RunStatus], dec: Decision | None = None) -> str:
    rows = [f"{'LR':<9} {'run_id':<22} {'durum':<30}"]
    for lab in sorted(results, key=float):
        st = results[lab]
        mark = "  <-- en iyi" if dec and dec.best == lab else ""
        rows.append(f"{lab:<9} {st.run_id:<22} {st.describe():<30}{mark}")
    return "\n".join(rows)


def find_full(root: Path, template: dict, lab: str, seed: int) -> tuple[str, RunStatus]:
    """(şablon, LR, tohum) için tam koşu. Yeni ad <şablon run_id>-lr<X>[-s<n>]; tohum 1'de
    şablonun eski adı (ör. iso-q8) da kabul edilir, ama yalnız bitmişse ve LR'si aynıysa."""
    base = template["run_id"]
    new = f"{base}-lr{lab}" + (f"-s{seed}" if int(seed) != 1 else "")
    st = run_status(root, new)
    if st.state != "yok":
        if st.lr is not None and not math.isclose(st.lr, float(lab), rel_tol=1e-9):
            raise PipelineError(f"{new} var ama LR'si {st.lr} (beklenen {lab})")
        return new, st
    if int(seed) == 1:
        old = run_status(root, base)
        if old.state == "bitti" and old.lr is not None and math.isclose(old.lr, float(lab), rel_tol=1e-9):
            return base, old
    return new, st


# ---------------------------------------------------------------- koşturma

def gpu_name(device: str | None = None) -> str | None:
    if device and not device.startswith("cuda"):
        return None
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        return None


def auto_micro_batch(arm: str, gpu: str | None) -> int | None:
    """GPU adına göre micro-batch; tabloda yoksa None (config'teki değer)."""
    for key, table in AUTO_MICRO_BATCH.items():
        if gpu and key in gpu and arm in table:
            return table[arm]
    return None


def _stream(cmd: list[str], echo) -> tuple[int, str]:
    env = {**os.environ, **QUIET_ENV}
    tail: deque[str] = deque(maxlen=60)
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        tail.append(line)
        echo(line.rstrip("\n"))
    return proc.wait(), "".join(tail)


def run_train(cfg_path: Path, cfg: dict, root: Path, micro_batch: int | None, *, require_gpu: str | None = None,
              device: str | None = None, min_micro_batch: int = 8, echo=print) -> int | None:
    """scripts/train.py'yi alt süreçte koşturur (bitmişse train.py zaten atlamaz: çağırmadan önce
    bakılır; yarımsa latest.pt'den sürer). Bellek yetmezse micro-batch yarıya iner ve devam edilir.
    Kullanılan micro-batch'i döndürür (sonraki koşular da onu kullanır)."""
    run_id = cfg["run_id"]
    mb = micro_batch
    while True:
        cmd = [sys.executable, "-u", str(ROOT / "scripts" / "train.py"), str(cfg_path),
               "--out-dir", str(root / "runs" / run_id), "--log", str(root / "logs" / f"{run_id}.jsonl")]
        if mb:
            cmd += ["--micro-batch", str(mb)]
        if require_gpu:
            cmd += ["--require-gpu", require_gpu]
        if device:
            cmd += ["--device", device]
        echo(f"$ {' '.join(cmd)}")
        rc, tail = _stream(cmd, echo)
        if rc == 0:
            st = run_status(root, run_id)
            if st.max_mem_gb is not None:
                echo(f"[bellek] {run_id}: tepe {st.max_mem_gb:.2f} GB (micro-batch {mb or 'config'})")
            return mb
        cur = mb or int(cfg["train"]["batch_size"])
        if any(p in tail for p in OOM_PATTERNS) and cur // 2 >= min_micro_batch:
            echo(f"[OOM] micro-batch {cur} sığmadı -> {cur // 2} ile kaldığı yerden sürüyor")
            mb = cur // 2
            continue
        raise PipelineError(f"{run_id}: train.py hata koduyla bitti ({rc}); son satırlar yukarıda")


def run_ppl(root: Path, run_id: str, *, chunks: int | None = None, batch: int = 32, device: str | None = None,
            echo=print) -> Path:
    """PyTorch test perplexity (scripts/eval_ppl.py; llama-perplexity ile aynı pencereleme)."""
    out = root / "ppl" / f"{run_id}_test_pt.json"
    cmd = [sys.executable, "-u", str(ROOT / "scripts" / "eval_ppl.py"), str(root / "runs" / run_id / "hf"),
           "--out", str(out), "--batch", str(batch)]
    if chunks:
        cmd += ["--chunks", str(chunks)]
    if device:
        cmd += ["--device", device]
    echo(f"$ {' '.join(cmd)}")
    rc, _ = _stream(cmd, echo)
    if rc != 0:
        raise PipelineError(f"{run_id}: eval_ppl.py hata koduyla bitti ({rc})")
    return out


def _arm(arm: Arm | str) -> Arm:
    if isinstance(arm, Arm):
        return arm
    if arm not in ARMS:
        raise ValueError(f"bilinmeyen kol {arm!r}; seçenekler: {', '.join(ARMS)}")
    return ARMS[arm]


def parse_queue(spec: str | None, fallback_arm: str, fallback_seed: int = 1) -> list[tuple[str, int]]:
    """'p65-f16:1, f16:2, q8:2' biçimindeki seri koşu listesini [(kol, tohum), ...] yapar.
    Boş bırakılırsa [(fallback_arm, int(fallback_seed))] döner."""
    if not spec or not spec.strip():
        _arm(fallback_arm)
        return [(fallback_arm, int(fallback_seed))]
    out: list[tuple[str, int]] = []
    for raw in re.split(r"[,;\s]+", spec.strip()):
        tok = raw.strip()
        if not tok:
            continue
        if ":" in tok:
            name, s_str = tok.split(":", 1)
            seed = int(s_str)
        else:
            name, seed = tok, int(fallback_seed)
        _arm(name)
        if seed < 1:
            raise ValueError(f"tohum >= 1 olmalı: {tok!r}")
        out.append((name, seed))
    return out


def _sweep_status(root: Path, run_id: str, fallback: Path | None) -> RunStatus:
    st = run_status(root, run_id)
    if st.state != "bitti" and fallback is not None:
        fb = run_status(fallback, run_id)
        if fb.state == "bitti":
            return fb
    return st


def run_arm(arm: Arm | str, root: str | Path, *, seed: int = 1, grid=None, extra=None, full: bool = True,
            qat: bool = True, micro_batch: int = 0, require_gpu: str | None = None, device: str | None = None,
            dry_run: bool = False, ppl: bool = True, ppl_chunks: int | None = None, ppl_batch: int = 32,
            sweep_fallback: str | Path | None = None, echo=print) -> dict:
    """Bir kolun bütün akışı. Her çağrı kaldığı yerden sürer: biten koşular atlanır, yarım
    kalanlar latest.pt'den devam eder. dry_run=True: hiçbir şey koşturmadan yapılacakları yazar.

    grid: boşsa kolun varsayılan ızgarası; extra: uç uyarısından sonra eklenen LR'ler.
    micro_batch: 0 -> GPU'ya göre otomatik (tabloda yoksa config'teki değer).
    sweep_fallback: Drive'da bulunmayan tarama logları için yedek dizin (ör. repo results/).
    """
    arm = _arm(arm)
    root = Path(root)
    fb_root = Path(sweep_fallback) if sweep_fallback else None
    if not dry_run:
        for sub in ("runs", "logs", "configs", "ppl"):
            (root / sub).mkdir(parents=True, exist_ok=True)
    labels = lr_list(grid or arm.grid, extra)
    template = load_yaml(resolve(arm.template))
    gpu = gpu_name(device)
    mb = int(micro_batch) or auto_micro_batch(arm.name, gpu)
    mb_src = "elle" if micro_batch else ("otomatik" if mb else "config")
    echo(f"== Kol {arm.name} | tohum {seed} | ızgara {', '.join(labels)} | GPU {gpu or 'yok'} | "
         f"micro-batch {mb or template['train']['batch_size']} ({mb_src})"
         + (" | KURU KOŞU" if dry_run else ""))
    res: dict = {"arm": arm.name, "seed": seed, "grid": labels}

    # 1) LR taraması (yalnız tohum 1)
    sweep = {lab: f"{arm.sweep_prefix}-lr{lab}" for lab in labels}
    echo(f"\n-- 1. LR taraması ({arm.sweep_prefix}, {len(labels)} koşu)")
    if int(seed) == 1:
        for lab, rid in sweep.items():
            st = _sweep_status(root, rid, fb_root)
            if st.state == "bitti":
                echo(f"[atlandı] {rid}: {st.describe()}")
                continue
            if dry_run:
                echo(f"[koşacak] {rid} ({'kaldığı yerden: ' + st.describe() if st.state == 'yarım' else 'yeni'})")
                continue
            echo(f"\n[başlıyor] {rid} (lr {lab})")
            cfg = sweep_cfg(template, lab, rid, warmup_steps=arm.sweep_warmup)
            mb = run_train(write_cfg(root, cfg, f"{arm.template} -> tarama, lr {lab}"), cfg, root, mb,
                           require_gpu=require_gpu, device=device, echo=echo)
    results = {lab: _sweep_status(root, rid, fb_root) for lab, rid in sweep.items()}
    dec = decide(results)
    echo(sweep_table(results, dec))
    res["sweep"] = {lab: st.last_val for lab, st in results.items()}
    if dec.best is None:
        msg = f"karar için bitmemiş tarama koşuları: {', '.join(dec.missing)}"
        if int(seed) != 1:
            msg += " (tohum 2+ taramayı koşmaz: önce SEED=1 ile çalıştır)"
        if dry_run:
            nxt = [f"tam eğitim {template['run_id']}-lr<kazanan>"]
            if qat:
                for qp in arm.qats():
                    nxt.append(f"QAT dalı {load_yaml(resolve(qp))['run_id']}-lr<kazanan>")
            echo(f"[karar yok] {msg}\n  tarama bitince (kazanan sarılıysa): {' -> '.join(nxt)} -> PPL")
            return res
        raise PipelineError(msg)
    if dec.edge:
        side = "ALT" if dec.edge == "alt" else "ÜST"
        msg = (f"En iyi LR {dec.best} ızgaranın {side} ucunda: tam eğitime geçilmedi.\n"
               f"Önerilen ek LR: {', '.join(dec.suggestions)} -> defterin 1. hücresinde EK_LR'ye ekle "
               f"ve hücreleri yeniden çalıştır (biten koşular atlanır).")
        res["edge"] = dec.edge
        if dry_run:
            echo(f"[uç] {msg}")
            return res
        raise LREdgeStop(msg)
    best = dec.best
    res["best_lr"] = best
    echo(f"Kazanan LR: {best} (iki yandan sarılı)")
    if not full:
        echo("TAM_EGITIM kapalı: burada duruluyor.")
        return res

    # 2) Tam eğitim
    full_id, st = find_full(root, template, best, seed)
    res["full"] = full_id
    echo(f"\n-- 2. Tam eğitim: {full_id} (lr {best}, tohum {seed})")
    if st.state == "bitti":
        echo(f"[atlandı] {full_id}: {st.describe()}")
    elif dry_run:
        echo(f"[koşacak] {full_id} ({'kaldığı yerden: ' + st.describe() if st.state == 'yarım' else 'yeni'})")
    else:
        cfg = full_cfg(template, best, full_id, seed)
        mb = run_train(write_cfg(root, cfg, f"{arm.template}, P-0x kazananı lr {best}"), cfg, root, mb,
                       require_gpu=require_gpu, device=device, echo=echo)
    done = [full_id] if run_status(root, full_id).state == "bitti" else []

    # 3) QAT dalları (q4: Q4_K; p65-f16: WSD devam + ParetoQ bağımsız ternary QAT)
    qpaths = arm.qats()
    if qpaths and qat:
        qat_ids: list[str] = []
        src = root / "runs" / full_id / f"ckpt_{QAT_FRAC:.2f}.pt"
        for idx, qp in enumerate(qpaths, 1):
            qtemplate = load_yaml(resolve(qp))
            qat_id = f"{qtemplate['run_id']}-lr{best}" + (f"-s{seed}" if int(seed) != 1 else "")
            qat_ids.append(qat_id)
            qst = run_status(root, qat_id)
            qlr = lr_label(qtemplate["train"]["lr"]) if qtemplate["train"].get("init_reset_opt") else best
            tag = f"3.{idx}" if len(qpaths) > 1 else "3"
            mode = ", ParetoQ reset" if qtemplate["train"].get("init_reset_opt") else ""
            echo(f"\n-- {tag}. QAT dalı: {qat_id} ({src.name} kaynağından, lr {qlr}{mode})")
            if qst.state == "bitti":
                echo(f"[atlandı] {qat_id}: {qst.describe()}")
            elif dry_run:
                echo(f"[koşacak] {qat_id} (tam eğitim bittikten sonra)")
            elif not done:
                raise PipelineError(f"{full_id} bitmeden QAT dalı başlamaz")
            elif not src.exists():
                raise PipelineError(f"QAT kaynağı yok: {src}")
            else:
                cfg = qat_cfg(qtemplate, best, qat_id, seed, src)
                mb = run_train(write_cfg(root, cfg, f"{qp}, kaynak {full_id}"), cfg, root, mb,
                               require_gpu=require_gpu, device=device, echo=echo)
            if run_status(root, qat_id).state == "bitti":
                done.append(qat_id)
        res["qat"] = qat_ids[0]
        res["qats"] = qat_ids

    # 4) PyTorch test perplexity
    if ppl:
        echo("\n-- 4. PyTorch test perplexity")
        for rid in done:
            out = root / "ppl" / f"{rid}_test_pt.json"
            if out.exists():
                echo(f"[atlandı] {out.name}: PPL {json.loads(out.read_text())['ppl']:.4f}")
            elif not (root / "runs" / rid / "hf" / "config.json").exists():
                echo(f"[uyarı] {rid}/hf yok: PPL ölçülemedi")
            elif dry_run:
                echo(f"[koşacak] {out.name}")
            else:
                run_ppl(root, rid, chunks=ppl_chunks, batch=ppl_batch, device=device, echo=echo)
                echo(f"PPL {rid}: {json.loads(out.read_text())['ppl']:.4f}")
        if not done:
            echo("(henüz bitmiş tam/QAT koşusu yok)")
    return res


# ---------------------------------------------------------------- özet ve paket

def _ppl(root: Path, run_id: str) -> float | None:
    p = root / "ppl" / f"{run_id}_test_pt.json"
    return json.loads(p.read_text())["ppl"] if p.exists() else None


def _fmt_time(s: float | None) -> str:
    if s is None:
        return "-"
    return f"{int(s // 3600)}:{int(s % 3600 // 60):02d} sa"


def summary(root: str | Path, arm: Arm | str | None = None, *, plot: bool = True, echo=print) -> dict:
    """Bütün kolların tarama ve tam koşu durumu (tablo) + grafikler (seçilen kolun taraması,
    tam koşuların val eğrileri, varsa Q4_0/Q4_K dalı yakın plan)."""
    root = Path(root)
    logs = sorted((root / "logs").glob("*.jsonl"))
    rows = {"tarama": {}, "tam": []}
    for a in ARMS.values():
        pre = f"{a.sweep_prefix}-lr"
        sw = {p.stem[len(pre):]: run_status(root, p.stem) for p in logs if p.stem.startswith(pre)}
        sw = {lab: st for lab, st in sw.items() if _is_lr(lab)}
        if sw:
            dec = decide(sw)
            rows["tarama"][a.name] = (sw, dec)
            echo(f"\n== Tarama {a.sweep_prefix}" + (f" | kazanan {dec.best}" + (f" (UÇ: {dec.edge})" if dec.edge else "")
                                                      if dec.best else " | karar yok"))
            echo(sweep_table(sw, dec))
    bases_set = {"iso-"}
    for a in ARMS.values():
        bases_set.add(load_yaml(resolve(a.template))["run_id"])
        for qp in a.qats():
            bases_set.add(load_yaml(resolve(qp))["run_id"])
    bases = tuple(bases_set)
    full = [p.stem for p in logs if p.stem.startswith(bases)]
    if full:
        echo(f"\n== Tam ve QAT koşuları\n{'run_id':<24} {'durum':<28} {'lr':>8} {'test PPL':>9} {'süre':>9}  gpu")
        for rid in full:
            st = run_status(root, rid)
            p = _ppl(root, rid)
            echo(f"{rid:<24} {st.describe():<28} {lr_label(st.lr) if st.lr else '-':>8} "
                 f"{f'{p:.3f}' if p else '-':>9} {_fmt_time(st.seconds):>9}  {st.gpu or '-'}")
            rows["tam"].append((rid, st, p))
    if plot:
        _plots(root, _arm(arm) if arm else None, rows, full)
    return rows


def _is_lr(s: str) -> bool:
    try:
        return float(s) > 0
    except ValueError:
        return False


def _vals(root: Path, run_id: str) -> list[tuple[int, float]]:
    return [(r["step"], r["val_loss"]) for r in read_log(root / "logs" / f"{run_id}.jsonl") if r.get("type") == "val"]


def _plots(root: Path, arm: Arm | None, rows: dict, full: list[str]) -> None:
    import matplotlib.pyplot as plt
    panels = []
    if arm and arm.name in rows["tarama"]:
        panels.append("tarama")
    if full:
        panels.append("tam")
    qat = [rid for rid in full if any(r.get("type") == "branch" for r in read_log(root / "logs" / f"{rid}.jsonl"))]
    if qat:
        panels.append("qat")
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 4.2), squeeze=False)
    for ax, kind in zip(axes[0], panels):
        if kind == "tarama":
            sw, dec = rows["tarama"][arm.name]
            for lab in sorted(sw, key=float):
                v = _vals(root, sw[lab].run_id)
                if v:
                    ax.plot(*zip(*v), "o-" if sw[lab].state == "bitti" else "x--", ms=3,
                            label=f"{lab}" + (" (en iyi)" if dec.best == lab else ""))
            ax.set_title(f"{arm.sweep_prefix} LR taraması")
            ax.set_ylim(top=min(ax.get_ylim()[1], 6.0))
        elif kind == "tam":
            for rid in full:
                v = [(s, x) for s, x in _vals(root, rid) if s >= 256]
                if v:
                    ax.plot(*zip(*v), "-", label=rid)
            ax.set_title("Tam koşular (val)")
        else:
            plotted_src: set[str] = set()
            for rid in qat:
                src = next(r for r in read_log(root / "logs" / f"{rid}.jsonl") if r.get("type") == "branch")
                src_id = src.get("src_run_id")
                if src_id and src_id not in plotted_src:
                    v = [(s, x) for s, x in _vals(root, src_id) if s >= 3430]
                    if v:
                        ax.plot(*zip(*v), "o-", ms=3, label=src_id)
                    plotted_src.add(src_id)
                offset = int(src.get("src_step", 0)) if src.get("reset_opt") else 0
                v = [(s + offset, x) for s, x in _vals(root, rid) if s + offset >= 3430]
                if v:
                    ax.plot(*zip(*v), "s--" if offset else "s-", ms=3, label=rid)
            ax.axvline(4608, color="gray", lw=0.8, ls=":")
            ax.set_title("QAT dalları (3430-5120)")
        ax.set_xlabel("adım")
        ax.set_ylabel("val loss")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    plt.show()


def package(root: str | Path, arm: Arm | str, *, include_hf: bool = False, echo=print) -> Path:
    """Kolun log, ppl ve config dosyalarını (isteğe bağlı hf/ klasörlerini) tek zip'e koyar:
    root/paket/<kol>-<zaman>.zip. Yerelde results/ ve configs/runs/ altına dağıtılır."""
    arm, root = _arm(arm), Path(root)
    bases = [arm.sweep_prefix + "-lr", load_yaml(resolve(arm.template))["run_id"]]
    for qp in arm.qats():
        bases.append(load_yaml(resolve(qp))["run_id"])
    ids = sorted({p.stem for p in (root / "logs").glob("*.jsonl") if p.stem.startswith(tuple(bases))})
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%MZ")
    out = root / "paket" / f"{arm.name}-{stamp}.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for rid in ids:
            files = [root / "logs" / f"{rid}.jsonl", root / "configs" / f"{rid}.yaml",
                     root / "ppl" / f"{rid}_test_pt.json"]
            if include_hf:
                files += sorted((root / "runs" / rid / "hf").glob("*"))
            for f in files:
                if f.is_file():
                    z.write(f, f.relative_to(root))
                    n += 1
    echo(f"{out} ({n} dosya, {out.stat().st_size / 2**20:.1f} MiB)")
    return out
