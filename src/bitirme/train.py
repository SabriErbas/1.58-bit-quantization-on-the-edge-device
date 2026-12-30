"""Eğitim döngüsü (G-06).

Bir koşu configs/runs/<run_id>.yaml ile tanımlanır. Bütün sayılar token
cinsinden yazılır ve burada adıma çevrilir; tam bölünmüyorsa hata verilir.
Böylece her koşulda T tam olarak tüketilir ve 0,9T kontrol noktası tam
0,9T'ye denk gelir.

Çıktılar (out_dir, varsayılan runs/<run_id>/):
  latest.pt          kesintiye karşı: model + optimizer + adım + veri yükleyici + RNG
  ckpt_0.90.pt       at_fracs'taki kalıcı kontrol noktaları (aynı içerik)
  final.pt           eğitim sonu (aynı içerik)
  hf/                son model, convert_hf_to_gguf.py'ye hazır
Log: results/logs/<run_id>.jsonl (her satır bir JSON kaydı; "type" alanı: meta/train/val/resume/end)

Devam: aynı komut tekrar çalıştırılınca latest.pt varsa oradan devam eder.

Dallanma (G-13 / AS2): train.init_from başka bir koşunun kontrol noktasını gösterirse
(ör. runs/iso-q4/ckpt_0.90.pt) ve bu koşunun latest.pt'si yoksa:
  - Varsayılan (init_reset_opt kapalı): model, optimizer, veri yükleyici, RNG ve adım oradan
    alınır; eğitim aynı LR programıyla o adımdan devam eder (mimari ve program aynı olmalı).
  - Bağımsız QAT fazı (init_reset_opt: true, ParetoQ 2025): yalnızca model ağırlıkları ve veri
    yükleyici konumu (pos) alınır — böylece dal tam olarak kalan görülmemiş token'ları görür —
    ama AdamW optimizer sıfırlanır ve dal kendi bağımsız LR çizelgesiyle adım 0'dan başlar.
  - Kısaltılmış koşu (init_shorten: true, E-A veri ölçeklemesi): varsayılan kip gibi her şey
    kaynaktan alınır, ama toplam token (tokens) ve WSD düşüşünün başladığı nokta
    (wsd_decay_start_tokens) farklı olabilir. Kaynak kayıt WSD'nin sabit evresinde olmalı ve
    yeni koşunun düşüşü tam o adımda başlamalı: böylece dal, aynı ısınma ve sabit evreyle daha
    az token'da biten bir koşunun birebir aynısıdır (ilk S adımı ortak, ardından kendi düşüşü).
Sonraki kesintilerde her iki kipte de normal devam (latest.pt) kullanılır.
Dallanmanın ilk başlatılışında, ilk adımdan önce bir val kaydı yazılır ("branch_start": true):
QAT dalında bu, eğitimsiz kuantize modelin kaybıdır (kaynağın aynı adımdaki val'iyle karşılaştırılır).
Devam ettirilen koşu kesintisiz koşuyla aynı batch'leri görür ve aynı eğriyi verir
(tests/test_train.py).

Micro-batch donanım ayarıdır (with_micro_batch, scripts/train.py --micro-batch): global
batch (batch_size x grad_accum) aynı kaldıkça loader: epoch ile her adım aynı pencereleri
görür ve kayıp aynıdır; fark yalnız float toplama sırasıdır. Bu yüzden devam ve dallanma
kontrolleri micro-batch'i değil global batch'i karşılaştırır: L4'te 128 x 4 ile başlayan
koşu RTX 3050'de 16 x 32 ile sürdürülebilir.
"""

from __future__ import annotations

import copy
import json
import math
import os
import platform
import subprocess
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .config import ROOT, data_paths, load_yaml, resolve
from .data import EpochWindowLoader, TokenWindowLoader
from .eval import fixed_val_windows, load_tokens, val_loss
from .model import build_config, build_model, count_params, describe, save_hf
from .quant import apply_quant


# ---------------------------------------------------------------- ayarlar

def plan_steps(cfg: dict) -> dict:
    """Token cinsinden ayarları adım sayısına çevirir."""
    tr = cfg["train"]
    tok_per_step = tr["batch_size"] * tr["ctx"] * tr["grad_accum"]

    def steps(tokens: int, what: str, exact: bool = True) -> int:
        if exact and tokens % tok_per_step:
            raise ValueError(f"{what}={tokens} adım başına token sayısının ({tok_per_step}) katı değil")
        return max(1, tokens // tok_per_step)

    total = steps(tr["tokens"], "train.tokens")
    fracs = {}
    for f in cfg.get("checkpoint", {}).get("at_fracs", []):
        s = total * f
        if abs(s - round(s)) > 1e-9:
            raise ValueError(f"{f}T tam bir adıma denk gelmiyor (toplam {total} adım)")
        fracs[int(round(s))] = f
    return {
        "tok_per_step": tok_per_step,
        "total": total,
        "warmup": steps(tr.get("warmup_tokens", 0), "warmup_tokens") if tr.get("warmup_tokens") else 0,
        "eval_every": steps(cfg["eval"]["every_tokens"], "eval.every_tokens", exact=False),
        "ckpt_every": steps(cfg["checkpoint"]["every_tokens"], "checkpoint.every_tokens", exact=False),
        "frac_steps": fracs,
        "log_every": cfg.get("log", {}).get("every_steps", 10),
    }


def global_batch(tr: dict) -> int:
    """Adım başına pencere sayısı (batch_size x grad_accum)."""
    return int(tr["batch_size"]) * int(tr["grad_accum"])


def with_micro_batch(cfg: dict, micro_batch: int | None) -> dict:
    """Micro-batch'i GPU belleğine göre değiştirir; global batch ve eğitim matematiği aynı kalır.

    grad_accum = global batch / micro_batch olur; eval.batch_size da micro_batch'e eşitlenir
    (val kaybı toplam / token sayısı, batch boyutundan bağımsız). Yalnız loader: epoch ile:
    o yükleyici sırayı pencere cinsinden tutar, her adım aynı pencereleri verir. Rastgele
    yükleyici (TokenWindowLoader) pencereleri micro-batch başına çeker; orada veri değişirdi.
    Kayıp micro-batch ortalaması / grad_accum = adımın bütün pencerelerinin ortalaması
    (pencereler eşit uzunlukta, dolgu yok). Değişen yalnız float toplama sırası.
    """
    if not micro_batch:
        return cfg
    tr = cfg["train"]
    if tr.get("loader", "random") != "epoch":
        raise ValueError("micro-batch yalnız loader: epoch ile değiştirilebilir (rastgele yükleyicide veri değişir)")
    gb = global_batch(tr)
    if micro_batch < 1 or gb % micro_batch:
        raise ValueError(f"micro-batch {micro_batch}, global batch {gb}'i tam bölmeli")
    cfg = copy.deepcopy(cfg)
    cfg["train"]["batch_size"], cfg["train"]["grad_accum"] = micro_batch, gb // micro_batch
    cfg["eval"]["batch_size"] = micro_batch
    return cfg


def lr_at(step: int, plan: dict, tr: dict) -> float:
    """Adım `step` için öğrenme oranı. Isınma doğrusal; sonra cosine ya da WSD.

    WSD (warmup-stable-decay): ısınmadan sonra sabit, son wsd_decay_frac
    kısmında doğrusal olarak min'e iner. QAT dalının 0,9T'den hangi LR ile
    başlayacağını bu seçim belirler (K-05).
    """
    peak, low = float(tr["lr"]), float(tr["lr"]) * float(tr.get("min_lr_ratio", 0.1))
    total, warm = plan["total"], plan["warmup"]
    if step < warm:
        return peak * (step + 1) / warm
    if tr.get("schedule", "cosine") == "cosine":
        p = (step - warm) / max(1, total - warm)
        return low + 0.5 * (peak - low) * (1 + math.cos(math.pi * p))
    if tr["schedule"] == "wsd":
        decay_start = wsd_decay_start(plan, tr)
        if step < decay_start:
            return peak
        p = (step - decay_start) / max(1, total - decay_start)
        return peak + (low - peak) * p
    raise ValueError(f"bilinmeyen schedule: {tr['schedule']}")


def wsd_decay_start(plan: dict, tr: dict) -> int:
    """WSD'de doğrusal düşüşün başladığı adım (iso-byte: 3430).

    wsd_decay_start_tokens verilirse düşüş o token sayısında başlar (kısaltılmış koşular, E-A);
    verilmezse son wsd_decay_frac kısmında."""
    if tr.get("wsd_decay_start_tokens") is not None:
        tok = int(tr["wsd_decay_start_tokens"])
        if tok % plan["tok_per_step"]:
            raise ValueError(f"wsd_decay_start_tokens={tok} adım başına token sayısının "
                             f"({plan['tok_per_step']}) katı değil")
        start = tok // plan["tok_per_step"]
        if not 0 < start < plan["total"]:
            raise ValueError(f"wsd_decay_start_tokens {start}. adıma denk geliyor; 1..{plan['total'] - 1} olmalı")
        return start
    return plan["total"] - int(plan["total"] * float(tr.get("wsd_decay_frac", 0.2)))


def wd_at(step: int, plan: dict, tr: dict) -> float:
    """Adım `step` için weight decay. wd_off_at_decay: true ise WSD düşüşü
    başlayınca 0 olur (TQ2_0 kolu, PLAN §2.1)."""
    if tr.get("wd_off_at_decay"):
        if tr.get("schedule", "cosine") != "wsd":
            raise ValueError("wd_off_at_decay yalnız schedule: wsd ile kullanılabilir")
        if step >= wsd_decay_start(plan, tr):
            return 0.0
    return float(tr["weight_decay"])


def make_optimizer(model: torch.nn.Module, tr: dict, device: str) -> torch.optim.AdamW:
    """2+ boyutlu ağırlıklara weight decay; norm ağırlıklarına yok (nanoGPT düzeni).

    wd_embedding: false ise embedding (ve bağlı değilse çıkış katmanı) da decay almaz;
    yalnız gövdenin 2B matrisleri alır. Varsayılan true (eski koşularla aynı).
    """
    skip = set()
    if not tr.get("wd_embedding", True):
        skip = {id(model.get_input_embeddings().weight), id(model.get_output_embeddings().weight)}
    params = list(model.parameters())  # bağlı ağırlık bir kez gelir
    decay = [p for p in params if p.dim() >= 2 and id(p) not in skip]
    no_decay = [p for p in params if p.dim() < 2 or id(p) in skip]
    groups = [{"params": decay, "weight_decay": float(tr["weight_decay"])},
              {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=float(tr["lr"]), betas=(float(tr["beta1"]), float(tr["beta2"])),
                             eps=1e-8, fused=device.startswith("cuda"))


# ---------------------------------------------------------------- yardımcılar

def git_info() -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        except OSError:
            return ""
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def device_info(device: str) -> dict:
    info = {"device": device, "torch": torch.__version__, "python": platform.python_version(),
            "host": platform.node()}
    if device.startswith("cuda"):
        info["gpu"] = torch.cuda.get_device_name(device)
    return info


def save_checkpoint(path: Path, model, opt, step: int, loader: TokenWindowLoader, cfg: dict) -> None:
    """Önce geçici dosyaya yazıp sonra yeniden adlandırır: kesinti yarım dosya bırakmaz."""
    state = {
        "model": model.state_dict(), "optimizer": opt.state_dict(), "step": step,
        "loader": loader.state_dict(), "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "run_cfg": cfg,
    }
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


# Dallanmada kaynak koşuyla aynı olması gereken eğitim ayarları (G-13). batch_size ve
# grad_accum tek tek değil, çarpımları (global batch) karşılaştırılır: micro-batch donanım ayarı.
BRANCH_DATA_KEYS = ("ctx", "loader", "bos_first")
BRANCH_KEYS = ("tokens", "ctx", "loader", "bos_first", "lr", "min_lr_ratio",
               "warmup_tokens", "schedule", "wsd_decay_frac", "wsd_decay_start_tokens", "weight_decay",
               "wd_off_at_decay", "wd_embedding", "beta1", "beta2", "grad_clip")
# init_shorten: true kipinde kaynaktan farklı olabilecekler (koşunun uzunluğu ve düşüşün yeri)
SHORTEN_FREE_KEYS = ("tokens", "wsd_decay_frac", "wsd_decay_start_tokens")
MODEL_QUANT_KEYS = ("quant", "act_bits", "quant_embedding")


def check_global_batch(src_tr: dict, tr: dict, what: str) -> None:
    """Kontrol noktasının global batch'i ve ctx'i şimdiki ayarla aynı mı; değilse hata.
    Micro-batch farklı olabilir (loader: epoch); rastgele yükleyici kendi batch_size'ını denetler."""
    if global_batch(src_tr) != global_batch(tr) or src_tr.get("ctx") != tr.get("ctx"):
        raise ValueError(f"{what}: global batch x ctx farklı: kontrol noktası {global_batch(src_tr)} x "
                         f"{src_tr.get('ctx')}, şimdiki {global_batch(tr)} x {tr.get('ctx')}")


def check_branch(src_cfg: dict, cfg: dict, src_step: int | None = None) -> None:
    """Dallanılan koşu ile yeni koşunun mimari ve (kipte göre) programı aynı mı; değilse hata.
    init_reset_opt: true ise bağımsız QAT fazıdır: mimari, veri/batch ve tohumlar aynı olmalı,
    ama LR / çizelge / adım sayısı / weight_decay bağımsız olabilir.
    init_shorten: true ise kısaltılmış koşudur: program aynı, yalnız SHORTEN_FREE_KEYS farklı
    olabilir; ayrıca src_step (kaynak kaydın adımı) WSD'nin sabit evresinde olmalı ve yeni
    koşunun düşüşü tam src_step'te başlamalı."""
    diffs = []
    a, b = src_cfg.get("train", {}), cfg["train"]
    if b.get("init_reset_opt") and b.get("init_shorten"):
        raise ValueError("init_reset_opt ve init_shorten birlikte kullanılamaz")
    if global_batch(a) != global_batch(b):
        diffs.append(f"global batch (batch_size x grad_accum): {global_batch(a)} != {global_batch(b)}")
    if b.get("init_reset_opt"):
        keys = BRANCH_DATA_KEYS
    elif b.get("init_shorten"):
        keys = tuple(k for k in BRANCH_KEYS if k not in SHORTEN_FREE_KEYS)
        diffs += _shorten_diffs(src_cfg, cfg, src_step)
    else:
        keys = BRANCH_KEYS
    for k in keys:
        if a.get(k) != b.get(k):
            diffs.append(f"train.{k}: {a.get(k)!r} != {b.get(k)!r}")
    for k in ("seed", "data_seed"):
        if src_cfg.get(k) != cfg.get(k):
            diffs.append(f"{k}: {src_cfg.get(k)!r} != {cfg.get(k)!r}")
    ma = {k: v for k, v in load_yaml(resolve(src_cfg["model"])).items() if k not in MODEL_QUANT_KEYS}
    mb = {k: v for k, v in load_yaml(resolve(cfg["model"])).items() if k not in MODEL_QUANT_KEYS}
    if ma != mb:
        diffs.append(f"model mimarisi farklı: {src_cfg['model']} / {cfg['model']}")
    if diffs:
        raise ValueError("init_from ile dallanma uyumsuz:\n  " + "\n  ".join(diffs))

def _shorten_diffs(src_cfg: dict, cfg: dict, src_step: int | None) -> list[str]:
    """init_shorten kipinin ek şartları (check_branch'ten çağrılır)."""
    a, b = src_cfg["train"], cfg["train"]
    if a.get("schedule") != "wsd" or b.get("schedule") != "wsd":
        return ["init_shorten yalnız schedule: wsd ile kullanılabilir"]
    if src_step is None:
        return ["init_shorten: kaynak kaydın adımı bilinmiyor"]
    src_plan, plan = plan_steps(src_cfg), plan_steps(cfg)
    diffs = []
    if src_plan["tok_per_step"] != plan["tok_per_step"]:
        return diffs  # global batch farkı zaten yazılıyor
    if not src_plan["warmup"] <= src_step < wsd_decay_start(src_plan, a):
        diffs.append(f"init_shorten: kaynak kayıt (adım {src_step}) WSD sabit evresinde değil "
                     f"(ısınma {src_plan['warmup']}, düşüş {wsd_decay_start(src_plan, a)})")
    if wsd_decay_start(plan, b) != src_step:
        diffs.append(f"init_shorten: yeni koşunun düşüşü {wsd_decay_start(plan, b)}. adımda; "
                     f"kaynak adımı ({src_step}) olmalı (wsd_decay_start_tokens)")
    if not src_step < plan["total"] <= src_plan["total"]:
        diffs.append(f"init_shorten: toplam {plan['total']} adım, {src_step}+1..{src_plan['total']} olmalı")
    return diffs


def truncate_log(log_path: Path, step: int) -> None:
    """Devam ederken, kaldığımız adımdan sonraki (artık geçersiz) log satırlarını sil."""
    if not log_path.exists():
        return
    keep = []
    for line in log_path.read_text().splitlines():
        rec = json.loads(line)
        if rec.get("step", -1) <= step or rec["type"] == "meta":
            keep.append(line)
    log_path.write_text("".join(k + "\n" for k in keep))


# ---------------------------------------------------------------- ana döngü

def train(cfg: dict, out_dir: Path, log_path: Path, device: str | None = None,
          stop_after_steps: int | None = None, require_gpu: str | None = None) -> Path:
    """Koşuyu başlatır ya da latest.pt'den devam ettirir. Bitince out_dir/hf yolunu döndürür.

    stop_after_steps: bu adımda kontrol noktası kaydedip dur (devam testleri için).
    require_gpu: GPU adı bu metni içermiyorsa dur (ör. "A100", PLAN D-06).
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if require_gpu and (not device.startswith("cuda") or require_gpu not in torch.cuda.get_device_name(device)):
        raise SystemExit(f"GPU '{require_gpu}' değil ({device_info(device).get('gpu', device)}); koşu başlatılmadı.")

    tr = cfg["train"]
    plan = plan_steps(cfg)
    paths = data_paths()
    data = {k: resolve(v) for k, v in (cfg.get("data") or {}).items()}
    train_bin = data.get("train_bin", paths["train_bin"])
    val_bin = data.get("val_bin", paths["val_bin"])
    tok_model = data.get("tokenizer_model", paths["tokenizer_model"])

    use_bf16 = tr.get("dtype", "bf16") == "bf16" and device.startswith("cuda")
    amp = torch.bfloat16 if use_bf16 else None
    if tr.get("tf32") and device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    model_cfg = load_yaml(resolve(cfg["model"]))
    config = build_config(model_cfg, tok_model, ctx=tr["ctx"])
    model = build_model(config, seed=cfg["seed"],
                        scaled_residual_init=bool(model_cfg.get("scaled_residual_init", False)))
    model = apply_quant(model, model_cfg).to(device)  # quant: ternary -> BitLinear (G-12)
    opt = make_optimizer(model, tr, device)
    data_seed = cfg.get("data_seed", cfg["seed"])  # veri sırası; init tohumundan ayrı tutulabilir
    bos_id = config.bos_token_id if tr.get("bos_first") else None
    if tr.get("loader", "random") == "epoch":
        loader = EpochWindowLoader(train_bin, tr["batch_size"], tr["ctx"], seed=data_seed, bos_id=bos_id)
        loader.ensure_capacity(tr["tokens"])
    else:
        if bos_id is not None:
            raise ValueError("bos_first yalnız loader: epoch ile destekleniyor")
        loader = TokenWindowLoader(train_bin, tr["batch_size"], tr["ctx"], seed=data_seed)
    val_windows = fixed_val_windows(load_tokens(val_bin), cfg["eval"]["val_tokens"], tr["ctx"])
    if bos_id is not None:
        val_windows[:, 0] = bos_id  # eğitimle aynı biçim: pencere BOS ile başlar
    dev_type = device.split(":")[0]

    def micro_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Bir micro-batch'in ortalama kaybı: BF16 autocast ileri geçiş, FP32 çapraz entropi.
        Model ve kayıp birlikte derlenir; logitlerin FP32 kopyası ayrı kernellerle belleğe
        yazılıp okunmaz. use_cache=False: eğitimde KV-cache gereksiz, logitler birebir aynı."""
        with torch.autocast(device_type=dev_type, dtype=amp, enabled=amp is not None):
            logits = model(input_ids=x, use_cache=False).logits
        return F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))

    step_loss = torch.compile(micro_loss) if tr.get("compile") else micro_loss
    fwd = torch.compile(model) if tr.get("compile") else model  # val kaybı için

    out_dir.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    latest = out_dir / "latest.pt"
    step = 0
    fresh = not latest.exists()            # bu koşunun ilk başlatılışı mı (meta kaydı yazılacak)
    branched = None                        # init_from ile dallanıldıysa kaynağın bilgisi
    ckpt = latest if latest.exists() else None
    if ckpt is None and tr.get("init_from"):
        ckpt = resolve(tr["init_from"])
        if not ckpt.exists():
            raise FileNotFoundError(f"init_from bulunamadı: {ckpt}")
    reset_opt = bool(tr.get("init_reset_opt", False))
    if ckpt is not None:
        st = torch.load(ckpt, map_location=device, weights_only=False)
        if fresh:                          # dallanma: kaynağın ayarlarıyla uyum kontrolü
            check_branch(st["run_cfg"], cfg, src_step=st["step"])
            branched = {"from": str(tr["init_from"]), "src_run_id": st["run_cfg"].get("run_id"),
                        "step": 0 if reset_opt else st["step"],
                        **({"src_step": st["step"], "reset_opt": True} if reset_opt else {})}
        else:                              # devam: micro-batch değişebilir, global batch değişemez
            check_global_batch(st["run_cfg"]["train"], tr, f"{ckpt} ile devam")
        model.load_state_dict(st["model"])
        if not (fresh and reset_opt):
            opt.load_state_dict(st["optimizer"])
        loader.load_state_dict(st["loader"])
        # map_location=device RNG durumlarını da GPU'ya taşır; set_rng_state CPU ByteTensor ister.
        torch.set_rng_state(st["torch_rng"].cpu())
        if st["cuda_rng"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in st["cuda_rng"]])
        step = 0 if (fresh and reset_opt) else st["step"]
        if fresh and reset_opt and isinstance(loader, EpochWindowLoader):
            need = -(-tr["tokens"] // tr["ctx"])
            if loader.pos + need > loader.n_windows:
                raise ValueError(f"{train_bin}: dallanma sonrası {loader.n_windows - loader.pos:,} pencere kaldı, "
                                 f"T={tr['tokens']:,} için {need:,} gerekiyor (tek epoch, tekrar yok)")
        if not fresh:
            truncate_log(log_path, step)

    def log(rec: dict) -> None:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if fresh:
        log_path.write_text("")
        log({"type": "meta", "run_id": cfg["run_id"], "params": count_params(model), "plan": plan,
             "git": git_info(), **device_info(device), "amp": "bf16" if amp else "fp32", "cfg": cfg,
             **({"init_from": branched} if branched else {})})
        if branched:
            log({"type": "branch", "step": step, "tokens": loader.tokens_seen, **branched})
    else:
        log({"type": "resume", "step": step, "tokens": loader.tokens_seen, **device_info(device),
             "batch_size": tr["batch_size"], "grad_accum": tr["grad_accum"],
             "eval_batch_size": cfg["eval"]["batch_size"]})
    print(describe(model))
    print(f"{plan['total']} adım x {plan['tok_per_step']} token; başlangıç adımı {step}"
          + (f" (dallanma: {branched['from']})" if branched else ""))

    if branched:
        # Dal başı val: ilk adımdan önce, kaynağın bu adımdaki val'iyle aynı pencerelerde.
        # QAT dalında bu, eğitimsiz kuantize (PTQ'ya denk) kayıptır. val_loss gradyansız ve RNG
        # tüketmez; eğitim değişmez. Yalnız dallanmanın ilk başlatılışında yazılır (devamda değil).
        vl = val_loss(fwd, val_windows, cfg["eval"]["batch_size"], device, amp)
        log({"type": "val", "step": step, "tokens": loader.tokens_seen, "val_loss": vl, "branch_start": True})
        print(f"dal başı (adım {step}, eğitimsiz): val {vl:.4f}", flush=True)

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    model.train()
    t0, tok0 = time.time(), loader.tokens_seen
    while step < plan["total"]:
        lr = lr_at(step, plan, tr)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.param_groups[0]["weight_decay"] = wd_at(step, plan, tr)  # grup 0 = decay alan matrisler

        # Kayıp GPU'da toplanır; .item() (CPU'nun GPU'yu beklemesi) yalnız log/eval adımlarında.
        # float64 toplam, eski Python float toplamıyla (loss.item() değerlerinin toplamı) aynı.
        loss_sum = torch.zeros((), dtype=torch.float64, device=device)
        for _ in range(tr["grad_accum"]):
            x, y = loader.next_batch()
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            loss = step_loss(x, y) / tr["grad_accum"]
            loss.backward()
            loss_sum += loss.detach()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(tr["grad_clip"]))
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1

        if step % plan["log_every"] == 0 or step == plan["total"]:
            loss_val, grad_norm_val = loss_sum.item(), grad_norm.item()  # önce eşitle, sonra süreyi ölç
            dt = time.time() - t0
            rec = {"type": "train", "step": step, "tokens": loader.tokens_seen, "loss": loss_val, "lr": lr,
                   "grad_norm": grad_norm_val, "elapsed_s": round(dt, 2),
                   "tok_per_s": round((loader.tokens_seen - tok0) / max(dt, 1e-9))}
            if device.startswith("cuda"):
                rec["max_mem_gb"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
            log(rec)
        if step % plan["eval_every"] == 0 or step == plan["total"]:
            vl = val_loss(fwd, val_windows, cfg["eval"]["batch_size"], device, amp)
            log({"type": "val", "step": step, "tokens": loader.tokens_seen, "val_loss": vl})
            print(f"adım {step}/{plan['total']}  token {loader.tokens_seen / 1e6:.1f}M  "
                  f"loss {loss_sum.item():.4f}  val {vl:.4f}  lr {lr:.2e}", flush=True)

        if step in plan["frac_steps"]:
            save_checkpoint(out_dir / f"ckpt_{plan['frac_steps'][step]:.2f}.pt", model, opt, step, loader, cfg)
        if step % plan["ckpt_every"] == 0 or step == plan["total"] or step == stop_after_steps:
            save_checkpoint(latest, model, opt, step, loader, cfg)
        if step == stop_after_steps:
            print(f"adım {step}'de durduruldu (devam için aynı komutu tekrar çalıştır)")
            return out_dir / "hf"

    save_checkpoint(out_dir / "final.pt", model, opt, step, loader, cfg)
    hf = save_hf(model, out_dir / "hf", tok_model)
    log({"type": "end", "step": step, "tokens": loader.tokens_seen, "elapsed_s": round(time.time() - t0, 2)})
    print(f"bitti: {hf}")
    return hf


def checkpoint_to_hf(ckpt: Path, out_dir: Path) -> Path:
    """Herhangi bir kontrol noktasını (ör. ckpt_0.90.pt) HF klasörüne çevirir."""
    st = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = st["run_cfg"]
    tok_model = resolve((cfg.get("data") or {}).get("tokenizer_model", data_paths()["tokenizer_model"]))
    model_cfg = load_yaml(resolve(cfg["model"]))
    config = build_config(model_cfg, tok_model, ctx=cfg["train"]["ctx"])
    model = apply_quant(build_model(config, seed=0), model_cfg)  # ağırlıklar hemen üzerine yazılıyor; init önemsiz
    model.load_state_dict(st["model"])
    return save_hf(model, out_dir, tok_model)
