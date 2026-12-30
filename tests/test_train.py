"""Eğitim döngüsü testleri: devam ettirilen koşu kesintisiz koşuyla aynı mı (G-06 kabul ölçütü)."""

import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bitirme.config import load_yaml  # noqa: E402
from bitirme.model import build_config, build_model, count_params  # noqa: E402
from bitirme.train import (check_branch, lr_at, make_optimizer, plan_steps, train, wd_at,  # noqa: E402
                           with_micro_batch, wsd_decay_start)

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "tokenizer" / "fineweb_bpe4096.model"
pytestmark = pytest.mark.skipif(not TOKENIZER.exists(), reason="tokenizer/ yok")


def make_cfg(tmp_path: Path, schedule: str = "cosine") -> dict:
    rng = np.random.default_rng(0)
    rng.integers(0, 4096, 50_000, dtype=np.uint16).tofile(tmp_path / "train.bin")
    rng.integers(0, 4096, 5_000, dtype=np.uint16).tofile(tmp_path / "val.bin")
    model = tmp_path / "model.yaml"
    model.write_text("hidden_size: 256\nintermediate_size: 256\nnum_hidden_layers: 1\nnum_attention_heads: 4\n")
    return {
        "run_id": "test", "model": str(model), "seed": 0,
        "data": {"train_bin": str(tmp_path / "train.bin"), "val_bin": str(tmp_path / "val.bin")},
        "train": {"tokens": 8 * 4 * 32, "batch_size": 4, "grad_accum": 1, "ctx": 32, "lr": 1e-3,
                  "min_lr_ratio": 0.1, "warmup_tokens": 2 * 4 * 32, "schedule": schedule, "wsd_decay_frac": 0.25,
                  "weight_decay": 0.1, "beta1": 0.9, "beta2": 0.95, "grad_clip": 1.0, "dtype": "fp32"},
        "eval": {"every_tokens": 4 * 4 * 32, "val_tokens": 4 * 32, "batch_size": 4},
        "checkpoint": {"every_tokens": 100 * 4 * 32, "at_fracs": [0.5]},
        "log": {"every_steps": 1},
    }


def losses(log: Path, kind: str, key: str) -> list:
    return [(r["step"], r[key]) for r in map(json.loads, log.read_text().splitlines()) if r["type"] == kind]


def test_resume_matches_uninterrupted(tmp_path):
    cfg = make_cfg(tmp_path)
    train(cfg, tmp_path / "a", tmp_path / "a.jsonl", device="cpu")

    train(cfg, tmp_path / "b", tmp_path / "b.jsonl", device="cpu", stop_after_steps=3)
    train(cfg, tmp_path / "b", tmp_path / "b.jsonl", device="cpu")

    for kind, key in (("train", "loss"), ("val", "val_loss")):
        a, b = losses(tmp_path / "a.jsonl", kind, key), losses(tmp_path / "b.jsonl", kind, key)
        assert [s for s, _ in a] == [s for s, _ in b]
        assert all(math.isclose(x, y, rel_tol=0, abs_tol=1e-6) for (_, x), (_, y) in zip(a, b)), (a, b)

    wa = torch.load(tmp_path / "a" / "final.pt", weights_only=False)["model"]
    wb = torch.load(tmp_path / "b" / "final.pt", weights_only=False)["model"]
    assert all(torch.allclose(wa[k], wb[k], atol=1e-6) for k in wa)
    assert (tmp_path / "a" / "ckpt_0.50.pt").exists()
    assert (tmp_path / "a" / "hf" / "tokenizer.model").exists()


def test_loss_decreases(tmp_path):
    cfg = make_cfg(tmp_path)
    # tekrar eden kısa bir dizi: model öğrenebilmeli
    np.tile(np.arange(64, dtype=np.uint16), 800).tofile(tmp_path / "train.bin")
    cfg["train"]["tokens"] = 40 * 4 * 32
    train(cfg, tmp_path / "c", tmp_path / "c.jsonl", device="cpu")
    tl = losses(tmp_path / "c.jsonl", "train", "loss")
    assert tl[-1][1] < tl[0][1] - 2.0


def test_schedule_and_plan():
    cfg = {"train": {"tokens": 1000 * 16, "batch_size": 1, "ctx": 16, "grad_accum": 1, "lr": 1.0,
                     "min_lr_ratio": 0.1, "warmup_tokens": 100 * 16, "schedule": "wsd", "wsd_decay_frac": 0.2},
           "eval": {"every_tokens": 16}, "checkpoint": {"every_tokens": 16, "at_fracs": [0.9]}}
    plan = plan_steps(cfg)
    assert plan["total"] == 1000 and plan["warmup"] == 100 and plan["frac_steps"] == {900: 0.9}
    tr = cfg["train"]
    assert lr_at(0, plan, tr) == pytest.approx(0.01)
    assert lr_at(500, plan, tr) == 1.0          # sabit bölge
    assert lr_at(900, plan, tr) == pytest.approx(0.55)  # azalmanın ortası
    tr["schedule"] = "cosine"
    assert lr_at(100, plan, tr) == pytest.approx(1.0)
    assert lr_at(999, plan, tr) == pytest.approx(0.1, abs=1e-4)
    cfg["train"]["tokens"] = 1000 * 16 + 1
    with pytest.raises(ValueError):
        plan_steps(cfg)


def test_resume_matches_uninterrupted_epoch_loader(tmp_path):
    """Tek epoch yükleyici + BOS + bağlı embedding + WSD(min 0) ile de devam = kesintisiz."""
    cfg = make_cfg(tmp_path, schedule="wsd")
    (tmp_path / "model.yaml").write_text(
        "hidden_size: 64\nintermediate_size: 96\nnum_hidden_layers: 2\nnum_attention_heads: 2\n"
        "tie_word_embeddings: true\ndim_multiple: 32\nscaled_residual_init: true\n")
    cfg["data_seed"] = 7
    cfg["train"].update({"loader": "epoch", "bos_first": True, "min_lr_ratio": 0.0, "wd_embedding": False,
                         "grad_accum": 2, "tokens": 8 * 4 * 32 * 2, "warmup_tokens": 2 * 4 * 32 * 2})
    train(cfg, tmp_path / "a", tmp_path / "a.jsonl", device="cpu")
    train(cfg, tmp_path / "b", tmp_path / "b.jsonl", device="cpu", stop_after_steps=3)
    train(cfg, tmp_path / "b", tmp_path / "b.jsonl", device="cpu")
    a, b = losses(tmp_path / "a.jsonl", "train", "loss"), losses(tmp_path / "b.jsonl", "train", "loss")
    assert [s for s, _ in a] == [s for s, _ in b]
    assert all(math.isclose(x, y, rel_tol=0, abs_tol=1e-6) for (_, x), (_, y) in zip(a, b)), (a, b)
    cfg["train"]["tokens"] = 10**9  # train.bin bu kadar pencere içermiyor
    with pytest.raises(ValueError):
        train(cfg, tmp_path / "c", tmp_path / "c.jsonl", device="cpu")


def test_wd_off_at_decay():
    tr = {"weight_decay": 0.1, "schedule": "wsd", "wsd_decay_frac": 0.330078125, "wd_off_at_decay": True}
    plan = {"total": 5120}
    assert wsd_decay_start(plan, tr) == 3430
    assert wd_at(3429, plan, tr) == 0.1 and wd_at(3430, plan, tr) == 0.0
    assert wd_at(5000, plan, {**tr, "wd_off_at_decay": False}) == 0.1
    with pytest.raises(ValueError):
        wd_at(0, plan, {**tr, "schedule": "cosine"})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA yok")
@pytest.mark.parametrize("loader", ["random", "epoch"])
def test_resume_on_cuda(tmp_path, loader):
    """GPU'da devam: kontrol noktası map_location=cuda ile yüklenince RNG durumları da
    GPU'ya geliyor; set_rng_state CPU ister (9 Ara'da iso-f16 devamında yakalandı)."""
    cfg = make_cfg(tmp_path)
    if loader == "epoch":
        cfg["train"].update({"loader": "epoch", "bos_first": True})
    train(cfg, tmp_path / "a", tmp_path / "a.jsonl", device="cuda")
    train(cfg, tmp_path / "b", tmp_path / "b.jsonl", device="cuda", stop_after_steps=3)
    train(cfg, tmp_path / "b", tmp_path / "b.jsonl", device="cuda")
    a, b = losses(tmp_path / "a.jsonl", "train", "loss"), losses(tmp_path / "b.jsonl", "train", "loss")
    assert [s for s, _ in a] == [s for s, _ in b]
    assert all(math.isclose(x, y, rel_tol=0, abs_tol=1e-5) for (_, x), (_, y) in zip(a, b)), (a, b)


def test_iso_f16_plan_and_model():
    cfg = load_yaml(ROOT / "configs" / "runs" / "iso-f16.yaml")
    plan = plan_steps(cfg)
    assert plan["tok_per_step"] == 262_144 and plan["total"] == 5120 and plan["warmup"] == 256
    assert plan["eval_every"] == 256 and plan["ckpt_every"] == 128
    assert sorted(plan["frac_steps"]) == [1280, 2560, 3430, 3840, 4608]
    tr = cfg["train"]
    assert lr_at(255, plan, tr) == pytest.approx(1e-3)
    assert lr_at(3429, plan, tr) == 1e-3 and lr_at(3430, plan, tr) == 1e-3
    assert lr_at(3431, plan, tr) < 1e-3
    assert lr_at(5119, plan, tr) == pytest.approx(1e-3 / 1690)

    mcfg = load_yaml(ROOT / cfg["model"])
    model = build_model(build_config(mcfg, TOKENIZER, ctx=512), seed=1,
                        scaled_residual_init=mcfg["scaled_residual_init"])
    p = count_params(model)
    assert p["total"] - p["other"] == 8_273_920 and p["output"] == 0  # bağlı embedding
    assert model.lm_head.weight is model.model.embed_tokens.weight
    std = model.model.layers[0].mlp.down_proj.weight.std().item()
    assert std == pytest.approx(0.02 / 10 ** 0.5, rel=0.05)
    assert model.model.layers[0].mlp.up_proj.weight.std().item() == pytest.approx(0.02, rel=0.05)
    groups = make_optimizer(model, tr, "cpu").param_groups
    assert sum(p.numel() for p in groups[0]["params"]) == 6_963_200  # yalnız gövde matrisleri
    assert len(groups[0]["params"]) == 35


def test_branch_from_checkpoint(tmp_path):
    """G-13 dallanması: init_from ile başka koşunun kontrol noktasından devam."""
    cfg = make_cfg(tmp_path)  # 8 adım; ckpt_0.50.pt = 4. adım
    train(cfg, tmp_path / "a", tmp_path / "a.jsonl", device="cpu")

    # 1) Aynı model ayarıyla dallanan koşu, kaynağın 5-8. adımlarını birebir tekrar etmeli
    br = copy.deepcopy(cfg)
    br["run_id"] = "br"
    br["train"]["init_from"] = str(tmp_path / "a" / "ckpt_0.50.pt")
    train(br, tmp_path / "b", tmp_path / "b.jsonl", device="cpu")
    a = [x for x in losses(tmp_path / "a.jsonl", "train", "loss") if x[0] > 4]
    b = losses(tmp_path / "b.jsonl", "train", "loss")
    assert [s for s, _ in b] == [5, 6, 7, 8]
    assert all(math.isclose(x, y, rel_tol=0, abs_tol=1e-6) for (_, x), (_, y) in zip(a, b)), (a, b)
    recs = [json.loads(line) for line in (tmp_path / "b.jsonl").read_text().splitlines()]
    assert recs[0]["type"] == "meta" and recs[0]["init_from"]["step"] == 4
    assert recs[1]["type"] == "branch" and recs[1]["src_run_id"] == "test"
    # dal başı val: ilk adımdan önce; aynı model ayarında kaynağın 4. adımdaki val'ine eşit
    assert recs[2]["type"] == "val" and recs[2]["step"] == 4 and recs[2]["branch_start"]
    src_val4 = dict(losses(tmp_path / "a.jsonl", "val", "val_loss"))[4]
    assert math.isclose(recs[2]["val_loss"], src_val4, rel_tol=0, abs_tol=1e-6)
    assert [r for r in recs if r["type"] == "val"][1]["step"] == 8  # sonra normal val'ler

    # 2) Q4_K QAT ile dallanma çalışıyor (model ayarı yalnız quant alanında farklı)
    q = tmp_path / "model_q4k.yaml"
    q.write_text(Path(cfg["model"]).read_text() + "quant: q4k\n")
    br2 = copy.deepcopy(br)
    br2["run_id"], br2["model"] = "br2", str(q)
    hf = train(br2, tmp_path / "c", tmp_path / "c.jsonl", device="cpu")
    c = losses(tmp_path / "c.jsonl", "train", "loss")
    assert [s for s, _ in c] == [5, 6, 7, 8] and all(math.isfinite(x) for _, x in c)
    assert (hf / "model.safetensors").exists()

    # 3) Program farklıysa (ör. LR) dallanma reddedilir
    bad = copy.deepcopy(br)
    bad["run_id"], bad["train"]["lr"] = "bad", 2e-3
    with pytest.raises(ValueError, match="train.lr"):
        train(bad, tmp_path / "d", tmp_path / "d.jsonl", device="cpu")


def epoch_cfg(tmp_path: Path) -> dict:
    """make_cfg + tek epoch yükleyici, 4 x 2 = 8 pencere/adım, 8 adım."""
    cfg = make_cfg(tmp_path, schedule="wsd")
    cfg["train"].update({"loader": "epoch", "bos_first": True, "grad_accum": 2,
                         "tokens": 8 * 4 * 32 * 2, "warmup_tokens": 2 * 4 * 32 * 2})
    return cfg


def test_micro_batch_is_hardware_setting(tmp_path):
    """--micro-batch: global batch aynı kaldıkça eğri aynı; koşu ortasında da değişebilir
    (L4'te 128 x 4 ile başlayan koşu 3050'de 16 x 32 ile sürer)."""
    cfg = epoch_cfg(tmp_path)
    train(cfg, tmp_path / "a", tmp_path / "a.jsonl", device="cpu")                        # 4 x 2
    train(with_micro_batch(cfg, 8), tmp_path / "b", tmp_path / "b.jsonl", device="cpu")   # 8 x 1
    train(with_micro_batch(cfg, 2), tmp_path / "c", tmp_path / "c.jsonl", device="cpu",   # 2 x 4 ...
          stop_after_steps=3)
    train(with_micro_batch(cfg, 8), tmp_path / "c", tmp_path / "c.jsonl", device="cpu")   # ... devam 8 x 1
    for kind, key in (("train", "loss"), ("val", "val_loss")):
        a = losses(tmp_path / "a.jsonl", kind, key)
        for run in ("b", "c"):
            o = losses(tmp_path / f"{run}.jsonl", kind, key)
            assert [s for s, _ in a] == [s for s, _ in o]
            assert all(math.isclose(x, y, rel_tol=0, abs_tol=1e-5) for (_, x), (_, y) in zip(a, o)), (run, a, o)
    recs = [json.loads(line) for line in (tmp_path / "c.jsonl").read_text().splitlines()]
    assert recs[0]["cfg"]["train"]["batch_size"] == 2 and recs[0]["cfg"]["eval"]["batch_size"] == 2
    resume = [r for r in recs if r["type"] == "resume"]
    assert len(resume) == 1 and (resume[0]["batch_size"], resume[0]["grad_accum"]) == (8, 1)

    # global batch değişirse devam reddedilir
    train(cfg, tmp_path / "d", tmp_path / "d.jsonl", device="cpu", stop_after_steps=3)
    bad = copy.deepcopy(cfg)
    bad["train"]["grad_accum"] = 1
    with pytest.raises(ValueError, match="global batch"):
        train(bad, tmp_path / "d", tmp_path / "d.jsonl", device="cpu")

    with pytest.raises(ValueError, match="tam bölmeli"):
        with_micro_batch(cfg, 3)
    with pytest.raises(ValueError, match="loader: epoch"):
        with_micro_batch(make_cfg(tmp_path), 2)   # rastgele yükleyicide veri değişirdi
    assert with_micro_batch(cfg, None) is cfg


def test_branch_compares_global_batch(tmp_path):
    """Dallanma micro-batch'e değil global batch'e bakar (iso-q4 L4'te, iso-q4k 3050'de olabilir)."""
    cfg = epoch_cfg(tmp_path)
    check_branch(cfg, with_micro_batch(cfg, 8))
    other = copy.deepcopy(cfg)
    other["train"]["grad_accum"] = 1
    with pytest.raises(ValueError, match="global batch"):
        check_branch(cfg, other)


def test_branch_reset_opt_paretoq(tmp_path):
    """ParetoQ bağımsız QAT dalı (init_reset_opt: true): ağırlık ve veri konumu kaynaktan,
    optimizer sıfır, adım 0'dan kendi çizelgesiyle koşar ve kesintiden birebir devam eder."""
    cfg = epoch_cfg(tmp_path)  # 8 adım, ckpt_0.50.pt = 4. adım (tokens_seen = 4 * tps)
    tps = 4 * 2 * 32
    train(cfg, tmp_path / "base", tmp_path / "base.jsonl", device="cpu")

    tq_model = tmp_path / "model_tq.yaml"
    tq_model.write_text(Path(cfg["model"]).read_text() + "quant: ternary\nquant_embedding: true\n")
    pq = copy.deepcopy(cfg)
    pq["run_id"], pq["model"] = "pq", str(tq_model)
    pq["train"].update({
        "init_from": str(tmp_path / "base" / "ckpt_0.50.pt"),
        "init_reset_opt": True,
        "tokens": 4 * tps,          # kalan 4 adım
        "lr": 2.0e-3,               # kaynaktan farklı LR ve çizelge serbest
        "schedule": "cosine",
        "min_lr_ratio": 0.0,
        "warmup_tokens": 1 * tps,
        "weight_decay": 0.0,
    })
    pq["checkpoint"]["at_fracs"] = []
    pq["eval"]["every_tokens"] = 2 * tps

    # Kesintisiz vs kesintili devam birebir aynı olmalı
    hf = train(pq, tmp_path / "pq_a", tmp_path / "pq_a.jsonl", device="cpu")
    assert (hf / "model.safetensors").exists()
    train(pq, tmp_path / "pq_b", tmp_path / "pq_b.jsonl", device="cpu", stop_after_steps=2)
    train(pq, tmp_path / "pq_b", tmp_path / "pq_b.jsonl", device="cpu")

    for kind, key in (("train", "loss"), ("val", "val_loss")):
        a, b = losses(tmp_path / "pq_a.jsonl", kind, key), losses(tmp_path / "pq_b.jsonl", kind, key)
        assert [s for s, _ in a] == [s for s, _ in b]
        assert all(math.isclose(x, y, rel_tol=0, abs_tol=1e-6) for (_, x), (_, y) in zip(a, b)), (a, b)

    recs = [json.loads(line) for line in (tmp_path / "pq_a.jsonl").read_text().splitlines()]
    assert recs[0]["init_from"]["src_step"] == 4 and recs[0]["init_from"]["reset_opt"] is True
    assert recs[1]["type"] == "branch" and recs[1]["step"] == 0 and recs[1]["src_step"] == 4
    assert recs[1]["tokens"] == 4 * tps                    # kaynağın kaldığı görülmemiş token'dan başlar
    assert recs[2]["type"] == "val" and recs[2]["step"] == 0 and recs[2]["branch_start"]
    assert recs[-1]["type"] == "end" and recs[-1]["step"] == 4 and recs[-1]["tokens"] == 8 * tps

    # Veri tohumu veya global batch uyuşmazsa yine reddedilir
    bad = copy.deepcopy(pq)
    bad["data_seed"] = 99
    with pytest.raises(ValueError, match="data_seed"):
        check_branch(cfg, bad)


def test_wsd_decay_start_tokens():
    """E-A: düşüşün başladığı nokta token cinsinden açıkça verilebilir."""
    plan = {"tok_per_step": 262_144, "total": 1910}
    tr = {"schedule": "wsd", "wsd_decay_frac": 0.330078125, "wsd_decay_start_tokens": 1280 * 262_144}
    assert wsd_decay_start(plan, tr) == 1280
    assert lr_at(1279, {**plan, "warmup": 256}, {**tr, "lr": 1e-3, "min_lr_ratio": 0.0}) == 1e-3
    with pytest.raises(ValueError, match="katı değil"):
        wsd_decay_start(plan, {**tr, "wsd_decay_start_tokens": 1280 * 262_144 + 1})
    with pytest.raises(ValueError, match="denk geliyor"):
        wsd_decay_start(plan, {**tr, "wsd_decay_start_tokens": 1910 * 262_144})


def test_branch_shorten_matches_short_run(tmp_path):
    """E-A kısaltılmış koşu (init_shorten: true): uzun koşunun sabit evredeki kaydından açılan dal,
    aynı ısınma ve sabit evreyle baştan koşulmuş kısa koşunun birebir aynısı olmalı."""
    tps = 4 * 32
    long = make_cfg(tmp_path, schedule="wsd")
    long["run_id"] = "long"
    long["train"].update({"tokens": 16 * tps})          # 16 adım; düşüş 12. adımda (son %25)
    long["checkpoint"]["at_fracs"] = [0.25, 0.875]      # 4. adım (sabit evre), 14. adım (düşüş)
    train(long, tmp_path / "long", tmp_path / "long.jsonl", device="cpu")

    short = copy.deepcopy(long)
    short["run_id"] = "short"
    short["train"].update({"tokens": 8 * tps, "wsd_decay_start_tokens": 4 * tps})
    short["checkpoint"]["at_fracs"] = []
    train(short, tmp_path / "short", tmp_path / "short.jsonl", device="cpu")   # baştan, dallanmasız

    br = copy.deepcopy(short)
    br["run_id"] = "br"
    br["train"].update({"init_from": str(tmp_path / "long" / "ckpt_0.25.pt"), "init_shorten": True})
    train(br, tmp_path / "br", tmp_path / "br.jsonl", device="cpu")

    ref = [x for x in losses(tmp_path / "short.jsonl", "train", "loss") if x[0] > 4]
    got = losses(tmp_path / "br.jsonl", "train", "loss")
    assert [s for s, _ in got] == [5, 6, 7, 8]
    assert all(math.isclose(x, y, rel_tol=0, abs_tol=1e-6) for (_, x), (_, y) in zip(ref, got)), (ref, got)
    lr_ref = [x for x in losses(tmp_path / "short.jsonl", "train", "lr") if x[0] > 4]
    assert lr_ref == losses(tmp_path / "br.jsonl", "train", "lr")
    wa = torch.load(tmp_path / "short" / "final.pt", weights_only=False)["model"]
    wb = torch.load(tmp_path / "br" / "final.pt", weights_only=False)["model"]
    assert all(torch.allclose(wa[k], wb[k], atol=1e-6) for k in wa)

    # Şartlar: düşüş kaynak adımında başlamalı, kaynak sabit evrede olmalı, toplam kaynağı aşmamalı
    src = torch.load(tmp_path / "long" / "ckpt_0.25.pt", weights_only=False)
    wrong = copy.deepcopy(br)
    wrong["train"]["wsd_decay_start_tokens"] = 5 * tps
    with pytest.raises(ValueError, match="düşüşü"):
        check_branch(src["run_cfg"], wrong, src_step=src["step"])
    with pytest.raises(ValueError, match="sabit evresinde değil"):
        check_branch(long, br, src_step=14)
    too_long = copy.deepcopy(br)
    too_long["train"]["tokens"] = 32 * tps
    with pytest.raises(ValueError, match="toplam"):
        check_branch(long, too_long, src_step=4)
    other_lr = copy.deepcopy(br)
    other_lr["train"]["lr"] = 2e-3
    with pytest.raises(ValueError, match="train.lr"):
        check_branch(long, other_lr, src_step=4)
    with pytest.raises(ValueError, match="birlikte"):
        check_branch(long, {**br, "train": {**br["train"], "init_reset_opt": True}}, src_step=4)
    # init_shorten olmadan uzunluk farkı (eskisi gibi) reddedilir
    plain = copy.deepcopy(br)
    plain["train"].pop("init_shorten")
    with pytest.raises(ValueError, match="train.tokens"):
        check_branch(long, plain, src_step=4)
