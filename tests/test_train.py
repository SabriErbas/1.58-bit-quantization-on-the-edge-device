"""Eğitim döngüsü testleri: devam ettirilen koşu kesintisiz koşuyla aynı mı (G-06 kabul ölçütü)."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bitirme.train import lr_at, plan_steps, train  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "tokenizer" / "tinystories_bpe4096.model"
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
