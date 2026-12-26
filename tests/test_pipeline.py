"""Eğitim akışı (src/bitirme/pipeline.py) testleri.

1) Türetilen tarama ayarı repodaki p01-*/p02-* dosyalarıyla birebir aynı (protokol bütün kollarda aynı).
2) LR yazımı, uç kararı ve önerilen LR.
3) Drive'daki mevcut koşuların tanınması (iso-q8 geriye uyumu, LR çatışması), ayar çatışması.
4) Uçtan uca küçük koşu (CPU): tarama -> uçta durma -> LR ekleyince devam -> tam -> Q4_K QAT -> PPL,
   ikinci çağrıda her şey atlanır.
"""

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bitirme import pipeline as pl  # noqa: E402
from bitirme.config import load_yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "tokenizer" / "fineweb_bpe4096.model"
TEST_BIN = ROOT / "data" / "fineweb" / "tokens" / "test.bin"


# ---------------------------------------------------------------- 1) protokol

SWEEP_FILES = sorted((ROOT / "configs" / "runs").glob("p0[12]-*-lr*.yaml"))


@pytest.mark.parametrize("path", SWEEP_FILES, ids=lambda p: p.stem)
def test_sweep_cfg_matches_repo_files(path):
    """Akışın ürettiği tarama ayarı, repodaki elle yazılmış tarama dosyasıyla aynı (micro-batch hariç)."""
    m = re.fullmatch(r"(p0[12]-[a-z0-9]+)-lr(.+)", path.stem)
    arm = next(a for a in pl.ARMS.values() if a.sweep_prefix == m.group(1))
    got = pl.sweep_cfg(load_yaml(ROOT / arm.template), m.group(2), path.stem)
    assert pl.program(got) == pl.program(load_yaml(path))


def test_sweep_cfg_numbers():
    c = pl.sweep_cfg(load_yaml(ROOT / "configs/runs/iso-q4.yaml"), "1.5e-3", "x")
    assert c["train"]["tokens"] == 134_217_728 and c["train"]["warmup_tokens"] == 6_815_744
    assert c["eval"]["every_tokens"] == 16_777_216 and c["checkpoint"] == {"every_tokens": 16_777_216, "at_fracs": []}
    assert c["train"]["lr"] == 1.5e-3 and "init_from" not in c["train"]


def test_sweep_cfg_f16_50m():
    """f16-50m: 4800 adımlık şablonun taraması 480 adım; varsayılan 24, kol ayarıyla sabit 128 adım ısınma."""
    from bitirme.train import plan_steps, wsd_decay_start
    arm = pl.ARMS["f16-50m"]
    t = load_yaml(ROOT / arm.template)
    full = plan_steps(t)
    assert full["total"] == 4800 and full["warmup"] == 240 and wsd_decay_start(full, t["train"]) == 3200
    assert sorted(full["frac_steps"]) == [1200, 2400, 3200, 3600, 4320]
    c_def = pl.sweep_cfg(t, "1e-3", "p04-f16-50m-lr1e-3")
    sw_def = plan_steps(c_def)
    assert sw_def["total"] == 480 and sw_def["warmup"] == 24 and sw_def["eval_every"] == 60
    c = pl.sweep_cfg(t, "1e-3", "p04-f16-50m-lr1e-3", warmup_steps=arm.sweep_warmup)
    sw = plan_steps(c)
    assert sw["total"] == 480 and sw["warmup"] == 128 and sw["eval_every"] == 60 and sw["ckpt_every"] == 60
    assert wsd_decay_start(sw, c["train"]) == 320


def test_p65_f16_plan_and_branches(tmp_path):
    """p65-f16 (64,5M iso-param + AS2): 128-adım tarama, 5120 adım BF16, 3 QAT dalı (WSD TQ2, ParetoQ TQ2, Q4_K)."""
    from bitirme.train import check_branch, plan_steps, wsd_decay_start
    arm = pl.ARMS["p65-f16"]
    assert arm.sweep_warmup == 128 and arm.grid == ("6e-4", "1e-3", "1.5e-3", "2e-3", "3e-3")
    assert len(arm.qats()) == 3
    t = load_yaml(ROOT / arm.template)
    full_plan = plan_steps(t)
    assert full_plan["total"] == 5120 and full_plan["warmup"] == 256 and 4608 in full_plan["frac_steps"]
    sw = plan_steps(pl.sweep_cfg(t, "1.5e-3", "p05-p65-f16-lr1.5e-3", warmup_steps=arm.sweep_warmup))
    assert sw["total"] == 512 and sw["warmup"] == 128 and sw["eval_every"] == 64
    assert wsd_decay_start(sw, t["train"]) == 343

    full = pl.full_cfg(t, "2e-3", "iso-p65-f16-lr2e-3", 1)
    # Dal A: standart WSD devam -> LR gövdeden alınır
    qa = pl.qat_cfg(load_yaml(ROOT / arm.qats()[0]), "2e-3", "a2-tq2-qat-lr2e-3", 1, tmp_path / "ckpt_0.90.pt")
    assert qa["train"]["lr"] == 2.0e-3 and not qa["train"].get("init_reset_opt")
    check_branch(full, qa)
    # Dal B: ParetoQ reset -> kendi ternary LR'sini (1e-3) ve 512 adımlık cosine programını korur
    qb = pl.qat_cfg(load_yaml(ROOT / arm.qats()[1]), "2e-3", "a2-tq2-paretoq-lr2e-3", 1, tmp_path / "ckpt_0.90.pt")
    assert qb["train"]["lr"] == 1.0e-3 and qb["train"]["init_reset_opt"] is True
    assert plan_steps(qb)["total"] == 512 and plan_steps(qb)["warmup"] == 50
    check_branch(full, qb)
    # Dal C: 64,5M Q4_K QAT -> standart WSD devam, iso-q4k ile birebir protokol
    qc = pl.qat_cfg(load_yaml(ROOT / arm.qats()[2]), "2e-3", "iso-p65-q4k-lr2e-3", 1, tmp_path / "ckpt_0.90.pt")
    assert qc["train"]["lr"] == 2.0e-3 and not qc["train"].get("init_reset_opt")
    check_branch(full, qc)


def test_parse_queue_and_repo_sweep_fallback(tmp_path):
    assert pl.parse_queue("", "q8", 2) == [("q8", 2)]
    assert pl.parse_queue("p65-f16:1, f16:2, tq2:2", "q8", 1) == [("p65-f16", 1), ("f16", 2), ("tq2", 2)]
    with pytest.raises(ValueError):
        pl.parse_queue("olmayan:1", "q8", 1)
    # Repo results/logs/ üzerinden tohum 2 kuru koşusu Drive boşken de kazanan LR'yi bulmalı
    if (ROOT / "results" / "logs" / "p01-tq2-lr1e-3.jsonl").exists():
        for arm_name, want_lr in (("f16", "3e-3"), ("q8", "1e-3"), ("tq2", "1e-3"), ("p65-f16", "2e-3")):
            out = []
            r = pl.run_arm(arm_name, tmp_path / f"d_{arm_name}", seed=2, dry_run=True,
                           sweep_fallback=ROOT / "results", echo=out.append)
            assert r["best_lr"] == want_lr


def test_full_and_qat_cfg_pass_check_branch(tmp_path):
    """Tam koşu ve QAT ayarı train.check_branch'ten geçer (LR, program, tohum, mimari aynı)."""
    from bitirme.train import check_branch
    full = pl.full_cfg(load_yaml(ROOT / "configs/runs/iso-q4.yaml"), "1.5e-3", "iso-q4-lr1.5e-3", 1)
    q = pl.qat_cfg(load_yaml(ROOT / "configs/runs/iso-q4k.yaml"), "1.5e-3", "iso-q4k-lr1.5e-3", 1,
                   tmp_path / "ckpt_0.90.pt")
    check_branch(full, q)
    assert q["train"]["init_from"] == str(tmp_path / "ckpt_0.90.pt")
    with pytest.raises(ValueError, match="train.lr"):
        check_branch(full, pl.qat_cfg(load_yaml(ROOT / "configs/runs/iso-q4k.yaml"), "1e-3", "y", 1, tmp_path))


# ---------------------------------------------------------------- 2) LR ve karar

def test_lr_label_and_list():
    assert pl.lr_label(0.00085) == "8.5e-4" and pl.lr_label("1e-3") == "1e-3" and pl.lr_label("1.50e-3") == "1.5e-3"
    assert pl.lr_list("2.5e-3, 5e-4;8.5e-4 1.5e-3", "3e-4") == ["3e-4", "5e-4", "8.5e-4", "1.5e-3", "2.5e-3"]
    assert pl.lr_list(("1e-3", "1e-3", "0.001")) == ["1e-3"]
    with pytest.raises(ValueError):
        pl.lr_label("-1")


@pytest.mark.parametrize("best,side,want", [("5e-4", "alt", "3e-4"), ("1e-3", "alt", "6e-4"), ("6e-4", "alt", "3e-4"),
                                            ("2.5e-3", "üst", "4e-3"), ("5e-3", "üst", "8e-3"),
                                            ("1.5e-3", "üst", "2.5e-3")])
def test_suggest_lr(best, side, want):
    assert pl.suggest_lr(best, side) == want


def st(lab, val, state="bitti"):
    return pl.RunStatus(run_id=f"p-lr{lab}", state=state, lr=float(lab), last_val=val)


def test_decide():
    bracketed = pl.decide({"5e-4": st("5e-4", 3.5), "1e-3": st("1e-3", 3.3), "2e-3": st("2e-3", 3.4)})
    assert bracketed.best == "1e-3" and bracketed.edge is None
    low = pl.decide({"5e-4": st("5e-4", 3.2), "1e-3": st("1e-3", 3.3), "2e-3": st("2e-3", 3.4)})
    assert low.best == "5e-4" and low.edge == "alt" and low.suggestions == ("3e-4",)
    high = pl.decide({"5e-4": st("5e-4", 3.5), "2.5e-3": st("2.5e-3", 3.1)})
    assert high.edge == "üst" and high.suggestions == ("4e-3",)
    nan = pl.decide({"1e-3": st("1e-3", 3.3), "2e-3": st("2e-3", math.inf), "5e-4": st("5e-4", 3.6)})
    assert nan.best == "1e-3" and nan.edge is None                   # ıraksayan koşu kaybeder
    half = pl.decide({"1e-3": st("1e-3", 3.3), "2e-3": st("2e-3", None, "yarım")})
    assert half.best is None and half.missing == ("2e-3",)


# ---------------------------------------------------------------- 3) mevcut koşular

def fake_run(root: Path, run_id: str, lr: float, ended: bool = True, val: float = 2.75):
    (root / "logs").mkdir(parents=True, exist_ok=True)
    (root / "runs" / run_id).mkdir(parents=True, exist_ok=True)
    recs = [{"type": "meta", "run_id": run_id, "plan": {"total": 5120}, "cfg": {"train": {"lr": lr}}, "gpu": "NVIDIA L4"},
            {"type": "train", "step": 10, "loss": 9.0, "elapsed_s": 60.0, "max_mem_gb": 7.9},
            {"type": "val", "step": 5120, "val_loss": val}]
    if ended:
        recs.append({"type": "end", "step": 5120, "elapsed_s": 7260.0})
        (root / "runs" / run_id / "final.pt").write_bytes(b"")
    (root / "logs" / f"{run_id}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))


def test_find_full_legacy_name_and_conflict(tmp_path):
    t = load_yaml(ROOT / "configs/runs/iso-q8.yaml")
    fake_run(tmp_path, "iso-q8", 1e-3)                         # Drive'daki eski ad, LR 1e-3, bitmiş
    assert pl.find_full(tmp_path, t, "1e-3", 1)[0] == "iso-q8"
    assert pl.find_full(tmp_path, t, "2e-3", 1)[0] == "iso-q8-lr2e-3"   # LR farklı: eski ad kullanılmaz
    assert pl.find_full(tmp_path, t, "1e-3", 2)[0] == "iso-q8-lr1e-3-s2"
    fake_run(tmp_path, "iso-q8-lr3e-3", 2e-3)                  # ad ile LR çatışıyor
    with pytest.raises(pl.PipelineError, match="LR"):
        pl.find_full(tmp_path, t, "3e-3", 1)
    s = pl.run_status(tmp_path, "iso-q8")
    assert s.state == "bitti" and s.seconds == 7260.0 and s.max_mem_gb == 7.9 and s.gpu == "NVIDIA L4"
    (tmp_path / "runs" / "iso-q8" / "final.pt").unlink()       # kontrol noktası silinse de bitmiş sayılır
    assert pl.run_status(tmp_path, "iso-q8").state == "bitti"
    fake_run(tmp_path, "iso-q4-lr1e-3", 1e-3, ended=False)
    assert pl.run_status(tmp_path, "iso-q4-lr1e-3").describe() == "yarım (adım 5120/5120)"


def test_write_cfg_refuses_changed_program(tmp_path):
    t = load_yaml(ROOT / "configs/runs/iso-q4.yaml")
    c = pl.full_cfg(t, "1.5e-3", "iso-q4-lr1.5e-3", 1)
    p = pl.write_cfg(tmp_path, c, "test")
    assert pl.program(load_yaml(p)) == pl.program(c)
    small = pl.full_cfg(t, "1.5e-3", "iso-q4-lr1.5e-3", 1)
    small["train"]["batch_size"], small["train"]["grad_accum"] = 128, 4    # micro-batch farkı sorun değil
    pl.write_cfg(tmp_path, small, "test")
    bad = pl.full_cfg(t, "1.5e-3", "iso-q4-lr1.5e-3", 1)
    bad["train"]["weight_decay"] = 0.0
    with pytest.raises(pl.PipelineError, match="weight_decay"):
        pl.write_cfg(tmp_path, bad, "test")


def test_auto_micro_batch():
    assert pl.auto_micro_batch("q4", "NVIDIA L4") == 128 and pl.auto_micro_batch("tq2", "NVIDIA L4") == 64
    assert pl.auto_micro_batch("q4", "NVIDIA A100-SXM4-40GB") == 256
    assert pl.auto_micro_batch("q4", "NVIDIA GeForce RTX 3050 Laptop GPU") is None
    assert pl.auto_micro_batch("q4", None) is None
    assert pl.auto_micro_batch("f16-50m", "NVIDIA A100-SXM4-40GB") == 128
    assert pl.auto_micro_batch("f16-50m", "NVIDIA A100-SXM4-80GB") == 256
    assert pl.auto_micro_batch("p65-f16", "NVIDIA L4") == 64
    assert pl.auto_micro_batch("p65-f16", "NVIDIA A100-SXM4-40GB") == 128
    assert pl.auto_micro_batch("p65-f16", "NVIDIA A100-SXM4-80GB") == 256
    assert pl.auto_micro_batch("p65-f16", "NVIDIA H100 80GB HBM3") == 256
    assert pl.auto_micro_batch("q4", "NVIDIA A100-SXM4-80GB") == 256     # 80GB satırı yalnız büyük modelleri değiştirir
    assert all(512 % v == 0 for t in pl.AUTO_MICRO_BATCH.values() for v in t.values())


# ---------------------------------------------------------------- 4) uçtan uca (CPU, küçük model)

def tiny_arm(tmp_path: Path) -> pl.Arm:
    """80 adımlık küçük "tam koşu" (tarama 8 adım, QAT dalı 72 -> 80) ve Q4_K şablonu."""
    np.tile(np.arange(64, dtype=np.uint16), 800).tofile(tmp_path / "train.bin")   # öğrenilebilir dizi
    np.random.default_rng(0).integers(0, 64, 5_000, dtype=np.uint16).tofile(tmp_path / "val.bin")
    model = "hidden_size: 256\nintermediate_size: 256\nnum_hidden_layers: 1\nnum_attention_heads: 4\n"
    (tmp_path / "m.yaml").write_text(model)
    (tmp_path / "mq.yaml").write_text(model + "quant: q4k\nquant_embedding: true\n")
    tps = 4 * 32
    base = {
        "run_id": "iso-tiny", "model": str(tmp_path / "m.yaml"), "seed": 1, "data_seed": 0,
        "data": {"train_bin": str(tmp_path / "train.bin"), "val_bin": str(tmp_path / "val.bin")},
        "train": {"tokens": 80 * tps, "batch_size": 4, "grad_accum": 1, "ctx": 32, "loader": "epoch",
                  "bos_first": True, "lr": 1e-3, "min_lr_ratio": 0.0, "warmup_tokens": 10 * tps, "schedule": "wsd",
                  "wsd_decay_frac": 0.25, "weight_decay": 0.1, "wd_embedding": False, "beta1": 0.9, "beta2": 0.95,
                  "grad_clip": 1.0, "dtype": "fp32", "compile": False},
        "eval": {"every_tokens": 16 * tps, "val_tokens": 8 * 32, "batch_size": 4},
        "checkpoint": {"every_tokens": 8 * tps, "at_fracs": [0.9]},
        "log": {"every_steps": 4},
    }
    q = json.loads(json.dumps(base))
    q["run_id"], q["model"] = "iso-tinyk", str(tmp_path / "mq.yaml")
    q["train"]["init_from"] = "doldurulacak"
    q["eval"]["every_tokens"] = 4 * tps
    (tmp_path / "full.yaml").write_text(yaml.safe_dump(base))
    (tmp_path / "qat.yaml").write_text(yaml.safe_dump(q))
    return pl.Arm("tiny", str(tmp_path / "full.yaml"), "p0x-tiny", ("1e-5", "3e-3"),
                  qat_template=str(tmp_path / "qat.yaml"))


@pytest.mark.skipif(not TOKENIZER.exists(), reason="tokenizer/ yok")
def test_end_to_end_tiny(tmp_path):
    arm = tiny_arm(tmp_path)
    root = tmp_path / "drive"
    out: list[str] = []
    kw = dict(device="cpu", ppl=TEST_BIN.exists(), ppl_chunks=2, ppl_batch=2, echo=out.append)

    # a) kuru koşu hiçbir şey yazmaz
    r = pl.run_arm(arm, root, dry_run=True, **kw)
    assert "best_lr" not in r and not root.exists()

    # b) 1e-5 / 3e-3: en iyi 3e-3 üst uçta -> durur, 5e-3 önerir
    with pytest.raises(pl.LREdgeStop, match="5e-3"):
        pl.run_arm(arm, root, **kw)
    assert pl.run_status(root, "p0x-tiny-lr3e-3").state == "bitti"
    assert not (root / "runs" / "iso-tiny-lr3e-3").exists()

    # c) çok büyük bir LR eklenince 3e-3 sarılır -> tam koşu, QAT dalı, PPL
    r = pl.run_arm(arm, root, extra="1", **kw)
    assert r["best_lr"] == "3e-3" and r["full"] == "iso-tiny-lr3e-3" and r["qat"] == "iso-tinyk-lr3e-3"
    full, qat = pl.run_status(root, r["full"]), pl.run_status(root, r["qat"])
    assert full.state == qat.state == "bitti" and full.lr == qat.lr == 3e-3
    recs = pl.read_log(root / "logs" / "iso-tinyk-lr3e-3.jsonl")
    assert recs[1]["type"] == "branch" and recs[1]["step"] == 72 and recs[1]["src_run_id"] == "iso-tiny-lr3e-3"
    assert recs[2]["type"] == "val" and recs[2]["branch_start"]
    assert [x["step"] for x in recs if x["type"] == "val"] == [72, 76, 80]
    cfgs = {p.stem for p in (root / "configs").glob("*.yaml")}
    assert cfgs == {"p0x-tiny-lr1e-5", "p0x-tiny-lr3e-3", "p0x-tiny-lr1e0", "iso-tiny-lr3e-3", "iso-tinyk-lr3e-3"}
    if TEST_BIN.exists():
        assert (root / "ppl" / "iso-tinyk-lr3e-3_test_pt.json").exists()

    # d) ikinci çağrı her şeyi atlar, hiçbir koşu yeniden başlamaz
    mtimes = {p: p.stat().st_mtime for p in (root / "logs").glob("*.jsonl")}
    out.clear()
    pl.run_arm(arm, root, extra="1", **kw)
    assert not any(line.startswith("$ ") for line in out)
    assert mtimes == {p: p.stat().st_mtime for p in (root / "logs").glob("*.jsonl")}

    # e) özet ve paket
    rows = pl.summary(root, plot=False, echo=out.append)
    assert [rid for rid, _, _ in rows["tam"]] == ["iso-tiny-lr3e-3", "iso-tinyk-lr3e-3"]
    z = pl.package(root, arm, echo=out.append)
    import zipfile
    names = zipfile.ZipFile(z).namelist()
    assert "logs/iso-tinyk-lr3e-3.jsonl" in names and "configs/p0x-tiny-lr1e0.yaml" in names


@pytest.mark.skipif(not TOKENIZER.exists(), reason="tokenizer/ yok")
def test_end_to_end_multi_qat_and_fixed_warmup(tmp_path):
    """Senaryo 3 uçtan uca: sabit warmup'lı tarama -> tam eğitim -> 2 QAT dalı (WSD + ParetoQ reset) -> özet/paket."""
    base_arm = tiny_arm(tmp_path)
    tps = 4 * 32
    # İkinci QAT dalı: ParetoQ reset, ternary, 8 adım (kalan %10 = 72..80)
    (tmp_path / "mtq.yaml").write_text(
        "hidden_size: 256\nintermediate_size: 256\nnum_hidden_layers: 1\nnum_attention_heads: 4\n"
        "quant: ternary\nquant_embedding: true\n")
    pq = load_yaml(Path(base_arm.qat_template))
    pq["run_id"], pq["model"] = "a2-tinypq", str(tmp_path / "mtq.yaml")
    pq["train"].update({"init_reset_opt": True, "tokens": 8 * tps, "lr": 1e-3,
                        "schedule": "cosine", "warmup_tokens": 2 * tps, "weight_decay": 0.0})
    pq["checkpoint"]["at_fracs"] = []
    (tmp_path / "pq.yaml").write_text(yaml.safe_dump(pq))
    arm = pl.Arm("tiny2", base_arm.template, "p0y-tiny2", ("1e-5", "3e-3", "1"),
                 qat_templates=(base_arm.qat_template, str(tmp_path / "pq.yaml")),
                 sweep_warmup=3)
    root = tmp_path / "drive2"
    out: list[str] = []
    r = pl.run_arm(arm, root, device="cpu", ppl=False, echo=out.append)
    assert r["best_lr"] == "3e-3"
    assert r["qats"] == ["iso-tinyk-lr3e-3", "a2-tinypq-lr3e-3"]
    # Tarama sabit warmup=3 adımı kullanmış olmalı
    sw_meta = pl.read_log(root / "logs" / "p0y-tiny2-lr3e-3.jsonl")[0]
    assert sw_meta["plan"]["warmup"] == 3
    # ParetoQ dalı kendi LR'sini (1e-3) koruyup step 0->8 koşmuş olmalı
    pq_recs = pl.read_log(root / "logs" / "a2-tinypq-lr3e-3.jsonl")
    assert pq_recs[0]["cfg"]["train"]["lr"] == 1e-3 and pq_recs[1]["reset_opt"] is True
    assert pq_recs[-1]["type"] == "end" and pq_recs[-1]["step"] == 8 and pq_recs[-1]["tokens"] == 80 * tps
    # Paket her iki QAT dalını da içerir
    import zipfile
    names = zipfile.ZipFile(pl.package(root, arm, echo=out.append)).namelist()
    assert "logs/iso-tinyk-lr3e-3.jsonl" in names and "logs/a2-tinypq-lr3e-3.jsonl" in names
