"""E-A veri ölçeklemesi: üretilen kısa koşu ayarları dallanma kontrollerinden geçiyor mu."""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bitirme.train import check_branch, plan_steps, wsd_decay_start  # noqa: E402

spec = importlib.util.spec_from_file_location("ea", ROOT / "scripts" / "ea_data_scaling.py")
ea = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ea)


@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("point", ["0.50b", "1.00b"])
def test_ea_cfgs_pass_branch_checks(tmp_path, seed, point):
    start, total = ea.POINTS[point]
    for kind in ("q4", "tq2"):
        src = ea.source_cfg(ea.SOURCES[(kind, seed)])
        c = ea.short_cfg(kind, point, seed, tmp_path)
        pl = plan_steps(c)
        assert pl["total"] == total and wsd_decay_start(pl, c["train"]) == start
        assert list(pl["frac_steps"]) == ([int(round(total * 0.9))] if kind == "q4" else [])
        assert abs((total - start) / total - 0.330078125) < 1e-3   # ana koşularla aynı düşüş payı
        check_branch(src, c, src_step=start)                       # kaynağın sabit evre kaydından
        assert c["train"]["init_from"].endswith(ea.CKPT_NAME[start])
    q4, q4k = ea.short_cfg("q4", point, seed, tmp_path), ea.q4k_cfg(point, seed, tmp_path)
    check_branch(q4, q4k)                                          # standart WSD devamı (iso-q4k gibi)
    assert q4k["train"]["init_from"] == str(tmp_path / "runs" / q4["run_id"] / "ckpt_0.90.pt")


def test_ea_plan_names(tmp_path):
    ids = [c["run_id"] for _, c in ea.plan([1, 2], tmp_path)]
    assert len(ids) == len(set(ids)) == 12
    assert "ea-tq2-1.00b-s2" in ids and "ea-q4k-0.50b" in ids
