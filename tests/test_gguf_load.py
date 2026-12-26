"""GGUF -> PyTorch yükleyici testleri (src/bitirme/gguf_load.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bitirme.gguf_load import ACT_FOR_WEIGHT, rope_unpermute  # noqa: E402


def _rope_permute(w: np.ndarray, n_head: int) -> np.ndarray:
    """scripts/export/check_gguf_vs_hf.py içindeki ileri permütasyon."""
    return w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


@pytest.mark.parametrize("n_head,d_head,in_dim", [(5, 64, 320), (8, 64, 512), (12, 64, 768)])
def test_rope_unpermute_is_exact_inverse(n_head: int, d_head: int, in_dim: int) -> None:
    rng = np.random.default_rng(42)
    w = rng.standard_normal((n_head * d_head, in_dim)).astype(np.float32)
    assert np.array_equal(rope_unpermute(_rope_permute(w, n_head), n_head), w)
    assert np.array_equal(_rope_permute(rope_unpermute(w, n_head), n_head), w)


def test_act_mapping_covers_all_quant_formats() -> None:
    assert ACT_FOR_WEIGHT["TQ2_0"] == "q8_k"
    assert ACT_FOR_WEIGHT["Q4_K"] == "q8_k"
    assert ACT_FOR_WEIGHT["Q4_0"] == "q8_0"
    assert ACT_FOR_WEIGHT["Q8_0"] == "q8_0"
    assert "F16" not in ACT_FOR_WEIGHT
