import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bitirme.data import TokenWindowLoader  # noqa: E402


@pytest.fixture
def bin_file(tmp_path):
    p = tmp_path / "train.bin"
    np.arange(10_000, dtype=np.uint16).tofile(p)  # token i = konum i, kaydırma kolay sınanır
    return p


def test_shift_and_shape(bin_file):
    x, y = TokenWindowLoader(bin_file, batch_size=4, ctx=16).next_batch()
    assert x.shape == y.shape == (4, 16) and x.dtype == torch.int64
    assert torch.equal(y, x + 1)
    assert torch.equal(x[:, 1:], x[:, :-1] + 1)  # bitişik pencere


def test_same_seed_same_batches(bin_file):
    a, b = TokenWindowLoader(bin_file, 4, 16, seed=3), TokenWindowLoader(bin_file, 4, 16, seed=3)
    for _ in range(5):
        assert torch.equal(a.next_batch()[0], b.next_batch()[0])
    c = TokenWindowLoader(bin_file, 4, 16, seed=4)
    assert not torch.equal(TokenWindowLoader(bin_file, 4, 16, seed=3).next_batch()[0], c.next_batch()[0])


def test_resume_matches_uninterrupted(bin_file):
    full = TokenWindowLoader(bin_file, 4, 16, seed=1)
    ref = [full.next_batch()[0] for _ in range(10)]

    first = TokenWindowLoader(bin_file, 4, 16, seed=1)
    for _ in range(6):
        first.next_batch()
    state = first.state_dict()
    resumed = TokenWindowLoader(bin_file, 4, 16, seed=1)
    resumed.load_state_dict(state)
    for i in range(6, 10):
        assert torch.equal(resumed.next_batch()[0], ref[i])
    assert resumed.tokens_seen == 10 * 4 * 16


def test_token_budget_exact(bin_file):
    ld = TokenWindowLoader(bin_file, 4, 16)
    steps = ld.steps_for(640)
    for _ in range(steps):
        ld.next_batch()
    assert ld.tokens_seen == 640
    with pytest.raises(ValueError):
        ld.steps_for(650)


def test_windows_stay_in_bounds(bin_file):
    ld = TokenWindowLoader(bin_file, 64, 16, seed=0)
    for _ in range(200):
        _, y = ld.next_batch()
        assert int(y.max()) <= 9_999
