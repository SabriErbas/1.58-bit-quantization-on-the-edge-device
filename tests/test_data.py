import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bitirme.data import EpochWindowLoader, TokenWindowLoader  # noqa: E402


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


# ------------------------------------------------------------ EpochWindowLoader

def test_epoch_no_repeat_and_shift(bin_file):
    ld = EpochWindowLoader(bin_file, batch_size=8, ctx=16, seed=0)
    assert ld.n_windows == (10_000 - 1) // 16
    starts = []
    for _ in range(ld.n_windows // 8):
        x, y = ld.next_batch()
        assert torch.equal(y, x + 1) and torch.equal(x[:, 1:], x[:, :-1] + 1)
        assert bool((x[:, 0] % 16 == 0).all())  # pencereler 16'nın katında başlar (örtüşmez)
        starts += x[:, 0].tolist()
    assert len(starts) == len(set(starts))  # tekrar yok
    with pytest.raises(RuntimeError):
        for _ in range(2):
            ld.next_batch()


def test_epoch_order_independent_of_microbatch(bin_file):
    a, b = EpochWindowLoader(bin_file, 8, 16, seed=5), EpochWindowLoader(bin_file, 2, 16, seed=5)
    for _ in range(10):
        xa = a.next_batch()[0]
        xb = torch.cat([b.next_batch()[0] for _ in range(4)])
        assert torch.equal(xa, xb)


def test_epoch_resume_and_bos(bin_file):
    full = EpochWindowLoader(bin_file, 4, 16, seed=1, bos_id=1)
    ref = [full.next_batch() for _ in range(10)]
    assert bool((ref[0][0][:, 0] == 1).all())               # ilk girdi BOS
    assert torch.equal(ref[0][0][:, 1:], ref[0][1][:, :-1])  # geri kalanı ve hedefler değişmez
    first = EpochWindowLoader(bin_file, 4, 16, seed=1, bos_id=1)
    for _ in range(6):
        first.next_batch()
    resumed = EpochWindowLoader(bin_file, 4, 16, seed=1, bos_id=1)
    resumed.load_state_dict(first.state_dict())
    for i in range(6, 10):
        x, y = resumed.next_batch()
        assert torch.equal(x, ref[i][0]) and torch.equal(y, ref[i][1])
    with pytest.raises(ValueError):
        EpochWindowLoader(bin_file, 4, 16, seed=2, bos_id=1).load_state_dict(first.state_dict())


def test_epoch_capacity(bin_file):
    ld = EpochWindowLoader(bin_file, 4, 16)
    ld.ensure_capacity(ld.n_windows * 16)
    with pytest.raises(ValueError):
        ld.ensure_capacity((ld.n_windows + 1) * 16)
