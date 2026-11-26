"""Eğitim veri yükleyici (G-04).

`train.bin` (uint16 token dizisi, tokenize_splits.py çıktısı) üzerinde memmap ile
çalışır; her adımda tohumlu bir üreteçle rastgele başlangıç noktaları seçip
(ctx + 1) uzunluğunda pencereler keser: x = pencere[:-1], y = pencere[1:].

- Aynı tohum -> aynı batch dizisi (makineden ve GPU'dan bağımsız; üreteç CPU'da).
- `tokens_seen` tüketilen (tahmin edilen) token sayısıdır: adım başına batch * ctx.
- `state_dict()` / `load_state_dict()` kontrol noktasından devam için (G-06):
  devam ettirilen koşu kesintisiz koşuyla aynı batch'leri görür.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


class TokenWindowLoader:
    def __init__(self, path: str | Path, batch_size: int, ctx: int = 512, seed: int = 0,
                 dtype: np.dtype = np.uint16):
        self.path = Path(path)
        self.data = np.memmap(self.path, dtype=dtype, mode="r")
        if len(self.data) <= ctx + 1:
            raise ValueError(f"{self.path}: {len(self.data)} token, ctx={ctx} için çok kısa")
        self.batch_size = batch_size
        self.ctx = ctx
        self.seed = seed
        self.gen = torch.Generator(device="cpu").manual_seed(seed)
        self.step = 0
        self.tokens_seen = 0

    @property
    def tokens_per_step(self) -> int:
        return self.batch_size * self.ctx

    def steps_for(self, total_tokens: int) -> int:
        """T token için gereken adım sayısı. T batch*ctx'in katı olmalı ki T tam
        olarak tüketilsin (tüm koşullarda aynı T, PLAN §2)."""
        if total_tokens % self.tokens_per_step:
            raise ValueError(f"T={total_tokens} adım başına token sayısının ({self.tokens_per_step}) katı değil")
        return total_tokens // self.tokens_per_step

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        hi = len(self.data) - (self.ctx + 1)
        starts = torch.randint(0, hi + 1, (self.batch_size,), generator=self.gen).numpy()
        win = np.stack([self.data[s:s + self.ctx + 1] for s in starts]).astype(np.int64)
        win = torch.from_numpy(win)
        self.step += 1
        self.tokens_seen += self.tokens_per_step
        return win[:, :-1], win[:, 1:]

    def __iter__(self):
        while True:
            yield self.next_batch()

    def state_dict(self) -> dict:
        return {"path": str(self.path), "batch_size": self.batch_size, "ctx": self.ctx, "seed": self.seed,
                "step": self.step, "tokens_seen": self.tokens_seen, "gen_state": self.gen.get_state()}

    def load_state_dict(self, state: dict) -> None:
        for k in ("batch_size", "ctx", "seed"):
            if state[k] != getattr(self, k):
                raise ValueError(f"kontrol noktasındaki {k}={state[k]}, şu anki {getattr(self, k)}")
        self.step = state["step"]
        self.tokens_seen = state["tokens_seen"]
        self.gen.set_state(state["gen_state"])
