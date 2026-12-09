"""Eğitim veri yükleyicileri (G-04).

İki yükleyici var: `TokenWindowLoader` (rastgele, tekrarlı pencereler; eski koşular)
ve `EpochWindowLoader` (tek epoch, tekrarsız; iso-byte deneyi, dosyanın sonunda).
Aşağıdaki açıklama `TokenWindowLoader` içindir.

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
        self.gen.set_state(state["gen_state"].cpu())  # kontrol noktası GPU'ya yüklenmiş olabilir


class EpochWindowLoader:
    """Tek epoch, tekrarsız pencere yükleyici (iso-byte deneyi).

    `train.bin` örtüşmeyen pencerelere bölünür: pencere i = data[i*ctx : i*ctx + ctx + 1]
    (ardışık pencereler yalnızca hedef için tek token paylaşır, girdiler örtüşmez).
    Pencere sırası `seed` ile sabit bir permütasyondur ve baştan sona bir kez okunur;
    hiçbir pencere iki kez görülmez. Veri biterse hata verir.

    Sıra pencere cinsinden tutulduğu için micro-batch boyutundan bağımsızdır: global
    batch'i aynı olan kollar (32x16, 16x32, 8x64) her adımda aynı 512 pencereyi görür.

    bos_id verilirse her pencerenin ilk girdi token'ı BOS yapılır (y değişmez);
    llama-perplexity de her parçanın ilk token'ını BOS ile değiştirir.
    """

    def __init__(self, path: str | Path, batch_size: int, ctx: int = 512, seed: int = 0,
                 bos_id: int | None = None, dtype: np.dtype = np.uint16):
        self.path = Path(path)
        self.data = np.memmap(self.path, dtype=dtype, mode="r")
        self.n_windows = (len(self.data) - 1) // ctx
        if self.n_windows < 1:
            raise ValueError(f"{self.path}: {len(self.data)} token, ctx={ctx} için çok kısa")
        self.batch_size = batch_size
        self.ctx = ctx
        self.seed = seed
        self.bos_id = bos_id
        self.order = np.random.Generator(np.random.PCG64(seed)).permutation(self.n_windows)
        self.pos = 0          # tüketilen pencere sayısı
        self.step = 0
        self.tokens_seen = 0

    @property
    def tokens_per_step(self) -> int:
        return self.batch_size * self.ctx

    def steps_for(self, total_tokens: int) -> int:
        if total_tokens % self.tokens_per_step:
            raise ValueError(f"T={total_tokens} adım başına token sayısının ({self.tokens_per_step}) katı değil")
        return total_tokens // self.tokens_per_step

    def ensure_capacity(self, total_tokens: int) -> None:
        """T token'ı tekrarsız karşılayacak kadar pencere var mı; yoksa hata."""
        need = -(-total_tokens // self.ctx)
        if need > self.n_windows:
            raise ValueError(f"{self.path}: {self.n_windows:,} pencere var, T={total_tokens:,} için "
                             f"{need:,} gerekiyor (tek epoch, tekrar yok)")

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        end = self.pos + self.batch_size
        if end > self.n_windows:
            raise RuntimeError(f"veri bitti: {self.n_windows:,} pencerenin hepsi kullanıldı (tekrar yok)")
        idx = self.order[self.pos:end]
        win = np.stack([self.data[i * self.ctx:i * self.ctx + self.ctx + 1] for i in idx]).astype(np.int64)
        win = torch.from_numpy(win)
        x, y = win[:, :-1].clone(), win[:, 1:]
        if self.bos_id is not None:
            x[:, 0] = self.bos_id
        self.pos = end
        self.step += 1
        self.tokens_seen += self.tokens_per_step
        return x, y

    def __iter__(self):
        while True:
            yield self.next_batch()

    def state_dict(self) -> dict:
        return {"kind": "epoch", "path": str(self.path), "batch_size": self.batch_size, "ctx": self.ctx,
                "seed": self.seed, "bos_id": self.bos_id, "n_windows": self.n_windows,
                "pos": self.pos, "step": self.step, "tokens_seen": self.tokens_seen}

    def load_state_dict(self, state: dict) -> None:
        # batch_size bilerek kontrol edilmez: sıra pencere cinsinden, micro-batch değişse de aynı kalır.
        for k in ("ctx", "seed", "bos_id", "n_windows"):
            if state.get(k) != getattr(self, k):
                raise ValueError(f"kontrol noktasındaki {k}={state.get(k)}, şu anki {getattr(self, k)}")
        self.pos = state["pos"]
        self.step = state["step"]
        self.tokens_seen = state["tokens_seen"]
