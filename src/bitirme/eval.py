"""Perplexity ve doğrulama kaybı (G-07).

`llamacpp_perplexity` llama.cpp b12004'teki `llama-perplexity` aracının
(tools/perplexity/perplexity.cpp, perplexity()) pencerelemesini birebir kopyalar:

  1. Token dizisi n_ctx'lik örtüşmeyen parçalara bölünür; sondaki artık atılır.
     n_chunk = len(tokens) // n_ctx
  2. Her parçanın ilk token'ı BOS ile değiştirilir (puanlanan token'lar değişmez).
  3. Yalnızca ikinci yarı puanlanır: first = n_ctx // 2 konumundan n_ctx - 2'ye
     kadarki logitler bir sonraki token'ı tahmin eder -> parça başına
     n_ctx - 1 - first = 255 token (n_ctx = 512).
  4. PPL = exp(toplam NLL / toplam puanlanan token).

Token dizisi test.bin'dir; llama-perplexity'nin test.txt'den ürettiği token'larla
birebir aynı olduğu 4. veri adımında (check_llamacpp_tokens.py) doğrulandı.
Test kümesinde: 5.001.079 token -> 9.767 parça x 255 = 2.490.585 puanlanan token.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def load_tokens(path: str | Path) -> np.ndarray:
    return np.memmap(path, dtype=np.uint16, mode="r")


def chunk_layout(n_tokens: int, n_ctx: int = 512, max_chunks: int | None = None) -> tuple[int, int, int]:
    """(parça sayısı, first, parça başına puanlanan token) — llama-perplexity ile aynı."""
    n_chunk = n_tokens // n_ctx
    if max_chunks is not None:
        n_chunk = min(n_chunk, max_chunks)
    first = n_ctx // 2
    return n_chunk, first, n_ctx - 1 - first


@torch.no_grad()
def llamacpp_perplexity(model, tokens: np.ndarray, bos_id: int, n_ctx: int = 512, batch_size: int = 16,
                        max_chunks: int | None = None, device: str = "cpu", autocast_dtype=None,
                        progress: bool = False) -> dict:
    model.eval()
    n_chunk, first, per_chunk = chunk_layout(len(tokens), n_ctx, max_chunks)
    if n_chunk == 0:
        raise ValueError(f"{len(tokens)} token, n_ctx={n_ctx} için yetersiz")

    nll_sum = 0.0  # llama.cpp gibi double biriktir
    count = 0
    for b0 in range(0, n_chunk, batch_size):
        b1 = min(b0 + batch_size, n_chunk)
        x = torch.from_numpy(np.asarray(tokens[b0 * n_ctx:b1 * n_ctx], dtype=np.int64)).view(b1 - b0, n_ctx)
        targets = x[:, first + 1:].clone()   # orijinal token'lar
        x[:, 0] = bos_id                      # 2. adım
        x = x.to(device)
        with torch.autocast(device_type=device.split(":")[0], dtype=autocast_dtype,
                            enabled=autocast_dtype is not None):
            logits = model(input_ids=x).logits[:, first:n_ctx - 1]
        logp = F.log_softmax(logits.float(), dim=-1)
        nll = -logp.gather(-1, targets.to(device).unsqueeze(-1)).squeeze(-1)
        nll_sum += nll.double().sum().item()
        count += nll.numel()
        if progress and (b0 // batch_size) % 50 == 0:
            print(f"  [{b1}/{n_chunk}] ppl={math.exp(nll_sum / count):.4f}", flush=True)

    assert count == n_chunk * per_chunk
    return {"ppl": math.exp(nll_sum / count), "nll_mean": nll_sum / count, "n_chunks": n_chunk,
            "n_scored": count, "n_ctx": n_ctx, "first": first}


def fixed_val_windows(tokens: np.ndarray, n_tokens: int, ctx: int = 512) -> torch.Tensor:
    """Doğrulama kaybı için baştan, örtüşmeyen (ctx + 1)'lik sabit pencereler.

    Her değerlendirmede aynı pencereler kullanıldığı için eğrideki değişim
    yalnızca modelden gelir. n_tokens ctx'in katı olmalı.
    """
    if n_tokens % ctx:
        raise ValueError(f"val_tokens={n_tokens} ctx={ctx}'in katı değil")
    n = n_tokens // ctx
    if n * (ctx + 1) > len(tokens):
        raise ValueError(f"val.bin'de {n} pencere için yeterli token yok")
    arr = np.asarray(tokens[:n * (ctx + 1)], dtype=np.int64)
    return torch.from_numpy(arr).view(n, ctx + 1)


@torch.no_grad()
def val_loss(model, windows: torch.Tensor, batch_size: int, device: str, autocast_dtype=None) -> float:
    """Ortalama token başına çapraz entropi (nats)."""
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    for i in range(0, len(windows), batch_size):
        w = windows[i:i + batch_size].to(device)
        with torch.autocast(device_type=device.split(":")[0], dtype=autocast_dtype,
                            enabled=autocast_dtype is not None):
            logits = model(input_ids=w[:, :-1], use_cache=False).logits  # KV-cache gereksiz; logitler aynı
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), w[:, 1:].reshape(-1), reduction="sum")
        total += loss.item()
        count += w[:, 1:].numel()
    model.train(was_training)
    return total / count
