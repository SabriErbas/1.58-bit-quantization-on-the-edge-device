"""Benchmark puanlayıcı birim testleri (src/bitirme/benchmarks.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import sentencepiece as spm
import torch
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bitirme.benchmarks import mean_ci95, prepare_span, prop_ci95, score_spans  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "tokenizer" / "fineweb_bpe4096.model"
pytestmark = pytest.mark.skipif(not TOKENIZER.exists(), reason="tokenizer/ yok")


def _tiny_model() -> LlamaForCausalLM:
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=4096,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=128,
        bos_token_id=1,
        eos_token_id=2,
    )
    return LlamaForCausalLM(cfg).eval()


def test_batched_score_spans_matches_single_unbatched() -> None:
    """Uzunluğa göre sıralı dinamik yığınlama, tekil (batch=1) hesapla birebir eşleşmeli."""
    sp = spm.SentencePieceProcessor(model_file=str(TOKENIZER))
    model = _tiny_model()
    pairs = [
        ("", "The cat sat on the mat."),
        ("Question: What is water?\nAnswer:", " H2O"),
        ("In a small village near the river, people built", " a wooden bridge across the water."),
        ("Short", " text"),
        ("A much longer context paragraph with many words to test right padding alignment.", " Yes."),
    ]
    spans = [prepare_span(sp, pre, cont, bos_id=1, n_ctx=128) for pre, cont in pairs]

    lp_batched, nt_batched, ex_batched = score_spans(
        model, spans, device="cpu", max_batch_tokens=1024, max_batch_size=8, need_exact_match=True
    )
    lp_single, nt_single, ex_single = score_spans(
        model, spans, device="cpu", max_batch_tokens=1, max_batch_size=1, need_exact_match=True
    )

    assert np.array_equal(nt_batched, nt_single)
    assert np.array_equal(ex_batched, ex_single)
    assert np.allclose(lp_batched, lp_single, atol=1e-4, rtol=1e-5)


def test_prepare_span_truncation_keeps_bos_and_continuation() -> None:
    sp = spm.SentencePieceProcessor(model_file=str(TOKENIZER))
    long_pre = "hello world " * 200
    seq, start = prepare_span(sp, long_pre, " final answer", bos_id=1, n_ctx=64)
    assert len(seq) == 64
    assert seq[0] == 1
    assert 1 <= start < 64


def test_ci95_helpers() -> None:
    m, ci = mean_ci95([1.0, 2.0, 3.0, 4.0])
    assert m == pytest.approx(2.5)
    assert ci > 0
    p, pci = prop_ci95([1, 0, 1, 1])
    assert p == pytest.approx(0.75)
    assert pci == pytest.approx(1.96 * (0.75 * 0.25 / 4) ** 0.5)
