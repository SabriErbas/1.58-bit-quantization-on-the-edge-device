"""Paket B + SciQ temel dil modeli (base LM) benchmark motoru (SABRI_GOREVLER Madde 4).

Kapsam:
  1. wikitext103   : Dağılım dışı (OOD) dil modelleme — bpb, ppl, %95 GA (llama.cpp pencerelemesi)
  2. blimp         : 67 alt-görev (67.000 minimal çift) — dilbilgisi acc, marj, alan kırılımı, %95 GA
  3. lambada       : LAMBADA OpenAI (5.153 pasaj) — son kelime ppl, acc, nll, %95 GA
  4. hellaswag     : 10.042 örnek — doğal devam acc, acc_norm, sürekli NLL/bayt, gold olasılık, %95 GA
  5. piqa          : 1.838 örnek — fiziksel sağduyu (acc, acc_norm, sürekli NLL, %95 GA)
  6. arc_easy      : 2.376 örnek — temel fen/bilgi (acc, acc_norm, sürekli NLL, %95 GA)
  7. sciq_support  : 1.000 örnek — destek paragraflı bilim soruları (okuduğunu anlama + bilim)
  8. sciq_nosupport: 1.000 örnek — destek paragrafsız bilim soruları (saf bilgi)

Tasarım ilkeleri:
  - Modeller instruct/sohbet modeli değildir; A/B/C/D harf tahmini ya da sohbet kalıbı kullanılmaz.
    Her şıkkın tam metni koşullu devam olasılığıyla (log P(devam | bağlam)) puanlanır.
  - Uzunluğa göre sıralı dinamik yığınlama (attention_mask ile sağdan dolgu): tekil çalıştırma ile
    matematiksel olarak eşdeğer, RTX 3050 GPU'da yüksek hız.
  - Tüm veri setleri data/benchmarks/ altında bir kez önbelleklenir; sonraki modellerde çevrimdışı okunur.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Callable

import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F

from .config import ROOT
from .eval import chunk_layout, llamacpp_perplexity

BENCH_CACHE = ROOT / "data" / "benchmarks"

ALL_TASKS = (
    "wikitext103",
    "blimp",
    "lambada",
    "hellaswag",
    "piqa",
    "arc_easy",
    "sciq_support",
    "sciq_nosupport",
)


# ---------------------------------------------------------------- istatistik

def mean_ci95(values: np.ndarray | list[float]) -> tuple[float, float]:
    """Ortalama ve %95 güven aralığı yarı genişliği (1,96 * SE)."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return float("nan"), float("nan")
    m = float(arr.mean())
    if n == 1:
        return m, 0.0
    se = float(arr.std(ddof=1)) / math.sqrt(n)
    return m, 1.96 * se


def prop_ci95(hits: np.ndarray | list[float]) -> tuple[float, float]:
    """Oran (accuracy) ve Wald %95 güven aralığı yarı genişliği."""
    arr = np.asarray(hits, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return float("nan"), float("nan")
    p = float(arr.mean())
    se = math.sqrt(max(p * (1.0 - p), 0.0) / n)
    return p, 1.96 * se


# ---------------------------------------------------------------- veri önbelleği

def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _hellaswag_clean(text: str) -> str:
    """EleutherAI lm-eval HellaSwag metin temizliği ([title] etiketlerini temizler)."""
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    text = text.replace("  ", " ")
    return text.strip()


def load_wikitext103_text(cache_dir: Path = BENCH_CACHE) -> str:
    path = cache_dir / "wikitext103_test.txt"
    if not path.exists():
        from datasets import load_dataset
        ds = load_dataset(
            "Salesforce/wikitext",
            data_files={"test": "wikitext-103-raw-v1/test-00000-of-00001.parquet"},
            split="test",
        )
        text = "\n".join(line.rstrip("\n") for line in ds["text"]) + "\n"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return path.read_text(encoding="utf-8")


def load_blimp_items(cache_dir: Path = BENCH_CACHE) -> list[dict]:
    path = cache_dir / "blimp.jsonl"
    if not path.exists():
        from datasets import get_dataset_config_names, load_dataset
        cfgs = sorted(get_dataset_config_names("nyu-mll/blimp"))
        rows: list[dict] = []
        for cfg in cfgs:
            ds = load_dataset("nyu-mll/blimp", cfg, split="train")
            for ex in ds:
                rows.append({
                    "paradigm": cfg,
                    "field": ex.get("field", ""),
                    "good": ex["sentence_good"],
                    "bad": ex["sentence_bad"],
                })
        _write_jsonl(path, rows)
    return _read_jsonl(path)


def load_lambada_items(cache_dir: Path = BENCH_CACHE) -> list[dict]:
    path = cache_dir / "lambada_openai.jsonl"
    if not path.exists():
        from datasets import load_dataset
        ds = load_dataset("EleutherAI/lambada_openai", "en", split="test")
        rows = [{"text": ex["text"]} for ex in ds]
        _write_jsonl(path, rows)
    return _read_jsonl(path)


def load_hellaswag_items(cache_dir: Path = BENCH_CACHE) -> list[dict]:
    path = cache_dir / "hellaswag_val.jsonl"
    if not path.exists():
        from datasets import load_dataset
        ds = load_dataset("Rowan/hellaswag", split="validation")
        rows = []
        for ex in ds:
            ctx_b = ex["ctx_b"]
            ctx_b = ctx_b[0].upper() + ctx_b[1:] if ctx_b else ""
            raw_ctx = f"{ex['activity_label']}: {ex['ctx_a']} {ctx_b}".strip()
            rows.append({
                "ctx": _hellaswag_clean(raw_ctx),
                "endings": [_hellaswag_clean(e) for e in ex["endings"]],
                "label": int(ex["label"]),
            })
        _write_jsonl(path, rows)
    return _read_jsonl(path)


def load_piqa_items(cache_dir: Path = BENCH_CACHE) -> list[dict]:
    path = cache_dir / "piqa_val.jsonl"
    if not path.exists():
        from datasets import load_dataset
        ds = load_dataset("baber/piqa", split="validation")
        rows = [
            {"goal": ex["goal"].strip(), "choices": [ex["sol1"].strip(), ex["sol2"].strip()], "label": int(ex["label"])}
            for ex in ds
        ]
        _write_jsonl(path, rows)
    return _read_jsonl(path)


def load_arc_easy_items(cache_dir: Path = BENCH_CACHE) -> list[dict]:
    path = cache_dir / "arc_easy_test.jsonl"
    if not path.exists():
        from datasets import load_dataset
        ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
        rows = []
        for ex in ds:
            labels = ex["choices"]["label"]
            texts = [t.strip() for t in ex["choices"]["text"]]
            gold = labels.index(ex["answerKey"])
            rows.append({"question": ex["question"].strip(), "choices": texts, "label": gold})
        _write_jsonl(path, rows)
    return _read_jsonl(path)


def load_sciq_items(cache_dir: Path = BENCH_CACHE) -> list[dict]:
    path = cache_dir / "sciq_test.jsonl"
    if not path.exists():
        from datasets import load_dataset
        ds = load_dataset("allenai/sciq", split="test")
        rows = []
        for ex in ds:
            choices = [
                ex["correct_answer"].strip(),
                ex["distractor1"].strip(),
                ex["distractor2"].strip(),
                ex["distractor3"].strip(),
            ]
            rows.append({
                "question": ex["question"].strip(),
                "support": (ex.get("support") or "").strip(),
                "choices": choices,
                "label": 0,
            })
        _write_jsonl(path, rows)
    return _read_jsonl(path)


# ---------------------------------------------------------------- çekirdek puanlayıcı

def prepare_span(
    sp: spm.SentencePieceProcessor,
    prefix: str,
    continuation: str,
    bos_id: int,
    n_ctx: int = 512,
) -> tuple[list[int], int]:
    """(prefix + continuation) için token dizisi ve puanlanacak devamın başlangıç konumu.

    BPE sınır birleşmelerine karşı prefix ile (prefix + continuation) dizilerinin en uzun
    ortak önekini bulur; n_ctx aşılırsa BOS'u (konum 0) koruyarak soldan kırpar.
    """
    full_ids = [bos_id] + sp.encode(prefix + continuation)
    ctx_ids = [bos_id] + (sp.encode(prefix) if prefix else [])

    k = 0
    lim = min(len(full_ids), len(ctx_ids))
    while k < lim and full_ids[k] == ctx_ids[k]:
        k += 1
    if k >= len(full_ids):
        k = max(1, len(full_ids) - 1)

    if len(full_ids) > n_ctx:
        drop = len(full_ids) - n_ctx
        full_ids = [bos_id] + full_ids[1 + drop:]
        k = max(1, k - drop)

    return full_ids, k


@torch.no_grad()
def score_spans(
    model,
    spans: list[tuple[list[int], int]],
    device: str = "cuda",
    *,
    max_batch_tokens: int = 8192,
    max_batch_size: int = 64,
    need_exact_match: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Her (seq, start) için seq[start:]'nin toplam log-olasılığını hesaplar.

    Uzunluğa göre sıralı dinamik yığınlama (sağdan dolgu + attention_mask) kullanır;
    çıktı giriş sırasına geri dizilir.
    """
    model.eval()
    n = len(spans)
    logp_out = np.zeros(n, dtype=np.float64)
    ntok_out = np.zeros(n, dtype=np.int64)
    exact_out = np.zeros(n, dtype=np.bool_) if need_exact_match else None

    if n == 0:
        return logp_out, ntok_out, exact_out

    order = sorted(range(n), key=lambda i: len(spans[i][0]))
    pad_id = int(getattr(model.config, "pad_token_id", None) or 0)

    pos = 0
    while pos < n:
        batch_idx: list[int] = []
        max_len = 0
        while pos < n and len(batch_idx) < max_batch_size:
            cand_len = len(spans[order[pos]][0])
            new_max = max(max_len, cand_len)
            if batch_idx and new_max * (len(batch_idx) + 1) > max_batch_tokens:
                break
            batch_idx.append(order[pos])
            max_len = new_max
            pos += 1

        bsz = len(batch_idx)
        inp = torch.full((bsz, max_len), pad_id, dtype=torch.long)
        mask = torch.zeros((bsz, max_len), dtype=torch.long)
        for bi, orig_i in enumerate(batch_idx):
            seq = spans[orig_i][0]
            L = len(seq)
            inp[bi, :L] = torch.tensor(seq, dtype=torch.long)
            mask[bi, :L] = 1

        logits = model(input_ids=inp.to(device), attention_mask=mask.to(device), use_cache=False).logits
        logp = F.log_softmax(logits.float(), dim=-1)

        for bi, orig_i in enumerate(batch_idx):
            seq, start = spans[orig_i]
            L = len(seq)
            if L <= start:
                continue
            tgt = inp[bi, start:L].to(device)
            sl = logp[bi, start - 1:L - 1]
            tok_lp = sl.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            logp_out[orig_i] = float(tok_lp.double().sum().item())
            ntok_out[orig_i] = L - start
            if exact_out is not None:
                pred = sl.argmax(dim=-1)
                exact_out[orig_i] = bool((pred == tgt).all().item())

    return logp_out, ntok_out, exact_out


# ---------------------------------------------------------------- şablonlar (base LM)

def format_mc_prompt(task: str, item: dict, template_style: str = "base_opt") -> tuple[str, list[str]]:
    """Çoktan seçmeli bir örneği (prefix, [continuation_0, ...]) biçimine çevirir.

    template_style:
      - "base_opt": base LM deneysel en iyi karışım (PIQA/ARC-Easy: etiketsiz düz devam;
                    SciQ: Question:/Answer:, çünkü SciQ cevapları 1-2 kelimelik terimler).
      - "natural" : tüm görevlerde etiketsiz düz devam.
      - "qa"      : PIQA/ARC-Easy/SciQ'de Question:/Answer: kalıbı.
    """
    if task == "hellaswag":
        return item["ctx"], [" " + e for e in item["endings"]]

    use_qa = template_style == "qa" or (template_style == "base_opt" and task in ("sciq_support", "sciq_nosupport"))

    if task == "piqa":
        if use_qa:
            return f"Question: {item['goal']}\nAnswer:", [" " + c for c in item["choices"]]
        return item["goal"], [" " + c for c in item["choices"]]

    if task == "arc_easy":
        if use_qa:
            return f"Question: {item['question']}\nAnswer:", [" " + c for c in item["choices"]]
        return item["question"], [" " + c for c in item["choices"]]

    if task == "sciq_support":
        sup = item.get("support", "")
        if use_qa:
            pre = f"{sup}\nQuestion: {item['question']}\nAnswer:" if sup else f"Question: {item['question']}\nAnswer:"
        else:
            pre = f"{sup}\n{item['question']}" if sup else item["question"]
        return pre, [" " + c for c in item["choices"]]

    if task == "sciq_nosupport":
        if use_qa:
            return f"Question: {item['question']}\nAnswer:", [" " + c for c in item["choices"]]
        return item["question"], [" " + c for c in item["choices"]]

    raise ValueError(f"bilinmeyen çoktan seçmeli görev: {task}")


# ---------------------------------------------------------------- görev değerlendiricileri

def eval_wikitext103(
    model,
    sp: spm.SentencePieceProcessor,
    device: str = "cuda",
    *,
    n_ctx: int = 512,
    batch_size: int = 16,
    max_items: int | None = None,
    cache_dir: Path = BENCH_CACHE,
) -> dict:
    """WikiText-103 test bölümü: llama.cpp ile birebir pencereleme + kesin UTF-8 bayt bpb + %95 GA."""
    text = load_wikitext103_text(cache_dir)
    tokens = np.asarray(sp.encode(text), dtype=np.uint16)
    bos_id = int(model.config.bos_token_id)

    n_chunk, first, per_chunk = chunk_layout(len(tokens), n_ctx, max_items)
    # Kesin puanlanan tokenların UTF-8 bayt oranı (Denetim E10 ile birebir)
    scored_ids: list[int] = []
    for i in range(n_chunk):
        ch = tokens[i * n_ctx:(i + 1) * n_ctx]
        scored_ids.extend(ch[first + 1:].tolist())
    scored_bytes = len(sp.decode(scored_ids).encode("utf-8"))
    bpt = scored_bytes / len(scored_ids)

    # Parça bazlı NLL ile %95 GA
    model.eval()
    chunk_nlls = np.zeros(n_chunk, dtype=np.float64)
    with torch.no_grad():
        for b0 in range(0, n_chunk, batch_size):
            b1 = min(b0 + batch_size, n_chunk)
            x = torch.from_numpy(np.asarray(tokens[b0 * n_ctx:b1 * n_ctx], dtype=np.int64)).view(b1 - b0, n_ctx)
            targets = x[:, first + 1:].clone()
            x[:, 0] = bos_id
            logits = model(input_ids=x.to(device), use_cache=False).logits[:, first:n_ctx - 1]
            logp = F.log_softmax(logits.float(), dim=-1)
            nll = -logp.gather(-1, targets.to(device).unsqueeze(-1)).squeeze(-1)
            chunk_nlls[b0:b1] = nll.double().mean(dim=-1).cpu().numpy()

    nll_mean, nll_ci = mean_ci95(chunk_nlls)
    bpb_chunks = chunk_nlls / (math.log(2.0) * bpt)
    bpb_mean, bpb_ci = mean_ci95(bpb_chunks)
    return {
        "task": "wikitext103",
        "n_chunks": n_chunk,
        "n_scored_tokens": len(scored_ids),
        "scored_bytes": scored_bytes,
        "bytes_per_token": round(bpt, 6),
        "ppl": round(math.exp(nll_mean), 4),
        "nll_mean": round(nll_mean, 5),
        "nll_ci95": round(nll_ci, 5),
        "bpb": round(bpb_mean, 5),
        "bpb_ci95": round(bpb_ci, 5),
    }


def eval_blimp(
    model,
    sp: spm.SentencePieceProcessor,
    device: str = "cuda",
    *,
    n_ctx: int = 512,
    max_items: int | None = None,
    cache_dir: Path = BENCH_CACHE,
) -> dict:
    """BLiMP (67 alt-görev): minimal cümle çifti dilbilgisi doğrulaması."""
    items = load_blimp_items(cache_dir)
    if max_items is not None:
        # Her alt görevden eşit dilim al
        by_p: dict[str, list[dict]] = {}
        for it in items:
            by_p.setdefault(it["paradigm"], []).append(it)
        per_p = max(1, max_items // len(by_p))
        items = [ex for p in sorted(by_p) for ex in by_p[p][:per_p]]

    bos_id = int(model.config.bos_token_id)
    spans: list[tuple[list[int], int]] = []
    byte_lens: list[int] = []
    for it in items:
        for key in ("good", "bad"):
            s = it[key]
            spans.append(prepare_span(sp, "", s, bos_id, n_ctx))
            byte_lens.append(max(len(s.encode("utf-8")), 1))

    lps, _, _ = score_spans(model, spans, device=device)
    lp_good = lps[0::2]
    lp_bad = lps[1::2]
    b_good = np.asarray(byte_lens[0::2], dtype=np.float64)
    b_bad = np.asarray(byte_lens[1::2], dtype=np.float64)

    hits = np.where(lp_good > lp_bad, 1.0, np.where(lp_good == lp_bad, 0.5, 0.0))
    norm_g = lp_good / b_good
    norm_b = lp_bad / b_bad
    hits_norm = np.where(norm_g > norm_b, 1.0, np.where(norm_g == norm_b, 0.5, 0.0))
    margins = lp_good - lp_bad

    acc, acc_ci = prop_ci95(hits)
    acc_n, acc_n_ci = prop_ci95(hits_norm)
    mar_m, mar_ci = mean_ci95(margins)

    by_paradigm: dict[str, list[float]] = {}
    by_field: dict[str, list[float]] = {}
    for it, h in zip(items, hits):
        by_paradigm.setdefault(it["paradigm"], []).append(float(h))
        by_field.setdefault(it["field"] or "other", []).append(float(h))

    paradigm_acc = {k: round(float(np.mean(v)), 4) for k, v in sorted(by_paradigm.items())}
    field_acc = {k: round(float(np.mean(v)), 4) for k, v in sorted(by_field.items())}
    macro_m, macro_ci = mean_ci95(list(paradigm_acc.values()))

    return {
        "task": "blimp",
        "n": len(items),
        "n_paradigms": len(paradigm_acc),
        "acc": round(acc, 5),
        "acc_ci95": round(acc_ci, 5),
        "acc_macro_paradigm": round(macro_m, 5),
        "acc_macro_ci95": round(macro_ci, 5),
        "acc_norm": round(acc_n, 5),
        "acc_norm_ci95": round(acc_n_ci, 5),
        "margin_nats": round(mar_m, 5),
        "margin_ci95": round(mar_ci, 5),
        "by_field": field_acc,
        "by_paradigm": paradigm_acc,
    }


def eval_lambada(
    model,
    sp: spm.SentencePieceProcessor,
    device: str = "cuda",
    *,
    n_ctx: int = 512,
    max_items: int | None = None,
    cache_dir: Path = BENCH_CACHE,
) -> dict:
    """LAMBADA OpenAI: bağlamdan son kelime tahmini (kelime düzeyi PPL + greedy exact match)."""
    items = load_lambada_items(cache_dir)
    if max_items is not None:
        items = items[:max_items]

    bos_id = int(model.config.bos_token_id)
    spans: list[tuple[list[int], int]] = []
    target_bytes: list[int] = []
    for it in items:
        txt = it["text"].rstrip()
        idx = txt.rfind(" ")
        if idx <= 0:
            ctx, tgt = "", txt
        else:
            ctx, tgt = txt[:idx], txt[idx:]  # baştaki boşluk korunur
        spans.append(prepare_span(sp, ctx, tgt, bos_id, n_ctx))
        target_bytes.append(max(len(tgt.encode("utf-8")), 1))

    lps, ntoks, exact = score_spans(model, spans, device=device, need_exact_match=True)
    word_nlls = -lps
    nll_m, nll_ci = mean_ci95(word_nlls)
    acc, acc_ci = prop_ci95(exact.astype(np.float64))
    bpb_vals = word_nlls / (math.log(2.0) * np.asarray(target_bytes, dtype=np.float64))
    bpb_m, bpb_ci = mean_ci95(bpb_vals)

    return {
        "task": "lambada",
        "n": len(items),
        "ppl": round(math.exp(nll_m), 4),
        "ppl_ci95_low": round(math.exp(max(nll_m - nll_ci, -50.0)), 4),
        "ppl_ci95_high": round(math.exp(min(nll_m + nll_ci, 50.0)), 4),
        "word_nll_mean": round(nll_m, 5),
        "word_nll_ci95": round(nll_ci, 5),
        "acc": round(acc, 5),
        "acc_ci95": round(acc_ci, 5),
        "bpb_target": round(bpb_m, 5),
        "bpb_target_ci95": round(bpb_ci, 5),
        "avg_target_tokens": round(float(ntoks.mean()), 3),
    }


def eval_multiple_choice(
    task: str,
    items: list[dict],
    model,
    sp: spm.SentencePieceProcessor,
    device: str = "cuda",
    *,
    template_style: str = "base_opt",
    n_ctx: int = 512,
    max_items: int | None = None,
) -> dict:
    """Çoktan seçmeli görev değerlendirmesi (base LM koşullu devam log-olasılığı).

    Raporlanan metrikler:
      - acc            : toplam log-olasılığa göre doğruluk + %95 GA
      - acc_norm       : bayt-uzunluğu normalize log-olasılığa göre doğruluk + %95 GA (EleutherAI standardı)
      - gold_nll_byte  : doğru şıkkın bayt başına sürekli NLL'i (şans bandına takılmayan sürekli sinyal) + %95 GA
      - gold_bpb       : gold_nll_byte / ln(2)
      - gold_prob_norm : normalize log-olasılıklar üstünde softmax ile doğru şık olasılığı + %95 GA
    """
    if max_items is not None:
        items = items[:max_items]

    bos_id = int(model.config.bos_token_id)
    spans: list[tuple[list[int], int]] = []
    byte_lens: list[int] = []
    group_sizes: list[int] = []
    gold_indices: list[int] = []

    for it in items:
        prefix, conts = format_mc_prompt(task, it, template_style=template_style)
        group_sizes.append(len(conts))
        gold_indices.append(int(it["label"]))
        for c in conts:
            spans.append(prepare_span(sp, prefix, c, bos_id, n_ctx))
            byte_lens.append(max(len(c.strip().encode("utf-8")), 1))

    lps, _, _ = score_spans(model, spans, device=device)

    n = len(items)
    hits = np.zeros(n, dtype=np.float64)
    hits_norm = np.zeros(n, dtype=np.float64)
    gold_nll_byte = np.zeros(n, dtype=np.float64)
    gold_prob_norm = np.zeros(n, dtype=np.float64)
    chance_sum = 0.0

    off = 0
    for i, (k, g) in enumerate(zip(group_sizes, gold_indices)):
        lp = lps[off:off + k]
        bl = np.asarray(byte_lens[off:off + k], dtype=np.float64)
        off += k

        norm_lp = lp / bl
        hits[i] = 1.0 if int(np.argmax(lp)) == g else 0.0
        hits_norm[i] = 1.0 if int(np.argmax(norm_lp)) == g else 0.0
        gold_nll_byte[i] = -norm_lp[g]

        # Normalize log-olasılıklar üstünde sayısal kararlı softmax
        shifted = norm_lp - norm_lp.max()
        probs = np.exp(shifted)
        probs /= probs.sum()
        gold_prob_norm[i] = float(probs[g])
        chance_sum += 1.0 / k

    acc, acc_ci = prop_ci95(hits)
    acc_n, acc_n_ci = prop_ci95(hits_norm)
    gnll, gnll_ci = mean_ci95(gold_nll_byte)
    gprob, gprob_ci = mean_ci95(gold_prob_norm)

    return {
        "task": task,
        "template_style": template_style,
        "n": n,
        "chance": round(chance_sum / n, 4) if n else 0.0,
        "acc": round(acc, 5),
        "acc_ci95": round(acc_ci, 5),
        "acc_norm": round(acc_n, 5),
        "acc_norm_ci95": round(acc_n_ci, 5),
        "gold_nll_byte": round(gnll, 5),
        "gold_nll_byte_ci95": round(gnll_ci, 5),
        "gold_bpb": round(gnll / math.log(2.0), 5),
        "gold_bpb_ci95": round(gnll_ci / math.log(2.0), 5),
        "gold_prob_norm": round(gprob, 5),
        "gold_prob_norm_ci95": round(gprob_ci, 5),
    }


def run_task(
    task: str,
    model,
    sp: spm.SentencePieceProcessor,
    device: str = "cuda",
    *,
    template_style: str = "base_opt",
    n_ctx: int = 512,
    max_items: int | None = None,
    cache_dir: Path = BENCH_CACHE,
) -> dict:
    if task == "wikitext103":
        return eval_wikitext103(model, sp, device=device, n_ctx=n_ctx, max_items=max_items, cache_dir=cache_dir)
    if task == "blimp":
        return eval_blimp(model, sp, device=device, n_ctx=n_ctx, max_items=max_items, cache_dir=cache_dir)
    if task == "lambada":
        return eval_lambada(model, sp, device=device, n_ctx=n_ctx, max_items=max_items, cache_dir=cache_dir)
    loaders: dict[str, Callable[[Path], list[dict]]] = {
        "hellaswag": load_hellaswag_items,
        "piqa": load_piqa_items,
        "arc_easy": load_arc_easy_items,
        "sciq_support": load_sciq_items,
        "sciq_nosupport": load_sciq_items,
    }
    if task in loaders:
        return eval_multiple_choice(
            task, loaders[task](cache_dir), model, sp, device=device,
            template_style=template_style, n_ctx=n_ctx, max_items=max_items,
        )
    raise ValueError(f"bilinmeyen benchmark görevi: {task!r} (geçerli: {', '.join(ALL_TASKS)})")
