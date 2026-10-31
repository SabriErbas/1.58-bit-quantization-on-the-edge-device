"""3. adım: Ayrımları token dizilerine çevirir.

Her ayrım tek bir uzun metin gibi düşünülür:
    metin  = hikâye_1 + ayraç + hikâye_2 + ayraç + ... + hikâye_n
    tokens = [BOS] + tokenize(metin)
llama.cpp'nin perplexity aracı da test metnini tam olarak böyle görür. Böylece
PyTorch'ta ve llama.cpp'de birebir aynı test token'ları kullanılır (öneri, 4.2).
Bu eşitliği 4. adım (check_llamacpp_tokens.py) doğrular.

Hız için hikâyeler tek tek tokenize edilip aralarına ayracın token'ları konur.
Bu, birleşik metni tokenize etmekle aynı sonucu verir; aşağıda test ayrımında
bu da kontrol edilir.

Çıktılar:
  data/tokens/{train,val,test}.bin  uint16 token dizisi (numpy.memmap ile okunur)
  manifests/data.json               "tokens" bölümü: token sayıları ve SHA-256 özetleri

Kullanım:  python scripts/data/tokenize_splits.py [--overwrite-manifest]
"""

from __future__ import annotations

import argparse
import itertools
import os

import numpy as np
import sentencepiece as spm

from common import ROOT, load_config, path, read_jsonl, record_manifest, sha256_file

BATCH = 10_000


def tokenize_split(sp, src, dst, sep_ids: list[int]) -> tuple[int, int]:
    """Hikâyeleri tokenize edip dst'ye yazar; (hikâye, token) sayılarını döndürür."""
    n_stories = n_tokens = 0
    stories = read_jsonl(src)
    with open(dst, "wb") as f:
        np.array([sp.bos_id()], dtype=np.uint16).tofile(f)
        n_tokens += 1
        while batch := list(itertools.islice(stories, BATCH)):
            out: list[int] = []
            for ids in sp.encode(batch, num_threads=os.cpu_count()):
                if n_stories > 0:
                    out += sep_ids
                out += ids
                n_stories += 1
            np.array(out, dtype=np.uint16).tofile(f)
            n_tokens += len(out)
    return n_stories, n_tokens


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--overwrite-manifest", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    tk = cfg["tokenizer"]
    splits_dir, tokens_dir = path(cfg, "splits_dir"), path(cfg, "tokens_dir")
    model_file = path(cfg, "tokenizer_dir") / f"tinystories_{tk['model_type']}{tk['vocab_size']}.model"
    sp = spm.SentencePieceProcessor(model_file=str(model_file))
    assert sp.vocab_size() <= 65536, "uint16 için sözlük en fazla 65536 olabilir"

    sep_ids = sp.encode(cfg["separator"])
    print(f"Ayraç {cfg['separator']!r} -> token'lar {sep_ids}")

    tokens_dir.mkdir(parents=True, exist_ok=True)
    result = {}
    for name in ["train", "val", "test"]:
        dst = tokens_dir / f"{name}.bin"
        n_stories, n_tokens = tokenize_split(sp, splits_dir / f"{name}.jsonl", dst, sep_ids)
        result[name] = {"stories": n_stories, "tokens": n_tokens, "sha256": sha256_file(dst)}
        print(f"  {name:<5}: {n_tokens / 1e6:9.2f} milyon token ({n_tokens / n_stories:.0f} / hikâye)")

    # Kontrol: test metnini tek parça tokenize etmek aynı sonucu vermeli.
    whole = [sp.bos_id()] + sp.encode((splits_dir / "test.txt").read_text(encoding="utf-8"))
    ours = np.fromfile(tokens_dir / "test.bin", dtype=np.uint16).tolist()
    if whole != ours:
        raise SystemExit("HATA: parça parça tokenize etmek tek parça tokenize etmekle aynı değil.")
    print("Kontrol: test.bin, test.txt'nin tek parça tokenize edilmiş hâliyle aynı.")

    target = 100e6
    print(f"Eğitim ayrımında {result['train']['tokens'] / 1e6:.0f} milyon token var "
          f"(öneri hedefi T = {target / 1e6:.0f} milyon; tekrar gerekmeden yeterli mi: "
          f"{'evet' if result['train']['tokens'] >= target else 'HAYIR'}).")

    record_manifest(
        cfg,
        "tokens",
        {"tokenizer_sha256": sha256_file(model_file), "separator_ids": sep_ids, "dtype": "uint16", "splits": result},
        args.overwrite_manifest,
    )


if __name__ == "__main__":
    main()
