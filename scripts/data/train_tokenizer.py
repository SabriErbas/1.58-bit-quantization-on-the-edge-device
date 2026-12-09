"""2. adım: SentencePiece tokenizer'ını ayrı "tokenizer" dilimiyle eğitir.

Dilim 1. adımda karıştırılmış örnekten alınır (split.tokenizer_docs belge) ve
model eğitimine, val'e ya da teste girmez.
Tokenizer bir kez eğitilir ve git'e eklenir; herkes aynı dosyayı kullanır.
Dosya zaten varsa yeniden eğitilmez (--force ile zorlanabilir).

Ayarların nedenleri:
  bpe                         Llama'nın da kullandığı alt kelime yöntemi
  byte_fallback               sözlükte olmayan karakter UTF-8 baytlarına bölünür, <unk> oluşmaz
  identity, boşluklar korunur metin hiç değiştirilmez; decode(encode(x)) == x
  add_dummy_prefix=False      metnin başına boşluk eklenmez; böylece belgeleri tek tek
                              tokenize edip birleştirmek, birleşik metni tokenize etmekle
                              aynı sonucu verir (llama.cpp ile birebir eşleşme için gerekli)
  split_digits                sayılar rakam rakam bölünür
  unk=0, bos=1, eos=2         Llama/llama.cpp ile aynı özel token numaraları

Tokenizer'ın yanına tokenizer_config.json da yazılır. llama.cpp'nin dönüştürücüsü
"başa boşluk ekleme" ayarını yalnızca bu dosyadan okur; dosya olmazsa llama.cpp
metnin başına boşluk ekler ve token'lar bizimkilerden farklı çıkar. Bu yüzden her
model dışa aktarılırken tokenizer.model ile birlikte bu dosya da kopyalanmalıdır.

Kullanım:  python scripts/data/train_tokenizer.py [--force] [--overwrite-manifest]
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import tempfile
from typing import Any

import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2

from common import ROOT, load_config, path, read_jsonl, record_manifest, sha256_file

SP_OPTIONS: dict[str, Any] = dict(
    byte_fallback=True,
    split_digits=True,
    normalization_rule_name="identity",
    remove_extra_whitespaces=False,
    add_dummy_prefix=False,
    allow_whitespace_only_pieces=True,
    unk_id=0,
    bos_id=1,
    eos_id=2,
    pad_id=-1,
)

# llama.cpp'ye aktarımda kullanılan ayarlar (convert_hf_to_gguf.py bu dosyayı okur).
HF_TOKENIZER_CONFIG = {
    "add_prefix_space": False,  # SP_OPTIONS'taki add_dummy_prefix=False ile aynı anlamda
    "add_bos_token": True,      # her metnin başına BOS
    "add_eos_token": False,     # sona EOS eklenmez (llama-perplexity bunu şart koşar)
}


def remove_machine_details(model_file) -> None:
    """SentencePiece eğitim dosyasının yolunu ve iş parçacığı sayısını modele de yazar.
    Bunlar token'ları etkilemez ama dosyanın özetini makineden makineye değiştirir;
    sabit değerlerle değiştiriyoruz ki aynı tokenizer her yerde aynı özeti versin."""
    m = sentencepiece_model_pb2.ModelProto()  # type: ignore[attr-defined]
    m.ParseFromString(model_file.read_bytes())
    m.trainer_spec.input[:] = ["train_sample.txt"]
    m.trainer_spec.model_prefix = model_file.stem
    m.trainer_spec.num_threads = 1
    model_file.write_bytes(m.SerializeToString())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="tokenizer varsa da yeniden eğit")
    ap.add_argument("--overwrite-manifest", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    tk = cfg["tokenizer"]
    splits_dir, tok_dir = path(cfg, "splits_dir"), path(cfg, "tokenizer_dir")
    prefix = tok_dir / f"{cfg['dataset']['name']}_{tk['model_type']}{tk['vocab_size']}"
    model_file = prefix.with_suffix(".model")

    if model_file.exists() and not args.force:
        print(f"Tokenizer zaten var, yeniden eğitilmiyor: {model_file.relative_to(ROOT)}")
    else:
        tok_dir.mkdir(parents=True, exist_ok=True)
        docs = list(read_jsonl(splits_dir / "tokenizer.jsonl"))
        if len(docs) != cfg["split"]["tokenizer_docs"]:
            raise SystemExit(f"tokenizer.jsonl'da {len(docs)} belge var, beklenen {cfg['split']['tokenizer_docs']}")
        print(f"{len(docs):,} belgelik tokenizer dilimiyle eğitiliyor (sözlük: {tk['vocab_size']})...")
        # SentencePiece her satırı ayrı bir cümle olarak okur; belgelerin içindeki
        # satır sonları da onları paragraflara böler. Satır sonu karakteri bu yüzden
        # sözlüğe girmez ve bayt token'ı (<0x0A>) olarak gösterilir.
        with tempfile.TemporaryDirectory() as tmp:
            sample_file = os.path.join(tmp, "train_sample.txt")
            with open(sample_file, "w", encoding="utf-8") as f:
                for s in docs:
                    f.write(s + "\n")
            spm.SentencePieceTrainer.train(
                input=sample_file,
                model_prefix=str(prefix),
                vocab_size=tk["vocab_size"],
                model_type=tk["model_type"],
                character_coverage=tk["character_coverage"],
                max_sentence_length=1 << 16,  # varsayılan 4192 bayt; daha uzun paragraflar sessizce atılır
                input_sentence_size=0,  # örneklemeden hepsini kullan
                num_threads=os.cpu_count(),
                minloglevel=2,
                **SP_OPTIONS,
            )
        remove_machine_details(model_file)

    hf_config_file = tok_dir / "tokenizer_config.json"
    hf_config_file.write_text(json.dumps(HF_TOKENIZER_CONFIG, indent=2) + "\n")

    # Doğrulama ayrımında kısa bir kalite raporu.
    sp = spm.SentencePieceProcessor(model_file=str(model_file))
    sample = list(itertools.islice(read_jsonl(splits_dir / "val.jsonl"), 2000))
    encoded = sp.encode(sample)
    n_tok = sum(map(len, encoded))
    n_byte = sum(sp.is_byte(i) for ids in encoded for i in ids)
    roundtrip_ok = all(sp.decode(ids) == s for ids, s in zip(encoded, sample))
    print(f"Val örneği ({len(sample):,} belge):")
    print(f"  belge başına ortalama token : {n_tok / len(sample):.1f}")
    print(f"  token başına ortalama karakter: {sum(map(len, sample)) / n_tok:.2f}")
    print(f"  bayt token oranı             : %{100 * n_byte / n_tok:.3f}")
    print(f"  decode(encode(x)) == x       : {'evet' if roundtrip_ok else 'HAYIR'}")
    if not roundtrip_ok:
        raise SystemExit("Tokenizer metni birebir geri üretemiyor; ayarları kontrol et.")

    record_manifest(
        cfg,
        "tokenizer",
        {
            "file": str(model_file.relative_to(ROOT)),
            "sha256": sha256_file(model_file),
            "vocab_size": sp.vocab_size(),
            "model_type": tk["model_type"],
            "train_split": "tokenizer",
            "train_docs": cfg["split"]["tokenizer_docs"],
            "character_coverage": tk["character_coverage"],
            "options": SP_OPTIONS,
            "hf_tokenizer_config": HF_TOKENIZER_CONFIG,
            "sentencepiece_version": spm.__version__,
        },
        args.overwrite_manifest,
    )


if __name__ == "__main__":
    main()
