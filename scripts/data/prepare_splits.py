"""1. adım: TinyStories'i indirir, temizler ve train/val/test ayrımlarını oluşturur.

Ayrımlar:
  test  = resmî doğrulama ayrımı (hiç dokunulmaz, yalnızca son değerlendirmede kullanılır)
  val   = eğitim verisinden rastgele ayrılan hikâyeler (eğitim sırasında izleme için)
  train = geri kalan eğitim hikâyeleri (karıştırılmış sırada)

Temizlik kuralları (hepsi bu kadar; başka değişiklik yapılmaz):
  - satır sonları "\\n" yapılır, baştaki ve sondaki boşluklar silinir
  - üç ve daha fazla art arda satır sonu ikiye indirilir (ayraçla karışmasın diye)
  - boş hikâyeler atılır
  - eğitim verisindeki birebir tekrarlar ve test kümesinde de bulunan hikâyeler
    eğitim/val'den çıkarılır (test sızıntısı olmasın diye)

Çıktılar:
  data/splits/{train,val,test}.jsonl  her satır bir hikâye: {"text": "..."}
  data/splits/test.txt                test hikâyeleri ayraçla birleştirilmiş tek metin (llama.cpp için)
  manifests/data.json                 "splits" bölümü: kaynak dosyalar, sayımlar, SHA-256 özetleri

Kullanım:  python scripts/data/prepare_splits.py [--skip-download] [--overwrite-manifest]
"""

from __future__ import annotations

import argparse
import json
import random
import re

import pyarrow.parquet as pq

from common import ROOT, load_config, path, record_manifest, sha256_file


def clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def read_stories(files) -> list[str]:
    stories: list[str] = []
    for f in files:
        stories += pq.read_table(f, columns=["text"]).column("text").to_pylist()
    return stories


def write_jsonl(p, stories: list[str]) -> None:
    with open(p, "w", encoding="utf-8") as f:
        for s in stories:
            f.write(json.dumps({"text": s}, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-download", action="store_true", help="data/raw'daki dosyaları kullan, indirme")
    ap.add_argument("--overwrite-manifest", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    ds, sp = cfg["dataset"], cfg["split"]
    raw_dir, out_dir = path(cfg, "raw_dir"), path(cfg, "splits_dir")

    # 1) İndir: yalnızca parquet dosyaları, sabit sürümden.
    if not args.skip_download:
        from huggingface_hub import snapshot_download

        print(f"İndiriliyor: {ds['repo']} @ {ds['revision'][:12]} -> {raw_dir.relative_to(ROOT)}")
        snapshot_download(
            repo_id=ds["repo"],
            repo_type="dataset",
            revision=ds["revision"],
            allow_patterns=[ds["train_glob"], ds["test_glob"]],
            local_dir=raw_dir,
        )
    train_files = sorted(raw_dir.glob(ds["train_glob"]))
    test_files = sorted(raw_dir.glob(ds["test_glob"]))
    if not train_files or not test_files:
        raise SystemExit(f"{raw_dir} içinde parquet dosyası bulunamadı.")

    # 2) Oku ve temizle.
    raw_train, raw_test = read_stories(train_files), read_stories(test_files)
    print(f"Ham hikâye sayısı: eğitim {len(raw_train):,}, test {len(raw_test):,}")

    changed = sum(clean(s) != s for s in raw_train) + sum(clean(s) != s for s in raw_test)
    train_all = [t for t in map(clean, raw_train) if t]
    test = [t for t in map(clean, raw_test) if t]
    empty = (len(raw_train) - len(train_all)) + (len(raw_test) - len(test))
    del raw_train, raw_test

    # 3) Eğitim havuzu: birebir tekrarları ve testte de geçen hikâyeleri çıkar.
    unique_train = list(dict.fromkeys(train_all))  # sırayı koruyarak tekrarları atar
    duplicates = len(train_all) - len(unique_train)
    test_set = set(test)
    pool = [t for t in unique_train if t not in test_set]
    overlap = len(unique_train) - len(pool)
    del train_all, unique_train

    # 4) Sabit tohumla karıştır; ilk val_stories hikâye val, kalanı train.
    random.Random(sp["seed"]).shuffle(pool)
    val, train = pool[: sp["val_stories"]], pool[sp["val_stories"] :]

    # 5) Yaz.
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = {"train": train, "val": val, "test": test}
    for name, stories in splits.items():
        write_jsonl(out_dir / f"{name}.jsonl", stories)
    test_txt = out_dir / "test.txt"
    test_txt.write_text(cfg["separator"].join(test), encoding="utf-8")  # sonda satır sonu yok

    # 6) Özet.
    print(f"Temizlikte değişen hikâye: {changed:,} | boş: {empty:,}")
    print(f"Eğitimden çıkarılan: tekrar {duplicates:,}, testle çakışan {overlap:,}")
    for name, stories in splits.items():
        print(f"  {name:<5}: {len(stories):>10,} hikâye, ortalama {sum(map(len, stories)) / len(stories):,.0f} karakter")
    non_ascii = sum(not s.isascii() for s in test)
    print(f"Testte ASCII dışı karakter içeren hikâye: {non_ascii:,}")

    record_manifest(
        cfg,
        "splits",
        {
            "source": {
                "repo": ds["repo"],
                "revision": ds["revision"],
                "files": {str(f.relative_to(raw_dir)): sha256_file(f) for f in train_files + test_files},
            },
            "seed": sp["seed"],
            "separator": cfg["separator"],
            "removed": {"empty": empty, "train_duplicates": duplicates, "train_test_overlap": overlap},
            "stories_changed_by_cleaning": changed,
            "splits": {
                name: {"stories": len(stories), "sha256": sha256_file(out_dir / f"{name}.jsonl")}
                for name, stories in splits.items()
            },
            "test_txt_sha256": sha256_file(test_txt),
        },
        args.overwrite_manifest,
    )


if __name__ == "__main__":
    main()
