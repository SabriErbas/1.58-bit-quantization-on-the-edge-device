"""1. adım: FineWeb-Edu'dan sabit bir belge örneği alır, temizler ve train/val/test ayrımlarını oluşturur.

Kaynak: raw_dir altındaki sample/10BT parquet dosyaları (yoksa --download ile indirilir).
10BT'nin tamamı (9,67 milyon belge) belleğe sığmaz; hedef T = 100 milyon token için de
gerekmez. Bu yüzden bütün dosyalara eşit aralıkla dağılmış satır grupları (her biri ~1000
belge) okunur. Seçim yalnızca dosya yapısına bağlıdır, yani her makinede aynıdır.

Ayrımlar (FineWeb-Edu'nun resmî test ayrımı yok, hepsi aynı örnekten ayrılır):
  test      = örneğin karıştırılmış sırasında ilk test_docs belge (yalnızca son değerlendirmede)
  val       = sonraki val_docs belge (eğitim sırasında izleme için)
  tokenizer = sonraki tokenizer_docs belge (yalnızca tokenizer eğitimi; modele girmez)
  train     = geri kalan belgeler

Temizlik kuralları (hepsi bu kadar; başka değişiklik yapılmaz):
  - satır sonları "\\n" yapılır, baştaki ve sondaki boşluklar silinir
  - üç ve daha fazla art arda satır sonu ikiye indirilir (ayraçla karışmasın diye)
  - boş belgeler atılır
  - birebir tekrarlar çıkarılır (ayrımlar aynı havuzdan ayrıldığı için test sızıntısı olmaz)

Çıktılar:
  <splits_dir>/{train,val,test,tokenizer}.jsonl  her satır bir belge: {"text": "..."}
  <splits_dir>/test.txt                test belgeleri ayraçla birleştirilmiş tek metin (llama.cpp için)
  <manifest>                           "splits" bölümü: kaynak dosyalar, sayımlar, SHA-256 özetleri

Kullanım:  python scripts/data/prepare_splits.py [--download] [--overwrite-manifest]
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re

import pyarrow.parquet as pq

from common import ROOT, load_config, path, record_manifest, sha256_file


def clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def pick_row_groups(files, n_docs: int) -> list[tuple]:
    """Tüm satır gruplarına eşit aralıklı bakarak yaklaşık n_docs belge düşecek kadar grup seçer."""
    groups = []  # (dosya, grup numarası, satır sayısı)
    for f in files:
        md = pq.ParquetFile(f).metadata
        groups += [(f, i, md.row_group(i).num_rows) for i in range(md.num_row_groups)]
    avg = sum(g[2] for g in groups) / len(groups)
    want = min(len(groups), math.ceil(n_docs / avg))
    stride = len(groups) // want
    return groups[::stride][:want]


def read_docs(groups) -> list[str]:
    docs: list[str] = []
    cache: dict = {}
    for f, i, _ in groups:
        pf = cache.setdefault(f, pq.ParquetFile(f))
        docs += pf.read_row_group(i, columns=["text"]).column("text").to_pylist()
    return docs


def write_jsonl(p, docs: list[str]) -> None:
    with open(p, "w", encoding="utf-8") as f:
        for s in docs:
            f.write(json.dumps({"text": s}, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true", help="raw_dir'e Hugging Face'ten indir (varsayılan: yerel dosyalar)")
    ap.add_argument("--overwrite-manifest", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    ds, sp, smp = cfg["dataset"], cfg["split"], cfg["sample"]
    raw_dir, out_dir = path(cfg, "raw_dir"), path(cfg, "splits_dir")

    # 1) İndir (isteğe bağlı): yalnızca parquet dosyaları, sabit sürümden.
    if args.download:
        from huggingface_hub import snapshot_download

        print(f"İndiriliyor: {ds['repo']} @ {ds['revision'][:12]} -> {raw_dir.relative_to(ROOT)}")
        snapshot_download(
            repo_id=ds["repo"],
            repo_type="dataset",
            revision=ds["revision"],
            allow_patterns=[ds["files_glob"]],
            local_dir=raw_dir,
        )
    files = sorted(raw_dir.glob(ds["files_glob"]))
    if not files:
        raise SystemExit(f"{raw_dir} içinde parquet dosyası bulunamadı (indirmek için --download).")

    # 2) Örnek al, oku ve temizle.
    groups = pick_row_groups(files, smp["docs"])
    raw = read_docs(groups)
    print(f"{len(files)} dosyadan {len(groups)} satır grubu okundu: {len(raw):,} ham belge")
    changed = sum(clean(s) != s for s in raw)
    cleaned = [t for t in map(clean, raw) if t]
    empty = len(raw) - len(cleaned)
    del raw

    # 3) Birebir tekrarları çıkar (sırayı koruyarak).
    pool = list(dict.fromkeys(cleaned))
    duplicates = len(cleaned) - len(pool)
    del cleaned

    # 4) Sabit tohumla karıştır; test, val, tokenizer, train.
    random.Random(sp["seed"]).shuffle(pool)
    n_test, n_val, n_tok = sp["test_docs"], sp["val_docs"], sp["tokenizer_docs"]
    a, b, c = n_test, n_test + n_val, n_test + n_val + n_tok
    test, val, tok, train = pool[:a], pool[a:b], pool[b:c], pool[c:]
    del pool
    if not train:
        raise SystemExit("Eğitim ayrımı boş kaldı; sample.docs değerini büyüt.")

    # 5) Yaz.
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = {"train": train, "val": val, "test": test, "tokenizer": tok}
    for name, docs in splits.items():
        write_jsonl(out_dir / f"{name}.jsonl", docs)
    test_txt = out_dir / "test.txt"
    test_txt.write_text(cfg["separator"].join(test), encoding="utf-8")  # sonda satır sonu yok

    # 6) Özet.
    print(f"Temizlikte değişen belge: {changed:,} | boş: {empty:,} | tekrar: {duplicates:,}")
    for name, docs in splits.items():
        print(f"  {name:<9}: {len(docs):>10,} belge, ortalama {sum(map(len, docs)) / len(docs):,.0f} karakter")
    print(f"Testte ASCII dışı karakter içeren belge: {sum(not s.isascii() for s in test):,}")

    record_manifest(
        cfg,
        "splits",
        {
            "source": {
                "repo": ds["repo"],
                "revision": ds["revision"],
                "files": {str(f.relative_to(raw_dir)): sha256_file(f) for f in files},
                "row_groups": [[str(f.relative_to(raw_dir)), i] for f, i, _ in groups],
            },
            "seed": sp["seed"],
            "separator": cfg["separator"],
            "removed": {"empty": empty, "duplicates": duplicates},
            "docs_changed_by_cleaning": changed,
            "splits": {
                name: {"docs": len(docs), "sha256": sha256_file(out_dir / f"{name}.jsonl")}
                for name, docs in splits.items()
            },
            "test_txt_sha256": sha256_file(test_txt),
        },
        args.overwrite_manifest,
    )


if __name__ == "__main__":
    main()
