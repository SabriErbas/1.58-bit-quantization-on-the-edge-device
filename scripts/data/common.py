"""Veri betiklerinin ortak yardımcıları: ayarları okuma, dosya özeti ve manifest kaydı."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]  # depo kök klasörü
CONFIG_PATH = ROOT / "configs" / "data.yaml"


def load_config() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def path(cfg: dict, key: str) -> Path:
    """configs/data.yaml'daki göreli yolu depo köküne göre mutlak yola çevirir."""
    return ROOT / cfg["paths"][key]


def sha256_file(p: Path) -> str:
    """Dosyanın SHA-256 özeti. İki makinede aynı çıkıyorsa dosyalar bayt bayt aynıdır."""
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(p: Path):
    """Her satırı bir hikâye olan JSONL dosyasından metinleri sırayla verir."""
    with open(p, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)["text"]


def record_manifest(cfg: dict, section: str, data: dict, overwrite: bool) -> None:
    """Manifest'in bir bölümünü yazar.

    Bölüm zaten varsa yeni sonuçla karşılaştırır. Fark varsa durur: bu, veriyi
    dondurduğumuz hâlinden farklı ürettiğimiz anlamına gelir. Değişiklik bilerek
    yapıldıysa betik --overwrite-manifest ile yeniden çalıştırılır.
    """
    manifest_path = path(cfg, "manifest")
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    data = json.loads(json.dumps(data))  # JSON'a yazılıp okunmuş hâliyle karşılaştır

    old = manifest.get(section)
    if old is not None and old != data and not overwrite:
        print(f"\n!! manifest '{section}' bölümü kayıtlı değerden farklı:", file=sys.stderr)
        _print_diff(old, data, prefix=section)
        sys.exit(
            "Ürettiğin veri dondurulmuş veriyle aynı değil. Bilerek değiştirdiysen "
            "--overwrite-manifest ile yeniden çalıştır ve manifest'i commit'le."
        )

    manifest[section] = data
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    status = "doğrulandı (kayıtlı değerle aynı)" if old == data else "yazıldı"
    print(f"manifest '{section}' bölümü {status}: {manifest_path.relative_to(ROOT)}")


def _print_diff(old, new, prefix: str) -> None:
    if isinstance(old, dict) and isinstance(new, dict):
        for k in sorted(set(old) | set(new)):
            if old.get(k) != new.get(k):
                _print_diff(old.get(k), new.get(k), f"{prefix}.{k}")
    else:
        print(f"   {prefix}: kayıtlı={old!r}  yeni={new!r}", file=sys.stderr)
