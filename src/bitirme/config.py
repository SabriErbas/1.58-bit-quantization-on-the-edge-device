"""Ayar dosyalarını okuma ve depo içindeki yolları çözme."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]  # depo kök klasörü
DATA_CONFIG = ROOT / "configs" / "data.yaml"


def load_yaml(p: str | Path) -> dict:
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(p: str | Path) -> Path:
    """Göreli yolu depo köküne göre çözer; mutlak yolu olduğu gibi bırakır."""
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def data_paths() -> dict[str, Path]:
    """configs/data.yaml'a göre token dosyaları, test metni ve tokenizer yolları.

    Tokenizer dosya adı veri betikleriyle aynı kuralla kurulur:
    tokenizer/<dataset.name>_<model_type><vocab_size>.model
    """
    cfg = load_yaml(DATA_CONFIG)
    tk, paths = cfg["tokenizer"], cfg["paths"]
    tokens = resolve(paths["tokens_dir"])
    tok_dir = resolve(paths["tokenizer_dir"])
    return {
        "train_bin": tokens / "train.bin",
        "val_bin": tokens / "val.bin",
        "test_bin": tokens / "test.bin",
        "test_txt": resolve(paths["splits_dir"]) / "test.txt",
        "tokenizer_model": tok_dir / f"{cfg['dataset']['name']}_{tk['model_type']}{tk['vocab_size']}.model",
        "tokenizer_config": tok_dir / "tokenizer_config.json",
    }
