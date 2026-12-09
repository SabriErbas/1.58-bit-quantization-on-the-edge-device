"""4. adım: llama.cpp'nin test metnini bizimle birebir aynı token'lara böldüğünü doğrular.

Neden gerekli: Öneriye göre bütün modeller aynı test token'larıyla değerlendirilecek.
Dışa aktarılan modellerin kalitesini llama.cpp'nin perplexity aracı ölçecek; bu araç
test.txt'yi kendi tokenizer'ıyla böler. Bu betik, onun ürettiği token'ların bizim
data/fineweb/tokens/test.bin dosyamızla aynı olduğunu gösterir.

Nasıl: Tokenizer'ı yalnızca sözlük içeren küçük bir GGUF dosyasına çevirir
(convert_hf_to_gguf.py --vocab-only), llama-tokenize ile test.txt'yi böler ve
sonucu test.bin ile karşılaştırır.

Önemli: llama-perplexity çalıştırılırken her zaman --no-escape verilmeli; yoksa
metindeki ters bölü dizileri (ör. \\n yazısı) değiştirilir ve token'lar farklılaşır.

Kullanım (önce: source env.fish veya source env.sh):
    python scripts/data/check_llamacpp_tokens.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import sentencepiece as spm
from transformers import LlamaConfig

from common import ROOT, load_config, path

LLAMA_DIR = Path(os.environ.get("LLAMA_CPP_DIR", ROOT / "third_party" / "llama.cpp"))


def main() -> None:
    cfg = load_config()
    tk = cfg["tokenizer"]
    model_file = path(cfg, "tokenizer_dir") / f"{cfg['dataset']['name']}_{tk['model_type']}{tk['vocab_size']}.model"
    test_txt = path(cfg, "splits_dir") / "test.txt"
    test_bin = path(cfg, "tokens_dir") / "test.bin"
    sp = spm.SentencePieceProcessor(model_file=str(model_file))

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        hf_dir = tmp / "hf"
        # Dönüştürücü bir model klasörü bekler; mimari bilgisi için küçük bir config yeterli.
        LlamaConfig(
            architectures=["LlamaForCausalLM"], vocab_size=sp.vocab_size(), hidden_size=256, intermediate_size=768, num_hidden_layers=1,
            num_attention_heads=4, bos_token_id=sp.bos_id(), eos_token_id=sp.eos_id(),
        ).save_pretrained(hf_dir)
        # Gerçek model aktarımında da bu iki dosya birlikte kopyalanacak.
        shutil.copy(model_file, hf_dir / "tokenizer.model")
        shutil.copy(model_file.parent / "tokenizer_config.json", hf_dir / "tokenizer_config.json")

        gguf = tmp / "vocab.gguf"
        subprocess.run(
            [sys.executable, LLAMA_DIR / "convert_hf_to_gguf.py", hf_dir, "--vocab-only", "--outfile", gguf],
            check=True, capture_output=True,
        )
        out = subprocess.run(
            [LLAMA_DIR / "build" / "bin" / "llama-tokenize", "-m", gguf, "-f", test_txt,
             "--ids", "--no-escape", "--log-disable"],
            check=True, capture_output=True, text=True,
        ).stdout

    llama_ids = json.loads(out.strip().splitlines()[-1])
    our_ids = np.fromfile(test_bin, dtype=np.uint16).tolist()

    print(f"llama.cpp : {len(llama_ids):,} token, ilk token {llama_ids[0]} (BOS = {sp.bos_id()})")
    print(f"test.bin  : {len(our_ids):,} token")
    if llama_ids == our_ids:
        print("SONUÇ: birebir aynı. PyTorch ve llama.cpp aynı test token'larını görecek.")
        return

    i = next((k for k, (a, b) in enumerate(zip(llama_ids, our_ids)) if a != b), min(len(llama_ids), len(our_ids)))
    print(f"SONUÇ: FARKLI. İlk fark {i}. token'da.")
    print("  llama.cpp:", [sp.id_to_piece(t) for t in llama_ids[max(0, i - 5) : i + 5]])
    print("  test.bin :", [sp.id_to_piece(t) for t in our_ids[max(0, i - 5) : i + 5]])
    sys.exit(1)


if __name__ == "__main__":
    main()
