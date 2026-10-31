# 1.58-bit-quantization-on-the-edge-device
1.58-bit (ternary) weight quantization - graduation project

## Kurulum (CachyOS / Arch Linux)

```bash
git clone https://github.com/SabriErbas/1.58-bit-quantization-on-the-edge-device
cd 1.58-bit-quantization-on-the-edge-device
./setup.sh          # tekrar çalıştırmak güvenlidir
source env.fish     # her yeni terminalde (bash/zsh: source env.sh)
```

`env.fish` / `env.sh`, `.venv`'i etkinleştirir ve llama.cpp araçlarını
(`llama-quantize`, `llama-perplexity`, `llama-bench`, ...) PATH'e ekler;
`convert_hf_to_gguf.py` için `$LLAMA_CPP_DIR` kullanılabilir.

`setup.sh` şunları yapar: eksik sistem paketlerini pacman ile kurar, `.venv` içine
uv'nin yönettiği Python'u, PyTorch'u (GPU'ya göre otomatik seçilir) ve
`requirements.txt`'yi kurar, `versions.env`'de sabitlenen llama.cpp sürümünü
`third_party/` altına indirip CPU için derler ve son olarak
`scripts/check_env.py` ile ortamı doğrular.

- **Sürümler** `versions.env`'de sabittir (Python, PyTorch, llama.cpp). İki makinede
  aynı sonuçları almak için bu dosyayı birlikte güncelleyin.
- **PyTorch derlemesi** varsayılan olarak sürücüye göre seçilir. Eski bir NVIDIA
  kartta (GTX 10xx ve öncesi) GPU testi başarısız olursa: `TORCH_BACKEND=cu126 ./setup.sh`
- **Python paketi eklemek:** `requirements.in`'e yazın, sonra
  `uv pip compile requirements.in --python-version 3.12 -o requirements.txt`
  ve `./setup.sh`.
- **Ortam raporu** `env_reports/<makine>.txt` dosyasına yazılır; tezdeki
  yazılım/donanım sürüm bilgileri buradan alınabilir.

## Veri ve tokenizer

Ayarlar `configs/data.yaml`'dadır. Dört adım sırayla çalıştırılır:

```bash
python scripts/data/prepare_splits.py      # 1. indir, temizle, train/val/test ayrımları
python scripts/data/train_tokenizer.py     # 2. SentencePiece tokenizer (yalnızca train)
python scripts/data/tokenize_splits.py     # 3. ayrımları token dizilerine çevir
python scripts/data/check_llamacpp_tokens.py  # 4. llama.cpp aynı test token'larını üretiyor mu
```

| Çıktı | Git'e girer mi | İçerik |
|---|---|---|
| `data/splits/*.jsonl`, `test.txt` | hayır | temizlenmiş hikâyeler |
| `data/tokens/*.bin` | hayır | uint16 token dizileri |
| `tokenizer/` | **evet** | tokenizer modeli ve llama.cpp ayarı |
| `manifests/data.json` | **evet** | sayımlar ve SHA-256 özetleri |

- **İlk kez üreten kişi** dört adımı çalıştırır, `tokenizer/` ve `manifests/` klasörlerini commit'ler.
- **Diğer kişi** `git pull` yapıp aynı dört komutu çalıştırır. Tokenizer yeniden eğitilmez;
  betikler ürettiklerini manifest'le karşılaştırır ve "doğrulandı" yazar. Fark çıkarsa durur.
- **llama.cpp ile perplexity ölçerken** her zaman `--no-escape` kullanılır; aksi hâlde
  metindeki ters bölü dizileri değiştirilir ve test token'ları farklılaşır.
- **Model dışa aktarılırken** `tokenizer/` içindeki `tokenizer.model` ve
  `tokenizer_config.json` birlikte kopyalanır; ikincisi olmazsa llama.cpp metnin başına boşluk ekler.
