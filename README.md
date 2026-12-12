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

Veri kümesi FineWeb-Edu (`sample/10BT`); ham parquet dosyaları `data/raw/fineweb-edu-10BT/`
altında durur (git'e girmez, yoksa `prepare_splits.py --download`). 10BT'nin tamamı kullanılmaz:
bütün dosyalara eşit aralıkla dağılmış sabit bir belge örneği alınır.

Ayarlar `configs/data.yaml`'dadır. Dört adım sırayla çalıştırılır:

```bash
python scripts/data/prepare_splits.py      # 1. FineWeb-Edu'dan örnek al, temizle, train/val/test ayrımları
python scripts/data/train_tokenizer.py     # 2. SentencePiece tokenizer (yalnızca train)
python scripts/data/tokenize_splits.py     # 3. ayrımları token dizilerine çevir
python scripts/data/check_llamacpp_tokens.py  # 4. llama.cpp aynı test token'larını üretiyor mu
```

| Çıktı | Git'e girer mi | İçerik |
|---|---|---|
| `data/fineweb/splits/*.jsonl`, `test.txt` | hayır | temizlenmiş belgeler |
| `data/fineweb/tokens/*.bin` | hayır | uint16 token dizileri |
| `tokenizer/` | **evet** | tokenizer modeli ve llama.cpp ayarı |
| `manifests/data-fineweb.json` | **evet** | sayımlar ve SHA-256 özetleri |

- **İlk kez üreten kişi** dört adımı çalıştırır, `tokenizer/` ve `manifests/` klasörlerini commit'ler.
- **Diğer kişi** `git pull` yapıp aynı dört komutu çalıştırır. Tokenizer yeniden eğitilmez;
  betikler ürettiklerini manifest'le karşılaştırır ve "doğrulandı" yazar. Fark çıkarsa durur.
- **llama.cpp ile perplexity ölçerken** her zaman `--no-escape` kullanılır; aksi hâlde
  metindeki ters bölü dizileri değiştirilir ve test token'ları farklılaşır.
- **Model dışa aktarılırken** `tokenizer/` içindeki `tokenizer.model` ve
  `tokenizer_config.json` birlikte kopyalanır; ikincisi olmazsa llama.cpp metnin başına boşluk ekler.

## Eğitim ve değerlendirme

```bash
python scripts/train.py configs/runs/fp-ref.yaml              # eğit (kesilirse aynı komutla devam eder)
python scripts/export_gguf.py runs/fp-ref                     # -> runs/fp-ref/fp-ref-f16.gguf
python scripts/eval_ppl.py runs/fp-ref/hf                     # PyTorch perplexity
python scripts/llama_ppl.py runs/fp-ref/fp-ref-f16.gguf \
    --compare results/ppl/fp-ref_test_pt.json                 # llama.cpp perplexity + fark
python -m pytest tests                                        # birim testleri
```

| Yer | Git'e girer mi | İçerik |
|---|---|---|
| `src/bitirme/` | **evet** | `model.py` (Llama kurma, HF kaydı), `data.py` (veri yükleyici), `train.py` (eğitim döngüsü), `eval.py` (perplexity, val loss) |
| `configs/models/`, `configs/runs/` | **evet** | model boyutları ve koşu ayarları (bütün sayılar token cinsinden) |
| `results/logs/<run_id>.jsonl` | **evet** | eğitim logu (adım, token, loss, val loss, LR, süre, bellek) |
| `results/ppl/*.json` | **evet** | perplexity sonuçları |
| `runs/<run_id>/` | hayır | kontrol noktaları (`latest.pt`, `ckpt_0.90.pt`, `final.pt`), `hf/`, GGUF |

- **Perplexity pencerelemesi** iki tarafta aynıdır: test token'ları 512'lik örtüşmeyen
  parçalara bölünür, her parçanın ilk token'ı BOS yapılır, yalnız son 255 token puanlanır
  (ayrıntı: `src/bitirme/eval.py`). Hızlı deneme için iki betikte de `--chunks N`.
- **Kontrol noktası** model + optimizer + adım + veri yükleyici + RNG durumunu içerir;
  devam ettirilen koşu kesintisiz koşuyla aynı eğriyi verir (`tests/test_train.py`).
- **Aktarım sınaması:** `python scripts/export/check_tq_roundtrip.py` üç değerli ağırlıkların
  TQ2_0/TQ1_0'a kayıpsız gittiğini ve hiçbir tensörün başka tipe düşmediğini doğrular.

## Google Colab ile eğitim

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SabriErbas/1.58-bit-quantization-on-the-edge-device/blob/main/colab_train.ipynb)

1. **Tek seferlik veri yükleme:** Yerel `data/fineweb/tokens/` klasöründeki 3 dosyayı
   (`train.bin`, `val.bin`, `test.bin`, toplam ~2,7 GB) Google Drive'da `MyDrive/bitirme/tokens/`
   altına yükleyin (`data/raw` ve `splits` gerekmez).
2. **Defteri açıp çalıştırın:** [`colab_train.ipynb`](colab_train.ipynb) defterinde
   **L4** veya **A100** GPU seçin (`bf16` desteği için), üstteki formdan koşu YAML'ını seçin ve
   hücreleri sırayla çalıştırın.
3. **Kesintiden devam ve sonuçlar:** Kontrol noktaları (`runs/<run_id>/`) ve loglar
   (`logs/<run_id>.jsonl`) doğrudan Google Drive'a yazılır. Oturum koparsa 4. hücreyi tekrar
   çalıştırmak `latest.pt`'den birebir kaldığı yerden devam eder. Eğitim bitince logu
   `results/logs/` altına, `hf/` klasörünü yerele alıp `export_gguf.py` ve `llama_ppl.py`
   çalıştırılabilir.
