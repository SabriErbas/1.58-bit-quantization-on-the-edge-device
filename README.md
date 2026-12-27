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
python scripts/pipeline.py q4 --root ~/kol-q4 --dry-run       # bir kolun bütün akışı (Colab defteriyle aynı)
python scripts/eval_benchmarks.py --all --only-missing        # Paket B + SciQ GPU benchmark (GGUF -> GPU)
python scripts/collect_runs.py                                # results/runs.csv özet tablosu
python scripts/plots/make_plots.py                            # 6 tez grafiği (results/figures/01-06)
python -m pytest tests                                        # 88 birim testi
```

| Yer | Git'e girer mi | İçerik |
|---|---|---|
| `src/bitirme/` | **evet** | `model.py` (Llama kurma, HF kaydı), `data.py` (veri yükleyici), `train.py` (eğitim döngüsü), `eval.py` (perplexity, val loss), `quant.py` (ternary ve Q4_K QAT + `q8_k`/`q8_0` aktivasyon kancaları), `pipeline.py` (tarama → tam eğitim → QAT → PPL akışı; Colab defteri bunu çağırır), `gguf_load.py` (GGUF → PyTorch kayıpsız yükleyici), `benchmarks.py` (Paket B + SciQ görevleri) |
| `configs/models/`, `configs/runs/` | **evet** | model boyutları ve koşu ayarları (bütün sayılar token cinsinden) |
| `results/logs/<run_id>.jsonl` | **evet** | eğitim logu (adım, token, loss, val loss, LR, süre, bellek) |
| `results/ppl/*.json` | **evet** | PyTorch, aktivasyonlu PyTorch ve `llama.cpp` perplexity sonuçları |
| `results/benchmarks/` | **evet** | Paket B + SciQ sonuç JSON'ları ve `summary.csv` (24 model) |
| `results/device/raspi-a/` | **evet** | Raspberry Pi 3 B+ `llama-bench` hız, tepe RAM ve termal kayıtları (`scripts/bench_device.sh`) |
| `results/runs.csv`, `results/figures/` | **evet** | 2 tohumlu toplu sonuç tablosu ve 6 tez grafiği |
| `runs/<run_id>/` | hayır | kontrol noktaları (`latest.pt`, `ckpt_0.90.pt`, `final.pt`), `hf/`, GGUF |

- **Perplexity pencerelemesi** iki tarafta aynıdır: test token'ları 512'lik örtüşmeyen
  parçalara bölünür, her parçanın ilk token'ı BOS yapılır, yalnız son 255 token puanlanır
  (ayrıntı: `src/bitirme/eval.py`). Hızlı deneme için iki betikte de `--chunks N`.
- **Kontrol noktası** model + optimizer + adım + veri yükleyici + RNG durumunu içerir;
  devam ettirilen koşu kesintisiz koşuyla aynı eğriyi verir (`tests/test_train.py`).
- **Aktarım sınaması:** `python scripts/export/check_tq_roundtrip.py` üç değerli ağırlıkların
  TQ2_0/TQ1_0'a kayıpsız gittiğini ve hiçbir tensörün başka tipe düşmediğini doğrular.
- **`torch.compile` ternary ölçek kuralı (D-23):** `ternary_quantize()` içinde tamsayı eşik bölmesi
  FP32 ölçekle (`g_div`, derlenmiş eğitimle birebir uyumlu), çıkış çarpması ise FP16 ölçekle (`g_out`,
  `TQ2_0` için bit-bazında kayıpsız) yapılır; böylece eager `save_hf()` sırasında eşik kayıp ağırlık
  ters dönmesi yaşanmaz (`tests/test_quant.py`).

## Google Colab ile eğitim

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SabriErbas/1.58-bit-quantization-on-the-edge-device/blob/main/colab_train.ipynb)

[`colab_train.ipynb`](colab_train.ipynb) ince bir defterdir: kodu bu repodan çeker, akışın bütün
kararları [`src/bitirme/pipeline.py`](src/bitirme/pipeline.py)'dedir. Bu yüzden akıştaki bir
değişiklik **main'e pushlanmadan** Colab'a yansımaz. 1. hücrede tek kol (`f16`/`q8`/`q4`/`tq2`/`p65-f16`)
ya da `KOSU_LISTESI` ile seri kuyruk (ör. `"p65-f16:1, f16:2, q8:2, tq2:2, p65-f16:2"`) seçilip *Runtime → Run all* denir:

1. **LR taraması:** tam koşunun %10'u (512 adım, warmup 26, aynı WSD oranları, 64 adımda bir val);
   ayar şablondan türetilir (`configs/runs/iso-<kol>.yaml`) ve repodaki `p01-*`/`p02-*` dosyalarıyla
   birebir aynıdır (`tests/test_pipeline.py`). Yalnız tohum 1'de koşar; tohum 2+ onun sonucunu kullanır.
2. **Uç kontrolü:** yalnız biten koşular sıralanır, en düşük son val kazanır. Kazanan ızgaranın
   ucundaysa akış durur ve eklenecek LR'yi önerir (×1/1,6 ya da ×1,6, ör. 5e-4 → 3e-4). Önerilen
   değer `EK_LR`'ye yazılıp hücreler yeniden çalıştırılır; biten koşular atlanır.
3. **Tam eğitim:** kazanan iki yandan sarılıysa o LR ile 5120 adım: `iso-<kol>-lr<X>` (tohum 2+:
   `-s<n>`). Eski adla bitmiş ve LR'si aynı koşu (ör. `iso-q8`) tanınır, yeniden eğitilmez.
4. **Q4_K QAT dalı (q4):** tam koşunun `ckpt_0.90.pt` kaydından (4608. adım) son 512 adım,
   `iso-q4k-lr<X>`. Doğrusal katmanlar ve bağlı embedding/lm_head Q4_K (STE), aktivasyon
   kuantizasyonu yok, LR ve program kaynaktan (`check_branch`). Logda ilk adımdan önce bir
   `branch_start` val kaydı olur (eğitimsiz Q4_K kaybı); dalda val 64 adımda bir.
5. **PyTorch test perplexity:** `ppl/<run_id>_test_pt.json`.

- **Drive düzeni** (`DRIVE_ROOT`, varsayılan `MyDrive/bitirme`): `runs/` (kontrol noktaları, `hf/`),
  `logs/`, `configs/` (akışın ürettiği koşu ayarları; tam ayar ve git commit logun `meta` kaydında da
  var), `ppl/`, `paket/` (6. hücrenin zip'i: log + ppl + config, isteğe bağlı `hf/`). Paket yerelde
  `results/` ve `configs/runs/` altına dağıtılıp commitlenir.
- **Token dosyaları** (`train.bin`, `val.bin`, `test.bin`, ~2,7 GB) paylaşılan bir Drive klasör
  linkinden (3. hücrenin form alanı ya da Colab Secrets'ta `TOKENS_FOLDER_URL`; repo herkese açık
  olduğu için link deftere yazılmaz) ya da `MyDrive/bitirme/tokens/`'tan gelir; SHA-256'ları
  `manifests/data-fineweb.json` ile doğrulanır.
- **Kesinti:** hiçbir şey silinmez, *Run all* yeter: biten koşular (logda `end` kaydı) atlanır,
  yarım kalan `latest.pt`'den sürer. Akış, var olan bir koşunun Drive'daki ayarı şablondan farklı
  çıkarsa (micro-batch hariç) durur.
- **Micro-batch** donanım ayarıdır ve GPU'ya göre seçilir (L4: f16/q8/q4 128, tq2 64; A100/H100 iki
  katı; başka GPU'da config değeri; `MICRO_BATCH` ile elle). Bellek yetmezse yarıya inip kaldığı
  yerden sürer. Global batch hep 512 pencere × 512 token = 262.144 token/adım; `EpochWindowLoader`
  her adımda aynı pencereleri verir, kayıp adımın bütün pencerelerinin ortalamasıdır, modelde
  dropout ya da batch'e bağlı katman yoktur. Fark yalnız float toplama sırasıdır (`tests/test_train.py`).
  Devam ve `init_from` kontrolleri micro-batch'i değil global batch'i karşılaştırır.
  - *Neden:* 12 Aralık 2026'da P-01 Q8 taraması L4'te (22,5 GB) 3050 değerleriyle (16×32) koştu,
    tepe bellek 1,56 GB oldu. `iso-q8` 128×4 ile ~8 GB kullandı, 121 dakikada bitti.
- **Hızlandırmalar (matematik aynı):** model ve kayıp (FP32 çapraz entropi) birlikte derlenir,
  eğitimde KV-cache kapalıdır, kayıp GPU'da toplanır ve `.item()` yalnız log adımlarında çağrılır.
- **Önce bakmak:** `KURU_KOSU` işaretliyse hiçbir şey eğitilmez, yalnız ne yapılacağı yazılır.
  Yerelde aynı akış: `python scripts/pipeline.py q4 --root <klasör> [--dry-run | --summary]`.
