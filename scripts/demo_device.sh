#!/usr/bin/env bash
# Uç cihaz demosu (G-31 / E-D): sabit bir girdiyle her modelden metin üretir, çıktıyı ve
# llama.cpp'nin ölçtüğü hızı kaydeder. Tezde Bölüm 4.6'daki "modeller cihazda çalışıyor" örneği.
#
# Her model için:
#   - llama-completion (yoksa llama-cli -no-cnv) ile PROMPT'tan GEN_N token üretim
#   - aynı tohum ve örnekleme ayarları -> tekrar çalıştırınca aynı metin
#   - üretilen metin, komut, sürüm ve hız satırları results/device/<cihaz>/demo/<model>.txt
#   - özet: results/device/<cihaz>/demo/summary.csv (model, üretim token/s, prompt token/s)
#
# Kullanım (Pi üzerinde):
#   bash scripts/demo_device.sh /home/raspi-a/models/iso-tq2-tq2_0.gguf
#   bash scripts/demo_device.sh /home/raspi-a/models/*.gguf            # nitel karşılaştırma
#   PROMPT="The water cycle is" GEN_N=96 bash scripts/demo_device.sh model.gguf
# Ekran kaydı için: önce bu betik (kayıtlar), sonra kayıt alırken tek model, aynı ayarlarla.

set -euo pipefail

if [ "$#" -lt 1 ]; then
    echo "Kullanım: bash scripts/demo_device.sh <model1.gguf> [model2.gguf ...]" >&2
    exit 1
fi

LLAMA_BIN="${LLAMA_BIN:-}"
if [ -z "$LLAMA_BIN" ]; then
    for cand in "$HOME/llama.cpp-b12004/build/bin" "$HOME/llama.cpp/build/bin" \
                "$(cd "$(dirname "$0")/.." && pwd)/third_party/llama.cpp/build/bin"; do
        if [ -x "$cand/llama-completion" ] || [ -x "$cand/llama-cli" ]; then LLAMA_BIN="$cand"; break; fi
    done
fi
[ -n "$LLAMA_BIN" ] || { echo "HATA: llama.cpp bulunamadı (LLAMA_BIN ayarla)" >&2; exit 1; }
if [ -x "$LLAMA_BIN/llama-completion" ]; then
    GEN=("$LLAMA_BIN/llama-completion" -no-cnv)
else
    GEN=("$LLAMA_BIN/llama-cli" -no-cnv)
fi

PROMPT="${PROMPT:-Photosynthesis is the process by which plants}"
GEN_N="${GEN_N:-128}"
THREADS="${THREADS:-4}"
SEED="${SEED:-1234}"
TEMP="${TEMP:-0.7}"
TOP_K="${TOP_K:-40}"
TOP_P="${TOP_P:-0.9}"
REPEAT_PENALTY="${REPEAT_PENALTY:-1.1}"
HOST="$(hostname)"
OUT_DIR="${OUT_DIR:-results/device/${HOST}/demo}"
mkdir -p "$OUT_DIR"
SUMMARY="$OUT_DIR/summary.csv"
[ -f "$SUMMARY" ] || echo "model,bytes,threads,gen_n,prompt_tok_per_s,gen_tok_per_s,temp_c_after,throttled_after" > "$SUMMARY"

VER="$("$LLAMA_BIN/llama-cli" --version 2>&1 | grep -m1 '^version:' || true)"
case "$VER" in *"build 12004"*) ;; *) echo "UYARI: llama.cpp sürümü b12004 değil: $VER" >&2 ;; esac

temp_c() { if [ -r /sys/class/thermal/thermal_zone0/temp ]; then awk '{printf "%.1f", $1/1000}' /sys/class/thermal/thermal_zone0/temp; else echo ""; fi; }
throttled() { command -v vcgencmd >/dev/null 2>&1 && vcgencmd get_throttled | cut -d= -f2 || echo ""; }

for MODEL in "$@"; do
    NAME="$(basename "$MODEL" .gguf)"
    OUT="$OUT_DIR/$NAME.txt"
    ERR="$(mktemp)"
    CMD=("${GEN[@]}" -m "$MODEL" -p "$PROMPT" -n "$GEN_N" -t "$THREADS" --seed "$SEED"
         --temp "$TEMP" --top-k "$TOP_K" --top-p "$TOP_P" --repeat-penalty "$REPEAT_PENALTY"
         -c 512 --no-warmup)
    echo "== $NAME"
    TEXT="$("${CMD[@]}" 2>"$ERR" </dev/null)"
    PP="$(grep -m1 'prompt eval time' "$ERR" | sed -E 's/.*, *([0-9.]+) tokens per second.*/\1/' || true)"
    TG="$(grep -v 'prompt eval time' "$ERR" | grep -m1 'eval time' | sed -E 's/.*, *([0-9.]+) tokens per second.*/\1/' || true)"
    {
        echo "# model      : $MODEL ($(stat -c %s "$MODEL") bayt)"
        echo "# cihaz      : $HOST, $(uname -m), $(grep -m1 PRETTY_NAME /etc/os-release | cut -d= -f2)"
        echo "# llama.cpp  : $VER"
        echo "# komut      : ${CMD[*]}"
        echo "# hız        : prompt ${PP:-?} token/s, üretim ${TG:-?} token/s ($THREADS iş parçacığı)"
        echo "# sıcaklık   : $(temp_c) °C, throttled=$(throttled)"
        echo
        echo "$TEXT"
        echo
        echo "# --- llama.cpp ölçüm satırları ---"
        grep -E 'load time|prompt eval time| eval time|total time' "$ERR" || true
    } > "$OUT"
    echo "$NAME,$(stat -c %s "$MODEL"),$THREADS,$GEN_N,${PP},${TG},$(temp_c),$(throttled)" >> "$SUMMARY"
    rm -f "$ERR"
    echo "   -> $OUT  (üretim ${TG:-?} token/s)"
    sleep "${PAUSE_S:-30}"   # modeller arasında kısa soğuma
done
echo "Özet: $SUMMARY"
