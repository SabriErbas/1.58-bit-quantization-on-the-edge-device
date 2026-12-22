#!/usr/bin/env bash
# Raspberry Pi 3 / uç cihaz ölçüm betiği (PLAN G-28, Öneri §4.2, Denetim E7).
#
# Her GGUF modeli için:
#   1. llama.cpp sürümünü (build 12004, R-13), OS/CPU/RAM/derleyici bilgisini kaydeder.
#   2. Ölçüm öncesi ve sonrası sıcaklık + vcgencmd get_throttled (sudo varsa) kaydeder.
#   3. llama-bench -p 32 -n 256 -t 1,4 -r 5 -o jsonl ile ham örnekleri ve medyanı alır.
#   4. /usr/bin/time -v ile tepe RAM (Maximum resident set size) ölçer (t=4, pp32 + tg256).
#   5. Çıktıları results/device/<cihaz>/<model_adı>/ altına yazar + özet CSV satırı basar.
#
# Kullanım (Pi üzerinde):
#   bash scripts/bench_device.sh /home/dietpi/models/iso-tq2-tq2_0.gguf
#   LLAMA_BIN=/home/dietpi/llama.cpp-b12004/build/bin bash scripts/bench_device.sh model.gguf
#   LOAD_MODE=none bash scripts/bench_device.sh model.gguf   # mmap kapatmak için (K-07)

set -euo pipefail

MODEL="${1:?GGUF dosya yolu ver: bash scripts/bench_device.sh <model.gguf>}"
[ -f "$MODEL" ] || { echo "HATA: dosya yok: $MODEL" >&2; exit 1; }

LLAMA_BIN="${LLAMA_BIN:-$(dirname "$(command -v llama-bench 2>/dev/null || echo /home/dietpi/llama.cpp-b12004/build/bin/llama-bench)")}"
BENCH="$LLAMA_BIN/llama-bench"
CLI="$LLAMA_BIN/llama-cli"
[ -x "$BENCH" ] || { echo "HATA: llama-bench bulunamadı: $BENCH (LLAMA_BIN ayarla)" >&2; exit 1; }

HOST="$(hostname)"
NAME="$(basename "$MODEL" .gguf)"
OUT_DIR="${OUT_DIR:-results/device/${HOST}/${NAME}}"
REPS="${REPS:-5}"
THREADS="${THREADS:-1,4}"
PROMPT_N="${PROMPT_N:-32}"
GEN_N="${GEN_N:-256}"
MMAP_ARG=()
if [ "${LOAD_MODE:-auto}" = "none" ]; then
    MMAP_ARG=(-mmp 0)
fi

mkdir -p "$OUT_DIR"

# 1) Sürüm ve donanım kontrolü (R-13)
{
    echo "date_utc: $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
    echo "host: $HOST"
    echo "arch: $(uname -m)"
    echo "kernel: $(uname -a)"
    [ -f /etc/os-release ] && grep -E '^(PRETTY_NAME|VERSION_ID)=' /etc/os-release
    echo "model: $MODEL"
    echo "model_bytes: $(stat -c%s "$MODEL")"
    echo "model_sha256: $(sha256sum "$MODEL" | awk '{print $1}')"
    if [ -x "$CLI" ]; then
        VER="$("$CLI" --version 2>&1 | grep -m1 '^version:' || true)"
        echo "llama_version: $VER"
        if [[ "$VER" != *"build 12004"* ]]; then
            echo "UYARI: llama.cpp sürümü build 12004 değil! ($VER)" >&2
        fi
    fi
    free -m
} > "$OUT_DIR/meta.txt"

thermal_snap() {
    local label="$1"
    echo "=== $label ($(date '+%Y-%m-%d %H:%M:%S %z')) ==="
    if [ -r /sys/class/thermal/thermal_zone0/temp ]; then
        awk '{printf "temp_c: %.2f\n", $1/1000}' /sys/class/thermal/thermal_zone0/temp
    fi
    if command -v vcgencmd >/dev/null 2>&1; then
        vcgencmd get_throttled 2>/dev/null || sudo -n vcgencmd get_throttled 2>/dev/null || echo "throttled: unreadable (needs sudo)"
    else
        echo "throttled: vcgencmd_not_found"
    fi
}

# 2) Ölçüm öncesi termal kayıt
thermal_snap "BEFORE" > "$OUT_DIR/thermal.txt"

# 3) Isınma + llama-bench (JSONL)
echo "==> Isınma + llama-bench: $NAME ($HOST, t=$THREADS, p=$PROMPT_N, n=$GEN_N, r=$REPS)"
"$BENCH" -m "$MODEL" -p "$PROMPT_N" -n "$GEN_N" -t "$THREADS" -r "$REPS" "${MMAP_ARG[@]}" -o jsonl > "$OUT_DIR/bench.jsonl"

# 4) Tepe RAM (maks. RSS) ölçümü (/usr/bin/time -v ile tek tekrar, t=4)
if [ -x /usr/bin/time ]; then
    echo "==> Tepe RAM ölçümü (/usr/bin/time -v, t=4)"
    /usr/bin/time -v "$BENCH" -m "$MODEL" -p "$PROMPT_N" -n "$GEN_N" -t 4 -r 1 "${MMAP_ARG[@]}" -o jsonl \
        > /dev/null 2> "$OUT_DIR/time_v.txt" || true
fi

# 5) Ölçüm sonrası termal kayıt
thermal_snap "AFTER" >> "$OUT_DIR/thermal.txt"

# 6) Ham örneklerden medyan + tepe RSS özeti
python3 - "$OUT_DIR" "$MODEL" <<'PY'
import json, re, statistics, sys
from pathlib import Path

out = Path(sys.argv[1])
rows = [json.loads(l) for l in (out / "bench.jsonl").read_text().splitlines() if l.strip()]
rss_kb = None
tv = out / "time_v.txt"
if tv.exists():
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", tv.read_text())
    if m:
        rss_kb = int(m.group(1))

summary = []
for r in rows:
    med_ts = statistics.median(r["samples_ts"]) if r.get("samples_ts") else r.get("avg_ts")
    summary.append({
        "model": Path(sys.argv[2]).name,
        "type": r.get("model_type"),
        "bytes": r.get("model_size"),
        "threads": r.get("n_threads"),
        "pp": r.get("n_prompt"),
        "tg": r.get("n_gen"),
        "median_ts": round(med_ts, 2),
        "avg_ts": round(r.get("avg_ts", 0), 2),
        "std_ts": round(r.get("stddev_ts", 0), 2),
        "max_rss_mib": round(rss_kb / 1024, 1) if rss_kb else None,
    })
(out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(f"\nÖzet ({out / 'summary.json'}):")
for s in summary:
    kind = f"pp{s['pp']}" if s["pp"] else f"tg{s['tg']}"
    print(f"  t={s['threads']}  {kind:5s}  medyan={s['median_ts']:7.2f} tok/s (ort={s['avg_ts']:.2f} ± {s['std_ts']:.2f})  RSS={s['max_rss_mib']} MiB")
PY
