#!/usr/bin/env bash
# Raspberry Pi 3 / uç cihaz ölçüm betiği (PLAN G-28, K-07, Öneri §4.2, Denetim E7).
#
# Her GGUF modeli için:
#   1. llama.cpp sürümünü (build 12004, R-13), OS/CPU/RAM/derleyici bilgisini kaydeder.
#   2. Modeller arası soğuma molası verir (COOLDOWN_TEMP_C=53 °C veya en çok COOLDOWN_MAX_S=180 sn).
#   3. llama-bench -p 32 -n 256 -t 1,4 -r 5 -lm auto -o jsonl ile ham örnekleri ve medyanı alır;
#      ölçüm BOYUNCA her 2 saniyede sıcaklık + vcgencmd get_throttled kaydeder (R-8).
#   4. /usr/bin/time -v ile tepe RAM (maks. RSS) ölçer: hem -lm auto (mmap açık) hem -lm none (mmap kapalı, B-8/K-07).
#   5. Çıktıları results/device/<cihaz>/<model_adı>/ altına + ortak summary.csv'ye yazar.
#
# Kullanım (Pi üzerinde — tek ya da birden çok GGUF):
#   bash scripts/bench_device.sh /home/raspi-a/models/*.gguf
#   COOLDOWN_TEMP_C=53 COOLDOWN_MAX_S=180 bash scripts/bench_device.sh m1.gguf m2.gguf
#   LLAMA_BIN=/home/raspi-a/llama.cpp/build/bin bash scripts/bench_device.sh model.gguf

set -euo pipefail

if [ "$#" -lt 1 ]; then
    echo "Kullanım: bash scripts/bench_device.sh <model1.gguf> [model2.gguf ...]" >&2
    exit 1
fi

find_llama_bin() {
    if [ -n "${LLAMA_BIN:-}" ] && [ -x "${LLAMA_BIN}/llama-bench" ]; then
        echo "$LLAMA_BIN"
        return
    fi
    if command -v llama-bench >/dev/null 2>&1; then
        dirname "$(command -v llama-bench)"
        return
    fi
    local cand
    for cand in \
        "$HOME/llama.cpp-b12004/build/bin" \
        "$HOME/llama.cpp/build/bin" \
        "/home/raspi-a/llama.cpp-b12004/build/bin" \
        "/home/raspi-a/llama.cpp/build/bin" \
        "/home/dietpi/llama.cpp-b12004/build/bin" \
        "/home/dietpi/llama.cpp/build/bin" \
        "$(cd "$(dirname "$0")/.." && pwd)/third_party/llama.cpp/build/bin"
    do
        if [ -x "$cand/llama-bench" ]; then
            echo "$cand"
            return
        fi
    done
    return 1
}

LLAMA_BIN="$(find_llama_bin)" || { echo "HATA: llama-bench bulunamadı (LLAMA_BIN ayarla)" >&2; exit 1; }
BENCH="$LLAMA_BIN/llama-bench"
CLI="$LLAMA_BIN/llama-cli"

HOST="$(hostname)"
OUT_ROOT="${OUT_ROOT:-results/device/${HOST}}"
REPS="${REPS:-5}"
THREADS="${THREADS:-1,4}"
PROMPT_N="${PROMPT_N:-32}"
GEN_N="${GEN_N:-256}"
LOAD_MODE="${LOAD_MODE:-auto}"
COOLDOWN_TEMP_C="${COOLDOWN_TEMP_C:-53}"
COOLDOWN_MAX_S="${COOLDOWN_MAX_S:-180}"
THERMAL_POLL_S="${THERMAL_POLL_S:-2}"

read_temp_mc() {
    if [ -r /sys/class/thermal/thermal_zone0/temp ]; then
        cat /sys/class/thermal/thermal_zone0/temp
    else
        echo ""
    fi
}

read_throttled() {
    if command -v vcgencmd >/dev/null 2>&1; then
        vcgencmd get_throttled 2>/dev/null || sudo -n vcgencmd get_throttled 2>/dev/null || echo "throttled=unreadable"
    else
        echo "throttled=vcgencmd_not_found"
    fi
}

thermal_snap() {
    local label="$1"
    local mc thr
    mc="$(read_temp_mc)"
    thr="$(read_throttled)"
    echo "=== $label ($(date '+%Y-%m-%d %H:%M:%S %z')) ==="
    if [ -n "$mc" ]; then
        awk -v mc="$mc" 'BEGIN{printf "temp_c: %.2f\n", mc/1000}'
    fi
    echo "$thr"
}

cooldown_wait() {
    local out_file="$1"
    local target_mc=$((COOLDOWN_TEMP_C * 1000))
    local start_ts now_ts elapsed mc
    mc="$(read_temp_mc)"
    [ -n "$mc" ] || return 0
    if [ "$mc" -le "$target_mc" ]; then
        return 0
    fi
    start_ts="$(date +%s)"
    echo "==> Soğuma molası: hedef <= ${COOLDOWN_TEMP_C} °C (en çok ${COOLDOWN_MAX_S} sn), şu an $((mc / 1000)).$(((mc % 1000) / 100)) °C"
    echo "=== COOLDOWN START ($(date '+%Y-%m-%d %H:%M:%S %z')) target=${COOLDOWN_TEMP_C}C max=${COOLDOWN_MAX_S}s ===" >> "$out_file"
    while true; do
        mc="$(read_temp_mc)"
        now_ts="$(date +%s)"
        elapsed=$((now_ts - start_ts))
        echo "$(date '+%Y-%m-%d %H:%M:%S') ${mc} $(read_throttled)" >> "$out_file"
        if [ "$mc" -le "$target_mc" ] || [ "$elapsed" -ge "$COOLDOWN_MAX_S" ]; then
            echo "=== COOLDOWN END (${elapsed}s, temp_mc=${mc}) ===" >> "$out_file"
            echo "    Soğuma bitti (${elapsed} sn, $((mc / 1000)).$(((mc % 1000) / 100)) °C)"
            break
        fi
        sleep 5
    done
}

bench_one() {
    local MODEL="$1"
    local IDX="$2"
    [ -f "$MODEL" ] || { echo "HATA: dosya yok: $MODEL" >&2; return 1; }

    local NAME OUT_DIR
    NAME="$(basename "$MODEL" .gguf)"
    OUT_DIR="${OUT_ROOT}/${NAME}"
    mkdir -p "$OUT_DIR"

    echo ""
    echo "================================================================"
    echo "[$IDX] Model: $NAME ($HOST)"
    echo "================================================================"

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
        echo "llama_bin: $LLAMA_BIN"
        echo "load_mode: $LOAD_MODE"
        if [ -x "$CLI" ]; then
            local VER
            VER="$("$CLI" --version 2>&1 | grep -m1 '^version:' || true)"
            echo "llama_version: $VER"
            if [[ "$VER" != *"build 12004"* ]]; then
                echo "UYARI: llama.cpp sürümü build 12004 değil! ($VER)" >&2
            fi
        fi
        free -m
    } > "$OUT_DIR/meta.txt"

    # 2) Soğuma molası + ölçüm öncesi termal kayıt
    : > "$OUT_DIR/thermal.txt"
    cooldown_wait "$OUT_DIR/thermal.txt"
    thermal_snap "BEFORE" >> "$OUT_DIR/thermal.txt"

    # 3) Ölçüm boyunca her 2 sn sıcaklık + throttled örnekleme + llama-bench
    echo "=== SAMPLES (poll=${THERMAL_POLL_S}s) ===" >> "$OUT_DIR/thermal.txt"
    (
        while true; do
            echo "$(date '+%Y-%m-%d %H:%M:%S') $(read_temp_mc) $(read_throttled)" >> "$OUT_DIR/thermal.txt"
            sleep "$THERMAL_POLL_S"
        done
    ) &
    local POLL_PID=$!
    trap 'kill "$POLL_PID" 2>/dev/null || true' RETURN

    echo "==> Isınma + llama-bench: $NAME (t=$THREADS, p=$PROMPT_N, n=$GEN_N, r=$REPS, lm=$LOAD_MODE)"
    "$BENCH" -m "$MODEL" -p "$PROMPT_N" -n "$GEN_N" -t "$THREADS" -r "$REPS" -lm "$LOAD_MODE" -o jsonl \
        > "$OUT_DIR/bench.jsonl"

    kill "$POLL_PID" 2>/dev/null || true
    wait "$POLL_PID" 2>/dev/null || true
    trap - RETURN

    # 4) Tepe RAM (maks. RSS): hem mmap=auto hem mmap=none (K-07 / B-8)
    echo "==> Tepe RAM ölçümü (t=4, lm=auto ve lm=none)"
    for lm in auto none; do
        if [ -x /usr/bin/time ]; then
            /usr/bin/time -v "$BENCH" -m "$MODEL" -p "$PROMPT_N" -n "$GEN_N" -t 4 -r 1 -lm "$lm" -o jsonl \
                > /dev/null 2> "$OUT_DIR/time_v_${lm}.txt" || true
        else
            python3 - "$BENCH" "$MODEL" "$PROMPT_N" "$GEN_N" "$lm" "$OUT_DIR/time_v_${lm}.txt" <<'PYRSS'
import resource, subprocess, sys
bench, model, pp, tg, lm, outp = sys.argv[1:]
p = subprocess.run([bench, "-m", model, "-p", pp, "-n", tg, "-t", "4", "-r", "1", "-lm", lm, "-o", "jsonl"],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
rss_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
with open(outp, "w") as f:
    f.write(f"Maximum resident set size (kbytes): {rss_kb}\nreturncode: {p.returncode}\n")
PYRSS
        fi
    done

    # 5) Ölçüm sonrası termal kayıt
    thermal_snap "AFTER" >> "$OUT_DIR/thermal.txt"

    # 6) Ham örneklerden medyan + termal özet + çift RSS özeti
    python3 - "$OUT_DIR" "$MODEL" <<'PY'
import json, re, statistics, sys
from pathlib import Path

out = Path(sys.argv[1])
rows = [json.loads(l) for l in (out / "bench.jsonl").read_text().splitlines() if l.strip()]

def parse_rss_mib(path: Path):
    if not path.exists():
        return None
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", path.read_text())
    return round(int(m.group(1)) / 1024.0, 1) if m else None

rss_auto = parse_rss_mib(out / "time_v_auto.txt")
rss_none = parse_rss_mib(out / "time_v_none.txt")

temps, active_throttles = [], []
in_samples = False
for line in (out / "thermal.txt").read_text().splitlines():
    if line.startswith("=== SAMPLES"):
        in_samples = True
        continue
    if line.startswith("=== AFTER"):
        in_samples = False
        continue
    if in_samples:
        m = re.search(r"\d{2}:\d{2}:\d{2}\s+(\d+)\s+throttled=(0x[0-9a-fA-F]+)?", line)
        if m:
            temps.append(int(m.group(1)) / 1000.0)
            if m.group(2):
                val = int(m.group(2), 16)
                if val & 0xF:  # anlık kısma bitleri (0x1..0x8)
                    active_throttles.append(m.group(2))

peak_temp = round(max(temps), 2) if temps else None
start_temp = round(temps[0], 2) if temps else None
throttled_live = bool(active_throttles)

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
        "rss_auto_mib": rss_auto,
        "rss_none_mib": rss_none,
        "start_temp_c": start_temp,
        "peak_temp_c": peak_temp,
        "throttled_live": throttled_live,
    })
(out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(f"\nÖzet ({out / 'summary.json'}):")
for s in summary:
    kind = f"pp{s['pp']}" if s["pp"] else f"tg{s['tg']}"
    thr_tag = "KISMA!" if s["throttled_live"] else "temiz"
    print(f"  t={s['threads']}  {kind:5s}  medyan={s['median_ts']:7.2f} tok/s "
          f"(ort={s['avg_ts']:.2f} ± {s['std_ts']:.2f})  "
          f"RSS(auto/none)={s['rss_auto_mib']}/{s['rss_none_mib']} MiB  "
          f"T={s['start_temp_c']}->{s['peak_temp_c']}°C ({thr_tag})")
PY
}

IDX=0
for M in "$@"; do
    IDX=$((IDX + 1))
    bench_one "$M" "$IDX"
done

# Tüm modellerin ortak CSV özetini üret
python3 - "$OUT_ROOT" <<'PY'
import csv, json, sys
from pathlib import Path

root = Path(sys.argv[1])
all_rows = []
for p in sorted(root.glob("*/summary.json")):
    all_rows.extend(json.loads(p.read_text()))
if all_rows:
    cols = list(all_rows[0].keys())
    out = root / "summary.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(all_rows)
    print(f"\nOrtak tablo yazıldı: {out} ({len(all_rows)} satır)")
PY
