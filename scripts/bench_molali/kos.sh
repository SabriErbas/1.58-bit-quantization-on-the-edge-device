#!/usr/bin/env bash
# E-B/E-C: soğutucusuz, serin ortamda, tekrar aralarında molalı ölçüm (12 model)
set -uo pipefail
cd ~/bench_g29
export LLAMA_BIN="$PWD/scripts/bench_molali" REAL_LLAMA_BIN="$HOME/llama.cpp-b12004/build/bin"
export MOLA_TEMP_C=45 MOLA_MAX_S=180 COOLDOWN_TEMP_C=45 COOLDOWN_MAX_S=180
export OUT_ROOT=results/device/raspi-a-molali
mkdir -p "$OUT_ROOT"
export MOLA_LOG="$PWD/$OUT_ROOT/mola.log"
m=(iso-f16-lr3e-3-f16 iso-q8-q8_0 iso-q4-lr1.5e-3-q4_0 iso-q4k-lr1.5e-3-q4_k iso-tq2-tq2_0 iso-tq2-tq1_0
   iso-p65-f16-lr2e-3-f16 iso-p65-f16-lr2e-3-q8_0 iso-p65-f16-lr2e-3-q4_0 iso-p65-f16-lr2e-3-q4_k
   a2-tq2-qat-lr2e-3-tq2_0 a2-tq2-paretoq-lr2e-3-tq2_0)
bash scripts/bench_device.sh $(printf "models/%s.gguf " "${m[@]}") 2>&1 | tee results/bench-molali.log
echo "BITTI rc=${PIPESTATUS[0]} $(date '+%F %T')" >> results/bench-molali.log
