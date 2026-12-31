#!/usr/bin/env bash
# Ekran kaydı için Pi tarafı (E-D). Her adımda komutu yazar, Enter'a basınca çalıştırır.
# OTOMATIK=1 -> beklemeden akar. MODELLER="iso-tq2-tq2_0 iso-tq2-tq1_0" -> üretilecek modeller.
cd ~/bench_g29
B=$HOME/llama.cpp-b12004/build/bin
MODELLER="${MODELLER:-iso-tq2-tq2_0 iso-tq2-tq1_0}"
PROMPT="${PROMPT:-Photosynthesis is the process by which plants}"

# Hazırlık (kayıttan önce, ekranda görünmez): Pi 48 °C'nin altına insin (en çok 3 dk)
printf 'Hazırlık: Pi soğuyor... '
for i in $(seq 1 36); do [ "$(cat /sys/class/thermal/thermal_zone0/temp)" -le 48000 ] && break; sleep 5; done
vcgencmd measure_temp
if [ -z "${OTOMATIK:-}" ]; then printf 'Hazır. Kaydı başlat, sonra Enter.'; read -r _; fi
clear

bekle(){ if [ -z "${OTOMATIK:-}" ]; then read -r -s _; else sleep 1; fi; }
yaz(){ printf '\033[1;32mraspi-a@raspi-a\033[0m:\033[1;34m~/bench_g29\033[0m$ '; s="$*"
       for ((i=0;i<${#s};i++)); do printf '%s' "${s:i:1}"; sleep 0.02; done; bekle; printf '\n'; }

yaz 'hostname; uname -m; grep -m1 Model /proc/cpuinfo'
hostname; uname -m; grep -m1 Model /proc/cpuinfo
yaz 'free -h | head -2'
free -h | head -2
yaz 'llama-cli --version 2>&1 | head -1'
"$B/llama-cli" --version 2>&1 | head -1
yaz "ls -lh $(for m in $MODELLER; do printf 'models/%s.gguf ' "$m"; done)"
ls -lh $(for m in $MODELLER; do printf 'models/%s.gguf ' "$m"; done)
for m in $MODELLER; do
  yaz "llama-completion -no-cnv -m models/$m.gguf -p \"$PROMPT\" -n 128 -t 4 --seed 1234 --temp 0.7 -c 512 2>/tmp/err.txt"
  "$B/llama-completion" -no-cnv -m "models/$m.gguf" -p "$PROMPT" -n 128 -t 4 --seed 1234 --temp 0.7 \
      --top-k 40 --top-p 0.9 --repeat-penalty 1.1 -c 512 --no-warmup 2>/tmp/err.txt </dev/null
  printf '\n'
  yaz "grep -E 'prompt eval time| eval time' /tmp/err.txt | cut -d: -f2-"
  grep -E 'prompt eval time| eval time' /tmp/err.txt | cut -d: -f2-
done
yaz 'vcgencmd measure_temp; vcgencmd get_throttled'
vcgencmd measure_temp; vcgencmd get_throttled
printf '\n(Bitti. Kaydı durdurabilirsin.)\n'; bekle
