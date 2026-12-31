#!/usr/bin/env bash
# Ekran kaydı oturumu (E-D): komutları ekrana yazar ve gerçekten çalıştırır.
cd ~/bench_g29
B=$HOME/llama.cpp-b12004/build/bin
yaz(){ printf '\033[1;32mraspi-a@raspi-a\033[0m:\033[1;34m~/bench_g29\033[0m$ '; s="$*"; for ((i=0;i<${#s};i++)); do printf '%s' "${s:i:1}"; sleep 0.025; done; printf '\n'; sleep 0.4; }
clear; sleep 1
yaz 'hostname; uname -m; grep PRETTY_NAME /etc/os-release'
hostname; uname -m; grep PRETTY_NAME /etc/os-release; sleep 1.2
yaz 'grep -m1 Model /proc/cpuinfo; free -h | head -2'
grep -m1 Model /proc/cpuinfo; free -h | head -2; sleep 1.2
yaz "$B/llama-cli --version 2>&1 | head -1"
"$B/llama-cli" --version 2>&1 | head -1; sleep 1
yaz 'ls -l models/iso-tq2-tq2_0.gguf; vcgencmd measure_temp'
ls -l models/iso-tq2-tq2_0.gguf; vcgencmd measure_temp; sleep 1.5
C='llama-completion -no-cnv -m models/iso-tq2-tq2_0.gguf -p "Photosynthesis is the process by which plants" -n 128 -t 4 --seed 1234 --temp 0.7 --top-k 40 --top-p 0.9 --repeat-penalty 1.1 -c 512 --no-warmup 2>/tmp/err.txt'
yaz "$C"
"$B/llama-completion" -no-cnv -m models/iso-tq2-tq2_0.gguf -p "Photosynthesis is the process by which plants" -n 128 -t 4 --seed 1234 --temp 0.7 --top-k 40 --top-p 0.9 --repeat-penalty 1.1 -c 512 --no-warmup 2>/tmp/err.txt </dev/null
printf '\n'; sleep 1.5
yaz "grep -E 'prompt eval time| eval time' /tmp/err.txt | cut -d: -f2-"
grep -E 'prompt eval time| eval time' /tmp/err.txt | cut -d: -f2-; sleep 1
yaz 'vcgencmd measure_temp; vcgencmd get_throttled'
vcgencmd measure_temp; vcgencmd get_throttled; sleep 4
