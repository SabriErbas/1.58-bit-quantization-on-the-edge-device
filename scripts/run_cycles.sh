#!/usr/bin/env bash
# Uzun bir koşuyu parçalar halinde çalıştırır: N adımda bir durur, bekler, kaldığı yerden devam eder.
#
# Kullanım (depo kökünden, tmux içinde):
#   bash scripts/run_cycles.sh configs/runs/iso-tq2.yaml            # varsayılan: 576 adım, 20 dk mola
#   bash scripts/run_cycles.sh configs/runs/iso-tq2.yaml 576 1200   # adım sayısı, mola (saniye)
#   MICRO_BATCH=16 bash scripts/run_cycles.sh configs/runs/iso-q8.yaml  # train.py --micro-batch 16 (global batch aynı)
#
# Laptop uykuya geçmesin diye systemd-inhibit ile sarmalayarak çalıştırmak önerilir:
#   systemd-inhibit --what=sleep:idle:handle-lid-switch --why="egitim" bash scripts/run_cycles.sh configs/runs/iso-tq2.yaml
#
# Nasıl çalışır:
#   - Kontrol noktasındaki (runs/<run_id>/latest.pt) adıma bakar, bir sonraki durma noktasını hesaplar
#     (CYCLE'ın katı). Logdan değil: log her 10 adımda bir yazıldığı için durma adımını kaçırabilir.
#   - train.py'yi --stop-after-steps <durma noktası> ile çalıştırır; o adımda kontrol noktası kaydedip durur.
#   - MOLA saniye bekler, tekrar başlatır. train.py latest.pt'den devam eder.
#   - Son parçada (durma noktası >= toplam adım) --stop-after-steps verilmez; eğitim bitene kadar sürer.
#   - train.py hata verirse MOLA kadar bekleyip yeniden dener; art arda 3 hatada durur.
#   - Her olay zaman damgasıyla runs/<run_id>/cycles.log dosyasına yazılır.
# CYCLE, checkpoint.every_tokens aralığının katı olursa durmalarda hiç iş kaybolmaz (iso-tq2: 64 adım, 576 = 9 x 64).

set -u
CFG="${1:?config yolu ver: configs/runs/<koşu>.yaml}"
CYCLE="${2:-576}"
MOLA="${3:-1200}"
PY=".venv/bin/python"
EXTRA=()  # MICRO_BATCH verilirse train.py --micro-batch ile iletilir (donanım ayarı; matematik aynı)
[ -n "${MICRO_BATCH:-}" ] && EXTRA=(--micro-batch "$MICRO_BATCH")

RUN_ID=$(grep -m1 '^run_id:' "$CFG" | awk '{print $2}')
LOG_JSONL="results/logs/${RUN_ID}.jsonl"
mkdir -p "runs/${RUN_ID}"
CLOG="runs/${RUN_ID}/cycles.log"

# toplam adım = train.tokens / (batch_size * grad_accum * ctx)
TOTAL=$("$PY" - "$CFG" <<'PY'
import sys, yaml
t = yaml.safe_load(open(sys.argv[1]))["train"]
print(int(t["tokens"]) // (t["batch_size"] * t["grad_accum"] * t["ctx"]))
PY
)

say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$CLOG"; }

ckpt_step() {  # latest.pt'deki adım (yoksa 0). mmap ile okunur, dosyanın tamamı belleğe yüklenmez.
  local ck="runs/${RUN_ID}/latest.pt"
  [ -f "$ck" ] || { echo 0; return; }
  "$PY" - "$ck" <<'PY'
import sys, torch
p = sys.argv[1]
try:
    st = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
except Exception:
    st = torch.load(p, map_location="cpu", weights_only=False)
print(int(st["step"]))
PY
}

finished() {  # eğitim bitti mi: logda "end" kaydı ve final.pt var
  [ -f "runs/${RUN_ID}/final.pt" ] && grep -q '"type": "end"' "$LOG_JSONL" 2>/dev/null
}

gpu() { nvidia-smi --query-gpu=temperature.gpu,power.draw,memory.used --format=csv,noheader 2>/dev/null || echo "nvidia-smi yok"; }

say "BAŞLANGIÇ: $RUN_ID, toplam $TOTAL adım, parça $CYCLE adım, mola $MOLA sn${MICRO_BATCH:+, micro-batch $MICRO_BATCH}"
FAILS=0
while true; do
  if finished; then say "BİTTİ: $RUN_ID $TOTAL adımı tamamladı"; break; fi
  STEP=$(ckpt_step)
  TARGET=$(( (STEP / CYCLE + 1) * CYCLE ))
  if [ "$TARGET" -ge "$TOTAL" ]; then
    say "son parça: adım $STEP -> $TOTAL (sonuna kadar) | GPU: $(gpu)"
    "$PY" scripts/train.py "$CFG" "${EXTRA[@]}"
  else
    say "parça: adım $STEP -> $TARGET | GPU: $(gpu)"
    "$PY" scripts/train.py "$CFG" --stop-after-steps "$TARGET" "${EXTRA[@]}"
  fi
  RC=$?
  if [ "$RC" -ne 0 ]; then
    FAILS=$((FAILS + 1))
    say "HATA: train.py çıkış kodu $RC (art arda $FAILS. hata); kontrol noktası adım $(ckpt_step)"
    if [ "$FAILS" -ge 3 ]; then
      say "DURDU: art arda 3 hata. Elle kontrol et."
      exit 1
    fi
  else
    FAILS=0
    say "parça bitti, kontrol noktası adım $(ckpt_step) | GPU: $(gpu)"
  fi
  if finished; then say "BİTTİ: $RUN_ID $TOTAL adımı tamamladı"; break; fi
  say "mola: $MOLA sn"
  sleep "$MOLA"
done
