#!/usr/bin/env bash
# PC'de çalıştır: Pi'ye bağlanıp sunum betiğini açar.
#   bash scripts/demo_kayit/baslat.sh                     # adım adım (Enter ile)
#   OTOMATIK=1 bash scripts/demo_kayit/baslat.sh          # kendi kendine akar
#   MODELLER="iso-tq2-tq2_0" bash scripts/demo_kayit/baslat.sh
O=(-o StrictHostKeyChecking=yes -o HostKeyAlias=raspi-a.local)
exec ssh -tt "${O[@]}" raspi-a@10.42.77.116 \
  "OTOMATIK='${OTOMATIK:-}' MODELLER='${MODELLER:-iso-tq2-tq2_0 iso-tq2-tq1_0}' bash ~/bench_g29/scripts/sunum_pi.sh"
