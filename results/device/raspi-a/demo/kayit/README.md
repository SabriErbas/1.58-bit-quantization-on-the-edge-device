# E-D ekran kaydı (31 Ara 2026, raspi-a)

`demo_tq2_0.mp4`: Pi'de SSH oturumunda TQ2_0 modeliyle metin üretimi, gerçek zamanlı (36 sn).
Komut ve ayarlar `../iso-tq2-tq2_0.txt` ile aynı (tohum 1234); üretilen metin birebir aynı çıktı. Hız 85,2 token/s.

- `oturum.sh`: Pi'de çalıştırılan oturum betiği (komutları yazar ve gerçekten çalıştırır).
- `oturum.typescript` + `oturum.timing`: `script --log-out/--log-timing` ham kaydı (PC'de, ssh -tt üzerinden).
- `cevir.py`: ham kaydı aynı zamanlamayla MP4'e çevirir:
  `.venv/bin/python -I cevir.py oturum.typescript oturum.timing demo_tq2_0.mp4`

Masaüstü kaydı değil: Wayland'da ekran kaydedici yoktu, terminal çıktısı yeniden çizildi.
