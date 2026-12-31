"""script(1) kaydını (log + timing) gerçek zamanlamasıyla MP4'e çevirir."""
import codecs, re, subprocess, sys
from pathlib import Path
import matplotlib
from PIL import Image, ImageDraw, ImageFont

log, tm, out = map(Path, sys.argv[1:4])
COLS, ROWS, FPS, FS = 120, 32, 25, 17
data = log.read_bytes()
data = data[data.index(b"\n") + 1:]                       # "Script started" başlığı
events, t, pos = [], 0.0, 0
for line in tm.read_text().split("\n"):
    if not line.strip():
        continue
    d, n = line.split(); t += float(d); n = int(n)
    events.append((t, data[pos:pos + n])); pos += n

fdir = Path(matplotlib.get_data_path()) / "fonts/ttf"
F = {False: ImageFont.truetype(str(fdir / "DejaVuSansMono.ttf"), FS),
     True: ImageFont.truetype(str(fdir / "DejaVuSansMono-Bold.ttf"), FS)}
cw = round(F[False].getlength("M")); ch = FS + 6
TOP = 34; W = COLS * cw + 24; H = TOP + ROWS * ch + 16
W += W % 2; H += H % 2
BG, FG = (24, 26, 33), (220, 223, 228)
PAL = {32: (98, 209, 120), 34: (110, 160, 255), 0: FG}

class Term:
    def __init__(s):
        s.lines = [[]]; s.x = 0; s.fg = FG; s.bold = False
        s.dec = codecs.getincrementaldecoder("utf-8")("replace"); s.buf = ""
    def feed(s, b):
        s.buf += s.dec.decode(b)
        while s.buf:
            m = re.match(r"\x1b\[([0-9;?]*)([A-Za-z])|\x1b\][^\x07]*\x07|\x1b[()][0-9A-Za-z]|\x1b[=>]", s.buf)
            if s.buf[0] == "\x1b":
                if not m:
                    if len(s.buf) < 16: return          # yarım dizi, sonraki parçayı bekle
                    s.buf = s.buf[1:]; continue
                if m.group(2) == "m":
                    for p in (m.group(1) or "0").split(";"):
                        p = int(p or 0)
                        if p == 0: s.fg, s.bold = FG, False
                        elif p == 1: s.bold = True
                        elif p in PAL: s.fg = PAL[p]
                elif m.group(2) == "J" and m.group(1) in ("2", "3"):
                    s.lines = [[]]; s.x = 0
                elif m.group(2) == "H":
                    s.x = 0
                s.buf = s.buf[m.end():]; continue
            c, s.buf = s.buf[0], s.buf[1:]
            if c == "\n": s.lines.append([]); s.x = 0
            elif c == "\r": s.x = 0
            elif c == "\b": s.x = max(0, s.x - 1)
            elif c == "\t": [s.put(" ") for _ in range(8 - s.x % 8)]
            elif c >= " ": s.put(c)
    def put(s, c):
        if s.x >= COLS: s.lines.append([]); s.x = 0
        L = s.lines[-1]
        while len(L) < s.x: L.append((" ", FG, False))
        cell = (c, s.fg, s.bold)
        if s.x < len(L): L[s.x] = cell
        else: L.append(cell)
        s.x += 1

def frame(term, cursor):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, TOP - 8], fill=(44, 47, 56))
    d.text((12, 5), "raspi-a · Raspberry Pi 3 B+ · SSH oturumu · 31.12.2026 · gerçek zamanlı kayıt",
           font=F[True], fill=(200, 204, 212))
    vis = term.lines[-ROWS:]
    for r, L in enumerate(vis):
        y = TOP + r * ch
        for x, (c, col, b) in enumerate(L):
            if c != " ": d.text((12 + x * cw, y), c, font=F[b], fill=col)
    if cursor:
        y = TOP + (len(vis) - 1) * ch; x = 12 + min(term.x, COLS - 1) * cw
        d.rectangle([x, y + 2, x + cw - 2, y + ch - 2], fill=(200, 200, 200))
    return im.tobytes()

end = events[-1][0] + 2.0
ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                       "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                       "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
term, i, n = Term(), 0, int(end * FPS) + 1
for k in range(n):
    now = k / FPS
    while i < len(events) and events[i][0] <= now:
        term.feed(events[i][1]); i += 1
    ff.stdin.write(frame(term, (k // 13) % 2 == 0))
ff.stdin.close(); ff.wait()
print(out, f"{W}x{H}", f"{end:.1f}s", n, "kare")
