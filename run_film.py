"""run_film.py: run/ frames -> final/run.mp4 (60 a second: 8 strides at true speed, 3 slowed four times, 3 slowed as X-ray) and final/run-strip.jpg"""
import numpy as np, subprocess, sys
from concurrent.futures import ThreadPoolExecutor as TP
from PIL import Image

S = 'run/'
al = [np.asarray(Image.open(f'{S}acoat-{i:02}.png'))[..., 3] for i in range(26)]
foot = max(int(np.nonzero(a.max(1) > 127)[0].max()) for a in al)
with TP(5) as p:
    list(
        p.map(
            lambda i: subprocess.run([
                sys.executable, 'ghost.py', f'{S}acoat-{i:02}.png', f'{S}abones-{i:02}.png',
                f'{S}xray-{i:02}.png',
                str(foot)
            ], check=True), range(26)))
rd = lambda n: [
    np.asarray(Image.open(f'{S}{n}-{i:02}.png').convert('RGB')) for i in range(26)
]
C, X = rd('coat'), rd('xray')
H, W = C[0].shape[:2]
f = subprocess.Popen([
    'ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s',
    f'{W}x{H}', '-r', '60', '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf',
    '18', '-movflags', '+faststart', 'final/run.mp4'
], stdin=subprocess.PIPE)
for q in C*8 + [c for c in C*3 for _ in range(4)] + [c for c in X*3 for _ in range(4)]:
    f.stdin.write(q.tobytes())
f.stdin.close()
assert f.wait() == 0
w, h = 640, 440
o = Image.new('RGB', (w*4, h*2))
for r, L in enumerate((C, X)):
    for c, i in enumerate((3, 10, 16, 23)):
        o.paste(Image.fromarray(L[i]).resize((w, h), Image.LANCZOS), (c*w, r*h))
o.save('final/run-strip.jpg', quality=90)
print('ok run film', W, H)
