"""jump_film.py: jumpf/ frames -> final/jump.mp4 (60 a second: two jumps at true speed, one at half speed, two at half speed as X-ray) and final/jump-strip.jpg"""
import numpy as np, subprocess, sys
from concurrent.futures import ThreadPoolExecutor as TP
from PIL import Image

S, N = 'jumpf/', 52
al = [np.asarray(Image.open(f'{S}acoat-{i:02}.png'))[..., 3] for i in range(N)]
low = [int(np.nonzero(a.max(1) > 127)[0].max()) for a in al]
foot = max(low)
top = min(int(np.nonzero(a.max(1) > 127)[0].min()) for a in al)
print('lowest paw row, every 4th frame', low[::4], '| highest row of the cat', top)
assert top > 5, 'the cat leaves the picture'
with TP(5) as p:
    list(
        p.map(
            lambda i: subprocess.run([
                sys.executable, 'ghost.py', f'{S}acoat-{i:02}.png', f'{S}abones-{i:02}.png',
                f'{S}xray-{i:02}.png',
                str(foot)
            ], check=True), range(N)))
rd = lambda n: [
    np.asarray(Image.open(f'{S}{n}-{i:02}.png').convert('RGB')) for i in range(N)
]
C, X = rd('coat'), rd('xray')
H, W = C[0].shape[:2]
f = subprocess.Popen([
    'ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s',
    f'{W}x{H}', '-r', '60', '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf',
    '18', '-movflags', '+faststart', 'final/jump.mp4'
], stdin=subprocess.PIPE)
for L, k in ((C*2, 2), (C, 4), (X*2, 4)):
    for q in L:
        b = q.tobytes()
        for _ in range(k):
            f.stdin.write(b)
f.stdin.close()
assert f.wait() == 0
w, h = 512, 352
o = Image.new('RGB', (w*5, h*2))
for r, L in enumerate((C, X)):
    for c, i in enumerate((0, 13, 20, 25, 33)):
        o.paste(Image.fromarray(L[i]).resize((w, h), Image.LANCZOS), (c*w, r*h))
o.save('final/jump-strip.jpg', quality=90)
print('ok jump film', W, H)
