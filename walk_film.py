"""walk_film.py: walk/ frames -> final/walk-layers.mp4 (scan line passes over the walking cat), final/walk.mp4 (front quarter), final/walk-strip.jpg"""
import numpy as np, subprocess, sys, os
from concurrent.futures import ThreadPoolExecutor as TP
from PIL import Image

S = 'walk/side/'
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
    np.asarray(Image.open(f'{S}{n}-{i:02}.png').convert('RGB')).astype('f4')
    for i in range(26)
]
L = [rd('coat'), rd('flesh'), rd('xray')]
H, W = L[0][0].shape[:2]
X = np.arange(W)

def enc(out, w, h):
    return subprocess.Popen([
        'ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s',
        f'{w}x{h}', '-r', '30', '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf',
        '18', '-movflags', '+faststart', out
    ], stdin=subprocess.PIPE)

f = enc('final/walk-layers.mp4', W, H)
for n in range(
        468):  # 18 strides: each layer walks three, then the line crosses during three
    k, r = divmod(n, 156)
    i = n % 26
    t = np.clip((r-78)/76, 0, 1)
    a, b = L[k][i], L[(k+1) % 3][i]
    if r <= 78:
        q = a
    else:
        x = -40 + t*(W+80)
        m = np.clip((x-X)/3 + .5, 0, 1)[None, :, None]
        g = np.exp(-((X-x)/8)**2)[None, :, None]*.85
        q = a*(1-m) + b*m
        q = q + (np.array([255, 226, 170]) - q)*g
    f.stdin.write(np.clip(q, 0, 255).astype('u1').tobytes())
f.stdin.close()
assert f.wait() == 0
im = lambda p: np.asarray(Image.open(p).convert('RGB'))
Q = [im(f'walk/quarter/coat-{i:02}.png') for i in range(26)]
K = [im(f'walk/look/coat-{i:02}.png') for i in range(26, 78)]
BB = [im(f'walk/blink/coat-{i:02}.png')
      for i in range(52, 78)] if os.path.exists('walk/blink/coat-77.png') else K[26:]
SEQ = Q*4 + K + BB + K[
    26:]  # four strides, then the head turns and the cat looks at you while it walks on
f = enc('final/walk.mp4', Q[0].shape[1], Q[0].shape[0])
[f.stdin.write(q.tobytes()) for q in SEQ]
f.stdin.close()
assert f.wait() == 0
w, h = 640, 440
o = Image.new('RGB', (w*4, h*3))
for r in range(3):
    for c in range(4):
        o.paste(
            Image.fromarray(L[r][int(c*6.5)].astype('u1')).resize((w, h), Image.LANCZOS),
            (c*w, r*h))
o.save('final/walk-strip.jpg', quality=90)
print('ok foot', foot, W, H)
