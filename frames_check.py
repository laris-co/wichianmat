"""frames_check.py 'pattern%02d.png' first last [loop]: looks at EVERY frame of a film. Flags black or odd-sized frames, sudden jumps against both neighbours, and colour or brightness that leaves the film's range (idea: Yai Sai Samorn's frame checker)"""
import sys, numpy as np
from concurrent.futures import ThreadPoolExecutor as TP
from PIL import Image

pat, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
loop = 'loop' in sys.argv
ix = list(range(a, b))

def load(i):
    im = Image.open(pat % i)
    s = im.size
    return s, np.asarray(
        im.convert('RGB').resize((s[0] // 4, s[1] // 4), Image.BOX), float)

with TP(6) as p:
    R = list(p.map(load, ix))
bad = []
sz = {r[0] for r in R}
if len(sz) > 1:
    bad.append(f'sizes differ {sz}')
F = np.stack([r[1] for r in R])
n = len(F)
m = F.mean((1, 2))
bg = np.median(F[:, :F.shape[1] // 8], axis=(1, 2))
eye = ((F[..., 2] > F[..., 0] + 60) & (F[..., 2] > 130)).sum((1, 2))  # blue eye pixels

def mid(i):  # how far a frame is from the average of its two neighbours
    l, r = i - 1, i + 1
    if loop:
        l %= n
        r %= n
    elif l < 0 or r >= n:
        return np.nan
    return np.abs(F[i] - (F[l] + F[r])/2).mean()

def odd(
    i
):  # a frame between two others should not be further from both than they are from each other
    l, r = i - 1, i + 1
    if loop:
        l %= n
        r %= n
    elif l < 0 or r >= n:
        return 0.
    return min(np.abs(F[i] - F[l]).mean(),
               np.abs(F[i] - F[r]).mean())/(np.abs(F[l] - F[r]).mean() + .4)

o = np.array([mid(i) for i in range(n)])
od = np.array([odd(i) for i in range(n)])
med = np.nanmedian(o)
for i in range(n):
    if m[i].mean() < 25:
        bad.append(f'{ix[i]}: dark')
    if o[i] > 2.6*med:
        bad.append(f'{ix[i]}: jumps, {o[i]:.1f} against a usual {med:.1f}')
    if od[i] > 1.3:
        bad.append(f'{ix[i]}: does not belong between its neighbours ({od[i]:.2f})')
    if np.abs(bg[i] - np.median(bg, axis=0)).max() > 3:
        bad.append(f'{ix[i]}: background colour moved')
print(n, 'frames', sz, 'usual step', round(float(med), 2), 'largest',
      round(float(np.nanmax(o)), 2), '| least fitting', round(float(od.max()), 2),
      '| blue eye pixels', eye.min(), 'to', eye.max())
print('\n'.join(bad) if bad else 'every frame passes')
