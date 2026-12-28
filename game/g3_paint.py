"""g3_paint.py: the painted coat of the game cat. Run from the folder of the cat: game/gpy.sh game/g3_paint.py [size]
Every hair of the big model is laid onto the flat map where it lies on the body; on each dot of the map the hair that lies on top wins. So the picture is a real coat seen from outside, not a pattern.
-> game/coat.png, game/coat.jpg, game/dots.npz (which triangle lies on each dot of the map)"""
import sys, time

sys.path.insert(0, '.')
import numpy as np
from scipy.spatial import cKDTree as KD
from scipy.ndimage import gaussian_filter as G, distance_transform_edt as EDT
from PIL import Image
from palette import KIND, NAMES

t0 = time.time()
TS = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
Z = np.load('game/mesh.npz')
v, f, n, part = [Z[k] for k in ('v', 'f', 'n', 'part')]
uv = np.load('game/uv.npz')['uv']
lin = lambda h: np.array([((int(h[i:i + 2], 16)/255 + .055)/1.055)**2.4 for i in (1, 3, 5)])
k_ = {a: lin(c) for a, c in zip(NAMES, KIND['seal'])}
srgb = lambda c: np.where(c < .0031308, c*12.92, 1.055*np.clip(c, 1e-9, None)**(1/2.4) -
                          .055)
# which triangle lies on which dot
q = np.c_[uv[..., 0].ravel()*TS, (1 - uv[..., 1].ravel())*TS].reshape(-1, 3, 2) - .5
tid = np.full((TS, TS), -1, 'i4')
ba = np.zeros((TS, TS, 2), 'f4')
lo = np.clip(np.floor(q.min(1)).astype(int), 0, TS - 1)
hi = np.clip(np.ceil(q.max(1)).astype(int), 0, TS - 1)
e1, e2 = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
det = e1[:, 0]*e2[:, 1] - e1[:, 1]*e2[:, 0]
for t in range(len(f)):
    if abs(det[t]) < 1e-9:
        continue
    x0, y0 = lo[t]
    x1, y1 = hi[t]
    X = np.arange(x0, x1 + 1) - q[t, 0, 0]
    Y = np.arange(y0, y1 + 1)[:, None] - q[t, 0, 1]
    a = (X*e2[t, 1] - Y*e2[t, 0])/det[t]
    b = (Y*e1[t, 0] - X*e1[t, 1])/det[t]
    m = (a >= -1e-4) & (b >= -1e-4) & (a + b <= 1.0001)
    s = tid[y0:y1 + 1, x0:x1 + 1]
    s[m] = t
    w = ba[y0:y1 + 1, x0:x1 + 1]
    w[m] = np.stack([a[m], b[m]], 1) if a.shape == m.shape else 0
on = tid >= 0
T = tid[on]
B = ba[on].astype(float)
w3 = np.c_[1 - B.sum(1), B]
P = (v[f[T]]*w3[..., None]).sum(1)
Nm = (n[f[T]]*w3[..., None]).sum(1)
Nm /= np.linalg.norm(Nm, axis=1, keepdims=True) + 1e-9
M = len(P)
print('dots on the cat', M, 'of', TS*TS, round(time.time() - t0, 1), 's', flush=True)
tree = KD(P)
S = np.load('strands.npz')
NO = int(S['nouter'])
best = np.full(M, -9., 'f4')
col = np.zeros((M, 3), 'f4')

def mix(a, b, t):
    return a + (b-a)*t[..., None]

def hair(pt, bk, rn, ic):
    r = lambda x, a, b: np.clip((x-a)/(b-a), 0, 1)
    b_ = np.maximum(bk, 0)
    body = mix(k_['body'], k_['back'], b_*(ic + (1-ic)*(.55 + .40*b_)))
    body = mix(body, lin('#f8f3ea'), np.maximum(-bk, 0)*.75)
    dark = mix(k_['point'], k_['light'], rn*.30)
    pj = pt + (rn-.5)*.16 + pt*(ic-.62)*.42
    c = mix(body, np.minimum(body, k_['mid']), r(pj, .04, .56))
    c = mix(c, dark, r(pj, .42, .96))
    return c*(.62 + .56*rn)[..., None]

TT = np.linspace(.22, 1., 11 if TS <= 2048 else 20)

def lay(H, pt, bk, rn, step=350000):
    H = H.reshape(-1, 6, 3)
    for i in range(0, len(H), step):
        h = H[i:i + step].astype(float)
        x = TT*5
        a = np.minimum(x.astype(int), 4)
        g = (x - a)[None, :, None]
        s = (h[:, a]*(1-g) + h[:, a + 1]*g).reshape(-1, 3)
        d, j = tree.query(s, workers=-1, distance_upper_bound=1.2)
        ok = j < M
        z = np.full(len(s), -9.)
        z[ok] = np.einsum('ij,ij->i', s[ok] - P[j[ok]], Nm[j[ok]])
        side = np.sqrt(np.maximum(d[ok]**2 - z[ok]**2, 0))
        z[np.nonzero(ok)[0][side > .12]] = -9
        m = len(h)
        r = lambda y: np.repeat(y[i:i + step].astype(float), len(TT))
        c = hair(r(pt), r(bk), r(rn), np.tile(TT, m))
        k = np.nonzero(z > -8)[0]
        o = k[np.lexsort((z[k], j[k]))]
        jj = j[o]
        last = np.r_[jj[1:] != jj[:-1], True]
        o = o[last]
        jj = jj[last]
        w = z[o] > best[jj]
        best[jj[w]] = z[o][w]
        col[jj[w]] = c[o][w]

lay(S['Fur'][:NO*6], S['Fur|pt'][:NO], S['Fur|bk'][:NO], S['Fur|rnd'][:NO])
print('coat laid', round(time.time() - t0, 1), 's', flush=True)
for s in 'LR':
    lay(S['Ear' + s], S[f'Ear{s}|pt'], S[f'Ear{s}|bk'], S[f'Ear{s}|rnd'])
have = best > -8
print('dots without a hair %.1f %%' % (100*(1 - have.mean())))
# bare places: nose, lid rims, mouth line, soles, the inside of the ears
K = np.load('skin-paint.npz')
F_ = np.load('skin.npz')
_, j = KD(F_['v']).query(P, workers=-1)
nose, rim = K['nose'][j].astype(float), K['rim'][j].astype(float)
skin = np.tile(k_['nose']*1.25, (M, 1))
pp = part[T]
ear = (pp == 12) | (pp == 14)
if ear.any():
    E = np.zeros(M)
    for s, i in (('L', 12), ('R', 14)):
        m = pp == i
        _, q_ = KD(F_[f'ear{s}v']).query(P[m])
        I = F_[f'ear{s}i'][q_]
        E[m] = np.clip((.97 - np.abs(I[:, 2]))/.42, 0, 1)*np.clip(
            (1. - I[:, 0])/.75, 0,
            1)  # rosy brown deep in the cup, dark toward the rim and the tip
    skin[ear] = mix(lin('#3a2a27'), lin('#8a6055'), E[ear])
sole = (pp >= 6) & (pp <= 9) & (Nm[:, 2] < -.72) & (P[:, 2] < .55)
skin[sole] = lin('#2b1d1a')
img = np.zeros((TS, TS, 3))
hh = np.zeros((TS, TS))
full = np.zeros((TS, TS), bool)
hh[on] = np.where(have, best, 0)
full[on] = have
img[on] = col
bare = np.zeros((TS, TS))
bare[on] = np.maximum(nose, rim)
sk = np.zeros((TS, TS, 3))
sk[on] = skin
onf = on.astype(float)
near = EDT(~full, return_distances=False, return_indices=True)
d_ = EDT(~full)
fil = on & ~full & (d_ < 2.5)
img[fil] = img[near[0][fil], near[1][fil]]
hh[fil] = hh[near[0][fil], near[1][fil]]
naked = on & ~full & ~fil
img[naked] = sk[naked]
g = lambda x, s: G(x*onf, s)/np.maximum(G(onf, s), 1e-3)
r = TS/2048
low = g(hh, 9*r)
dev = np.sqrt(np.maximum(g((hh - low)**2, 14*r), 1e-5))
depth = np.clip((hh-low)/dev, -2.2, 1.6)
shade = np.where(full | fil, 1 + .13*depth, 1.)
img *= shade[..., None]  # hairs that lie deeper get less light
a = np.clip(bare, 0, 1)[..., None]
img = img*(1-a) + sk*a
em = np.zeros((TS, TS), bool)
em[on] = ear
dens = np.clip(g(full.astype(float), 3*r), 0, 1)
ea = (em*(1 - np.clip(dens*1.15, 0, 1))*.9)[..., None]
img = img*(1-ea) + sk*ea
ne = EDT(~on, return_distances=False, return_indices=True)
img = img[ne[0], ne[1]]
far = EDT(~on) > 14
mean = img[on].mean(0)
img[far] = mean
# a small free corner of the map for the eyelids: the dark line where they meet, then short hair in the colour of the mask (g4_glb.py knows the place: 72 x 48 dots of 2048, 8 from the corner)
q = int(round(8*r))
hy, wx = int(round(48*r)), int(round(72*r))
assert not on[:hy + 3*q, :wx + 3*q].any()
y = np.clip((np.arange(hy + 2*q) - q + .5)/hy, 0, 1)*9
rg = np.random.default_rng(7)
w = G(rg.normal(size=(hy + 2*q, wx + 2*q)), (.6*r, 2.2*r))
w /= w.std()
dark = np.interp(y, [2.2, 3.6], [1, 0])[:, None, None]
img[:hy + 2*q, :wx +
    2*q] = (k_['nose']*.6 +
            k_['point']*.6)*(1 + .14*w[..., None])*(1-dark) + lin('#0f0b09')*dark
out = (np.clip(srgb(img), 0, 1)*255 + .5).astype('u1')
Image.fromarray(out).save('game/coat.png')
Image.fromarray(out).save('game/coat.jpg', quality=90, subsampling=0, optimize=True)
import os

print('coat.jpg', round(os.path.getsize('game/coat.jpg')/1e6, 2), 'MB',
      round(time.time() - t0, 1), 's')
np.savez('game/dots.npz', tid=tid)
