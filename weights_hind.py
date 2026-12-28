"""weights_hind.py: weights.py with a softer hip, for the run and the jump: WOUT=weights-gallop.npz HN=4500 FK=.8 FR=1.1 ./py.sh weights_hind.py"""
import numpy as np, json, time
from scipy.spatial import cKDTree as KD
import scipy.sparse as sp
from layout import *
import gait as G
import os

OUT = os.environ.get('WOUT', 'weights.npz')
HK, HR = float(os.environ.get('HK', '.45')), float(os.environ.get(
    'HR', '1.'))  # HK: from where along the upper arm the skin follows it closely
t0 = time.time()
B = dict(np.load('adult-bones.npz'))
names = [k[:-2] for k in B if k.endswith('|v')]
con = json.load(open('bones.json'))
Z = np.load('skin.npz')
v, f = Z['v'], Z['f']
MAP = {
    'scapula': 'scap',
    'upperarm': 'hum',
    'forearm': 'rad',
    'hand': 'hand',
    'toes_f': 'toesf',
    'thigh': 'fem',
    'shin': 'tib',
    'foot': 'foot',
    'toes_h': 'toesh'
}

def seg(n):
    if n.startswith('Scapholunar'):
        return 'hand' + n[-1]
    if n in ('Skull', 'Mandible') or n.startswith('Teeth') or 'eeth' in n:
        return 'head'
    if n not in con or n.startswith(('Clavicle', 'Pelvis')):
        return 'body'
    c = con[n]['con'][0][0]
    p, _, s = c.rpartition('.')
    return MAP[p] + s if p in MAP and s in 'LR' and s else (
        'head' if 'head' in c.lower() or 'jaw' in c.lower() else 'body')

sg = {n: seg(n) for n in names}
import collections

print(dict(collections.Counter(sg.values())))
C = [np.vstack([B[n + '|v'][::2] for n in names if sg[n] == s]) for s in G.SEG]
D = np.empty((len(v), len(C)), 'f4')
for i, c in enumerate(C):
    d = KD(c).query(v, workers=-1)[0]
    s = G.SEG[i][-1]
    if i > 1:
        d = d + np.maximum(0, -(1 if s == 'L' else -1)*v[:, 0])*3 + (np.maximum(
            0, .3 - (1 if s == 'L' else -1)*v[:, 0]) if v is not None else 0)*.5
    D[:, i] = d
sc, _ = spline(TAIL)
dt, it = KD(sc).query(v[:, 1:], workers=-1)
uu = it/(len(sc) - 1.)
tail = lambda P: (lambda d, i: np.where(
    (P[:, 1] > 14.8) & (d < 2.6), i/
    (len(sc) - 1.), 0.))(*KD(sc).query(P[:, 1:], workers=-1))
W = 1/(D + .25)**4
W /= W.sum(1, keepdims=True)
W = W.astype('f4')
e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
n = len(v)
A_ = sp.coo_matrix(
    (np.ones(len(e)*2, 'f4'), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
    (n, n)).tocsr()
A_.data[:] = 1
A_ = sp.diags((1/np.maximum(1, np.asarray(A_.sum(1)).ravel())).astype('f4'))@A_
lam = np.clip((v[:, 2] - 3)/11, .08, 1).astype('f4')[:, None]
for k in range(260):
    W += lam*(A_@W - W)
wide = (np.clip((v[:, 2] - 9)/6, 0, 1)*np.clip(
    (v[:, 1] + 17)/4, 0,
    1)).astype('f4')[:, None]  # flank, armpit and rump: a much wider blend

def near(p, a, b):
    t = np.clip((p-a)@(b-a)/((b-a)@(b-a)), 0, 1)[:, None]
    return np.linalg.norm(p - a - t*(b-a), axis=1)

joint = np.full(len(v), 9.)  # elbows, knees and below follow their own bones closely
for s in 'LR':
    for q, k, r in (('hum', HK, HR), ('fem', float(os.environ.get(
            'FK', '.62')), float(os.environ.get('FR', '1.35')))):
        a_, b_ = J[s][q]
        joint = np.minimum(joint, near(v, a_ + k*(b_-a_), b_)/r)
    for q in ('rad', 'tib'):
        joint = np.minimum(joint, near(v, *J[s][q]))
wide *= np.clip((joint-1.5)/1.6, 0, 1).astype('f4')[:, None]

for k in range(int(os.environ.get('WN', '700'))):
    W += wide*(A_@W - W)
hind = wide*np.clip((v[:, 1] - 1)/4, 0, 1).astype('f4')[:, None]
for k in range(int(os.environ.get('HN', '0'))):
    W += hind*(A_@W - W)
# belly: the thighs lie beside it, they do not carry it. Without this the thighs of a gallop pull the back half of the belly up with them
fn_ = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
nz = np.zeros(n)
[np.add.at(nz, f[:, i], fn_[:, 2]) for i in range(3)]
ln = np.zeros((n, 3))
[np.add.at(ln, f[:, i], fn_) for i in range(3)]
nz /= np.linalg.norm(ln, axis=1) + 1e-12
ss = lambda x, a, b: (lambda t: t*t*(3 - 2*t))(np.clip((x-a)/(b-a), 0, 1))
ax = np.abs(v[:, 0])
under = ss(-nz, 0, .5)*ss(v[:, 2], 12.3, 13.3)*(1 - ss(ax, 2.4, 4.2))*ss(
    v[:, 1], -4, -2)*(1 - ss(v[:, 1], 7, 11))
for k in range(40):
    under = np.maximum(under*.98, A_@under)
legs = [i for i, s in enumerate(G.SEG) if s[:-1] in ('fem', 'tib', 'foot', 'toesh')]
W[:, 0] += (W[:, legs]*under[:, None]).sum(1)
W[:, legs] *= (1 - under)[:, None]
zone = (ss(v[:, 2], 10, 13)*ss(v[:, 1], -5, -2)*(1 - ss(v[:, 1], 14, 17))*
        (1 - ss(ax, 4.5, 6.5))).astype('f4')[:, None]
for k in range(120):
    W += zone*(A_@W - W)

def top(W):
    i = np.argsort(-W, 1)[:, :4]
    w = np.take_along_axis(W, i, 1)
    return i.astype('i4'), (w/w.sum(1, keepdims=True)).astype('f4')

ids, w = top(W)
kd = KD(v)
out = {'body|i': ids, 'body|w': w, 'body|u': tail(v).astype('f4'), 'body|r': v}
S = np.load('strands.npz')
F = np.load('flesh.npz')
for nm, per in (('Fur', 6), ('Fibres', 6)):
    r = S[nm][::per]
    q = kd.query(r, workers=-1)[1]
    out[nm + '|i'], out[nm + '|w'], out[nm + '|u'], out[nm + '|r'], out[
        nm + '|q'] = ids[q], w[q], out['body|u'][q], r, q.astype('i4')
r = F['v']
q = kd.query(r, workers=-1)[1]
out['Flesh|i'], out['Flesh|w'], out['Flesh|u'], out['Flesh|r'], out['Flesh|q'] = ids[q], w[
    q], out['body|u'][q], r, q.astype('i4')
np.savez(OUT, **out)
OUT == 'weights.npz' and json.dump(sg, open('bone-seg.json', 'w'))
print('weights', round(time.time() - t0, 1), 's')
# ---- checks
sl = 0
sh = 0
low = 9
for s in 'LR':
    for q in 'fh':
        for i in range(G.PERIOD):
            a = G.pose(i)[1][q + s]
            b = G.pose(i + 1)[1][q + s]
            if a[5] and b[5] and (i - G.LAND[q + s]) % G.PERIOD < G.STANCE - 1:
                sl = max(sl, abs((b[3][0] - a[3][0]) - G.STRIDE/G.PERIOD),
                         abs(b[3][1] - a[3][1]))
print('planted paw drift per frame, cm', round(sl, 4), '| legs short by, cm',
      [round(G.pose(i)[2], 2) for i in range(0, G.PERIOD, 2)], '| loop gap',
      float(np.abs(G.pose(0)[0] - G.pose(G.PERIOD)[0]).max().round(6)))

def bones(n, i):
    P = B[n + '|v']
    k = G.IX[sg[n]]
    return G.move(P, P, np.full((len(P), 1), k), np.ones((len(P), 1), 'f4'), tail(P), i)

from see import seen

allb = [n for n in names if sg[n] != 'head' and not n.startswith('Claw')]
if __name__ == '__main__':
    r = [
        seen(G.move(v, v, ids, w, out['body|u'], i), f, {n: bones(n, i)
                                                         for n in allb})
        for i in range(0, G.PERIOD, 2)
    ]
    k = max(range(len(r)), key=lambda i: r[i][0])
    print(
        'bone that shows through the skin while walking, worst step: %.1f cm2 of 2300' %
        r[k][0], r[k][2])
    import run
    mv = run.move
    bn = lambda n, i: (lambda P: mv(P, P, np.full(
        (len(P), 1), G.IX[sg[n]]), np.ones((len(P), 1), 'f4'), tail(P), i))(B[n + '|v'])
    r = [
        seen(mv(v, v, ids, w, out['body|u'], i), f, {n: bn(n, i)
                                                     for n in allb})
        for i in range(0, 26, 2)
    ]
    print('gallop, cm2 a step:', [round(x[0], 1) for x in r])
    k = max(range(len(r)), key=lambda i: r[i][0])
    print('worst', r[k][2])
