"""cat_pack.py: skin, ears, eyes, whiskers -> viewer/cat.bin + cat.json for the furry cat you can turn (viewer/cat.html). Fur is drawn in the browser as thin shells, after ยายสาย's game kitten.
Each point: place u16x4 | normal i8x4 | comb i8x4 (1.2 cm = 127) | tint u8x4 (point colour, back, nose, lid rim; on the eye: local x, y) | part u8x4 (tail place, kind 0 skin 1 ear 2 eye, ear inside, 0) | limb ids u8x4 | weights u8x4"""
import numpy as np, json
from scipy.spatial import cKDTree as KD
from layout import head, TAIL, spline
import gait, run, jump
from blink import lids

GAZE = (
    13., .25
)  # a plain painted ball has no depth behind the clear dome, so it looks straighter ahead than the Blender eye
LO, HI = -45., 45.
Z = np.load('skin.npz')
W = np.load(__import__('os').environ.get('WIN', 'weights.npz'))
S = np.load('strands.npz')
K = np.load('skin-paint.npz')
A = []
I = []
nv = 0

def nor(v, f):
    t = v[f]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    N = np.stack([np.bincount(f.ravel(), np.repeat(n[:, k], 3), len(v)) for k in range(3)],
                 1)
    return N/(np.linalg.norm(N, axis=1, keepdims=True) + 1e-9)

def add(v, n, comb, tint, part, ids, w, f, lid=None):
    global nv
    w = np.round(w*255)
    w[np.arange(len(w)), w.argmax(1)] += 255 - w.sum(1)
    a = np.zeros(len(v), [('p', '<u2', 4), ('n', 'i1', 4), ('c', 'i1', 4), ('t', 'u1', 4),
                          ('k', 'u1', 4), ('i', 'u1', 4), ('w', 'u1', 4)])
    a['p'][:, :3] = np.round((v-LO)/(HI-LO)*65535)
    a['n'][:, :3] = np.round(n*127)
    a['c'][:, :3] = np.clip(np.round(comb/1.2*127), -127, 127)
    a['t'] = np.round(np.clip(tint, 0, 1)*255)
    a['k'] = part
    q = np.zeros((len(v), 3)) if lid is None else np.clip(np.round(lid/1.2*127), -127, 127)
    a['n'][:, 3] = q[:, 0]
    a['c'][:, 3] = q[:, 1]
    a['k'][:, 3] = q[:, 2] + 128
    a['i'] = ids
    a['w'] = w
    A.append(a)
    I.append((f + nv).astype('<u4'))
    nv += len(v)

# skin, thinned: fine on the face, coarser on the body
v, f = Z['v'].astype(float), Z['f']
n = nor(v, f)
NO = int(S['nouter'])
F = S['Fur'].reshape(-1, 6, 3)[:NO]
dist, j = KD(F[:, 0]).query(v, k=5, workers=-1)
comb = (F[j, -1] - F[j, 0]).mean(1)
comb *= (np.clip(1 - (dist[:, 0] - .12)/.15, 0, 1)*(1 - K['nose'])*(1 - K['rim']))[:, None]
_, jj = KD(F[:, 0]).query(v, k=6, workers=-1)
pt = K['P']
bk = S['Fur|bk'][:NO][jj].mean(1)
g = np.where(np.linalg.norm(v - np.array(head(0, 6, .6)), axis=1) < 4.4, .08, .18)
q = np.floor(v/g[:, None]).astype(int)
_, first, c = np.unique(np.c_[q, (g < .1)], axis=0, return_index=True, return_inverse=True)
c = c.ravel()
cn = np.bincount(c)
av = lambda x: np.stack([np.bincount(c, x[:, k])/cn for k in range(x.shape[1])], 1)
LD = lids(v, v, 1.).astype(float) - v
print('lid travel, cm', np.abs(LD).max(0).round(2))
ff = c[f]
ff = ff[(ff[:, 0] != ff[:, 1]) & (ff[:, 1] != ff[:, 2]) & (ff[:, 0] != ff[:, 2])]
nn = av(n)
nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-9
u = W['body|u']
m = len(first)
JC = j
CG = np.clip(1 - (dist[:, 0] - .12)/.15, 0, 1)*(1 - K['nose'])*(1 - K['rim'])
add(av(v), nn, av(comb), av(np.c_[pt, np.clip(bk*.5 + .5, 0, 1), K['nose'],
                                  K['rim']]), np.c_[np.round(av(u[:, None])*255),
                                                    np.zeros((m, 3))], W['body|i'][first],
    W['body|w'][first].astype(float), ff, av(LD))
nb = ff.size
print('skin', m, 'faces', len(ff))
H = np.array([gait.IX['head'], 0, 0, 0])
one = np.array([1., 0, 0, 0])
for s in 'LR':
    v, f, e = Z[f'ear{s}v'].astype(float), Z[f'ear{s}f'], Z[f'ear{s}i']
    R = S['Ear' + s].reshape(-1, 6, 3)
    _, j = KD(R[:, 0]).query(v, k=5)
    m = len(v)
    ins = (e[:, 1] > .5).astype(float)
    add(v, nor(v, f), (R[j, -1] - R[j, 0]).mean(1)*np.where(ins > 0, .55, 1.)[:, None],
        np.c_[S[f'Ear{s}|pt'][j].mean(1),
              np.full(m, .5), np.zeros((m, 2))], np.c_[np.zeros(m),
                                                       np.ones(m), ins*255,
                                                       np.zeros(m)], np.tile(H, (m, 1)),
        np.tile(one, (m, 1)), f)
    nb += f.size
ne = 0
er = float(Z['er'])
for i, s in enumerate((1, -1)):
    w = np.array(head(s*np.sin(np.radians(GAZE[0])), np.cos(np.radians(GAZE[0])),
                      GAZE[1])) - np.array(head(0, 0, 0))
    w /= np.linalg.norm(w)
    up = np.array([0, 0, 1.]) - w*w[2]
    up /= np.linalg.norm(up)
    xx = np.cross(up, w)
    a, b = np.meshgrid(np.linspace(0, 1.75, 30), np.linspace(0, 2*np.pi, 65))
    X, Y, Zz = (np.sin(a)*np.cos(b)).ravel(), (np.sin(a)*
                                               np.sin(b)).ravel(), np.cos(a).ravel()
    P = np.array(Z['eye'][i]) + er*(X[:, None]*xx + Y[:, None]*up + Zz[:, None]*w)
    r = np.arange(64)[:, None]*30 + np.arange(29)[None]
    r = r.ravel()
    f = np.r_[np.c_[r, r + 30, r + 1], np.c_[r + 1, r + 30, r + 31]]
    m = len(P)
    add(P, X[:, None]*xx + Y[:, None]*up + Zz[:, None]*w, np.zeros((m, 3)),
        np.c_[X*.5 + .5, Y*.5 + .5, Zz*.5 + .5,
              np.zeros(m)], np.tile([0, 2, 0, 0], (m, 1)), np.tile(H, (m, 1)),
        np.tile(one, (m, 1)), f)
    ne += f.size
# how the limbs, trunk and tail move: one row per frame, segments then 64 places along the trunk then 32 along the tail; each cos sin ty tz tx
tl, _ = spline(TAIL)
ys = np.linspace(-34, 40, 64)
us = np.linspace(0, 1, 32)
ti = np.round(us*(len(tl) - 1)).astype(int)
T = {}
for k, G in (('walk', gait), ('run', run), ('jump', jump)):
    rows = []
    for fr in range(52 if k == 'jump' else 26):
        a = np.asarray(G.pose(fr)[0], float)
        if k == 'walk':
            dx, dz = G.sway(ys, 0., fr)
            b = np.c_[np.ones(64), np.zeros(64), np.zeros(64), dz, dx]
            dx, dz = G.sway(tl[ti, 0], us, fr)
            t = np.c_[np.ones(32), np.zeros(32), np.zeros(32), dz, dx]
        else:
            # along the trunk the turn does not depend on height, only the shift does, and that is linear: any height gives the same matrix
            b = np.c_[np.stack(G.affine(ys, np.full(64, 24.), 0., fr), 1), np.zeros(64)]
            t = np.c_[np.stack(G.affine(tl[ti, 0], tl[ti, 1], np.maximum(us, 1e-3), fr), 1),
                      np.zeros(32)]
        rows.append(np.vstack([a, b, t]))
    T[k] = [round(float(x), 4) for x in np.array(rows).ravel()]
wk = S['Whiskers'].reshape(-1, 8, 3)
ln = np.stack([wk[:, :-1], wk[:, 1:]], 2).reshape(-1, 3)
a = np.concatenate(A)
i = np.concatenate([x.ravel() for x in I])
open('viewer/cat.bin', 'wb').write(a.tobytes() + i.tobytes())
# sitting, lying, asleep: where every point goes, 16 bytes a point (place, normal, comb), loaded only when asked for
HD = {}
v0, f0 = Z['v'], Z['f']
m0 = len(first)

def patch(Q, G_):
    # the new skin of trunk and legs in this pose, thinned like the rest: 32 bytes as in cat.bin (its place on the standing cat, so that it breathes and turns with its neighbours) and 16 bytes for the pose
    pv, pf, pn, pp = Q['pv'].astype(float), Q['pf'], Q['pn'].astype(float), Q['pP'].astype(
        float)
    q = np.floor(pv/.18).astype(int)
    _, fi, c = np.unique(q, axis=0, return_index=True, return_inverse=True)
    c = c.ravel()
    cn = np.bincount(c)
    a_ = lambda x: np.stack([np.bincount(c, x[:, k])/cn for k in range(x.shape[1])], 1)
    f = c[pf]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    P = a_(pv)
    N = a_(pn)
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9
    pt = a_(pp[:, None])[:, 0]
    d, j = KD(G_[:, 0]).query(P, k=6, workers=-1)
    cb = (G_[j, -1] - G_[j, 0]).mean(1)*np.clip(1 - (d[:, 0] - .12)/.15, 0, 1)[:, None]
    bk = Q['Fur|bk'][:NO][j].mean(1)
    pr = Q['pressed'].astype(float)
    no = nor(pr, f0)
    d, j = KD(pr).query(P, k=24, workers=-1)
    cost = d + 1.5*np.abs(K['P'][j] - pt[:, None]) + .6*np.clip(
        .6 - (no[j]*N[:, None]).sum(2), 0, None)
    s = j[np.arange(len(P)), cost.argmin(1)]
    w = np.round(W['body|w'][s].astype(float)*255)
    w[np.arange(len(w)), w.argmax(1)] += 255 - w.sum(1)
    e = np.zeros(len(P), [('p', '<u2', 4), ('n', 'i1', 4), ('c', 'i1', 4), ('t', 'u1', 4),
                          ('k', 'u1', 4), ('i', 'u1', 4), ('w', 'u1', 4), ('q', '<u2', 4),
                          ('m', 'i1', 4), ('b', 'i1', 4)])
    e['p'][:, :3] = np.round((v0[s] - LO)/(HI-LO)*65535)
    e['n'][:, :3] = e['m'][:, :3] = np.round(N*127)
    e['c'][:, :3] = e['b'][:, :3] = np.clip(np.round(cb/1.2*127), -127, 127)
    e['t'][:, 0] = np.round(np.clip(pt, 0, 1)*255)
    e['t'][:, 1] = np.round(np.clip(bk*.5 + .5, 0, 1)*255)
    e['k'][:, 3] = 128
    e['i'] = W['body|i'][s]
    e['w'] = w
    e['q'][:, :3] = np.round((P-LO)/(HI-LO)*65535)
    return e, f.astype('<u4').ravel()

for ps, src in (('sit', 'sit'), ('lie', 'lie'), ('sleep', 'curl')):  # asleep = curled up
    Q = np.load(src + '.npz')
    hm = np.asarray(Q['headM'], float)[:3]
    out = []
    v = Q['pressed'].astype(float)
    n = nor(v, f0)
    G_ = Q['Fur'].reshape(-1, 6, 3)[:NO]
    cb = (G_[JC, -1] - G_[JC, 0]).mean(1)*CG[:, None]
    nn = av(n)
    nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-9
    out.append((av(v), nn, av(cb)))
    for s in 'LR':
        e = Q[f'ear{s}v'].astype(float)
        H0 = Z[f'ear{s}v'].astype(float)
        r = S['Ear' + s].reshape(-1, 6, 3)
        _, je = KD(r[:, 0]).query(H0, k=5)
        h = Q['Ear' + s].reshape(-1, 6, 3)
        ins = Z[f'ear{s}i'][:, 1] > .5
        out.append((e, nor(
            e,
            Z[f'ear{s}f']), (h[je, -1] - h[je, 0]).mean(1)*np.where(ins, .55, 1.)[:, None]))
    for ei in (0, 1):
        b = A[3 + ei]
        P = b['p'][:, :3]/65535*(HI-LO) + LO
        ce = np.array(Z["eye"][ei])
        P = ce + (P-ce)*(.93 if ps == 'sleep' else 1.)
        out.append((P@hm[:, :3].T + hm[:, 3], (b['n'][:, :3]/127.)@hm[:, :3].T,
                    np.zeros((len(P), 3))))
    p, n, cb = (np.vstack([o[k] for o in out]) for k in range(3))
    assert len(p) == len(a), (len(p), len(a))
    t = np.zeros(len(p), [('p', '<u2', 4), ('n', 'i1', 4), ('c', 'i1', 4)])
    t['p'][:, :3] = np.round((p-LO)/(HI-LO)*65535)
    t['n'][:, :3] = np.round(n*127)
    t['c'][:, :3] = np.clip(np.round(cb/1.2*127), -127, 127)
    tk = np.linalg.norm(Q['v'] - Q['pressed'], axis=1)*Q['tucked']
    t['p'][:m0, 3] = np.round(
        np.clip(av(np.maximum(tk, .02*Q['tucked'])[:, None])[:, 0], 0, 1)*65535)
    px = patch(Q, G_)
    wk = Q['Whiskers'].reshape(-1, 8, 3)
    w = np.stack([wk[:, :-1], wk[:, 1:]], 2).reshape(-1, 3).astype('<f4')
    open(f'viewer/pose-{ps}.bin',
         'wb').write(t.tobytes() + w.tobytes() + px[0].tobytes() + px[1].tobytes())
    hc = np.array(head(0, 3, 0))@hm[:, :3].T + hm[:, 3]
    HD[ps] = [round(float(x), 3)
              for x in (*hc, hm[1, 1], hm[2, 1])] + [len(px[0]), len(px[1])]
    print(ps, round((t.nbytes + w.nbytes + px[0].nbytes + px[1].nbytes)/1e6, 2), 'MB',
          HD[ps])
json.dump(
    dict(poses=HD, nv=len(a), stride=a.dtype.itemsize, nb=int(nb), ne=int(ne),
         nseg=len(gait.SEG), lo=LO, hi=HI, ylo=-34, yhi=40, head=gait.IX['head'],
         wh=[round(float(x), 3) for x in ln.ravel()], walk=T['walk'], run=T['run'],
         jump=T['jump']), open('viewer/cat.json', 'w'), separators=(',', ':'))
print(len(a), 'points',
      len(i) // 3, 'faces', round((a.nbytes + i.nbytes)/1e6, 2), 'MB stride',
      a.dtype.itemsize)
