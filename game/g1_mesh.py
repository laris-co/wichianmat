"""g1_mesh.py: the light mesh for the game. Run from the folder of the cat: game/gpy.sh game/g1_mesh.py [faces]
The skin is thinned to about 28 000 triangles, finer on the face and the paws. Every triangle gets a part (head, trunk, legs, soles, tail, ears), and the cuts
that let the parts lie flat run where nobody looks: along the belly, the throat, the inside of the legs, under the tail.  -> game/mesh.npz"""
import sys, time

sys.path.insert(0, '.')
import numpy as np, fast_simplification as FS
from scipy.spatial import cKDTree as KD
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra, connected_components
from layout import *

t0 = time.time()
N = int(sys.argv[1]) if len(sys.argv) > 1 else 27000
Z = np.load('skin.npz')
v, f = Z['v'].astype(float), Z['f'].astype(np.int64)

def nor(v, f):
    t = v[f]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    N_ = np.stack([np.bincount(f.ravel(), np.repeat(n[:, k], 3), len(v)) for k in range(3)],
                  1)
    return N_/(np.linalg.norm(N_, axis=1, keepdims=True) + 1e-12)

n = nor(v, f)

# a gentle swelling of space round the face and the paws: what is bigger loses fewer triangles; afterwards everything goes back to its size
def table(g, r0, r1):
    r = np.linspace(0, 200, 20001)
    k = np.clip((r-r0)/(r1-r0), 0, 1)
    k = g + (1-g)*k*k*(3 - 2*k)
    return r, np.r_[0, np.cumsum((k[1:] + k[:-1])/2*np.diff(r))]

def swell(p, c, T, back=False):
    d = p - c
    r = np.linalg.norm(d, axis=1)
    q = np.interp(r, *(T[::-1] if back else T))
    return c + d*(q/np.maximum(r, 1e-9))[:, None]

A = np.array
low = v[:, 2] < 2.2
C = [(A(head(0, 6.6, .2)), table(2.25, 4.6, 9.))]
for sx in (1, -1):
    for front in (1, 0):
        k = low & (v[:, 0]*sx > 0) & ((v[:, 1] < 0) == bool(front))
        C.append((v[k].mean(0), table(1.55, 2.2, 5.)))
p = v.copy()
W = []
for c, T in C:
    c1 = c[None]
    for c0, T0 in W:
        c1 = swell(c1, c0, T0)
    W.append((c1[0], T))
    p = swell(p, c1[0], T)
P, F = FS.simplify(p.astype('f4'), f.astype('i4'), target_count=N, agg=4)
P = P.astype(float)
F = F.astype(np.int64)
for c, T in W[::-1]:
    P = swell(P, c, T, back=True)
# tidy: one piece, no needles with two equal corners
F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
nc, lab = connected_components(
    coo_matrix((np.ones(len(F)*3), (F.ravel(), np.roll(F, -1, 1).ravel())),
               shape=(len(P), )*2), directed=False)
big = np.argmax(np.bincount(lab[F[:, 0]]))
F = F[lab[F[:, 0]] == big]
u, F = np.unique(F, return_inverse=True)
F = F.reshape(-1, 3)
P = P[u]
E = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
ue, cnt = np.unique(E, axis=0, return_counts=True)
print('thinned', len(v), '->', len(P), 'points', len(F),
      'triangles, edges with one / more than two triangles', int((cnt == 1).sum()),
      int((cnt > 2).sum()), round(time.time() - t0, 1), 's')
d, j = KD(v).query(P, k=10, workers=-1)
lown = nor(P, F)
w = np.clip(np.einsum('ijk,ik->ij', n[j], lown), 0, 1)/(d+.02)
Nn = (n[j]*w[..., None]).sum(1)
Nn /= np.linalg.norm(Nn, axis=1, keepdims=True) + 1e-9
off = np.abs(d[:, 0])
print('distance to the fine skin, cm: middle %.3f, 99 %% %.3f' %
      (np.median(off), np.quantile(off, .99)))
# ---- parts
c = P[F].mean(1)
fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
NP_, NN_ = A([0, -16.2, 27.0]), A([0, -.55, .835])
PART = [
    'trunk', 'head', 'legFL', 'legFR', 'legHL', 'legHR', 'soleFL', 'soleFR', 'soleHL',
    'soleHR', 'tail'
]
WG = np.load('weights.npz')
_, j1 = KD(v).query(c)
ut = WG['body|u'][j1]
L = np.zeros(len(F), int)
L[(c-NP_)@NN_ > .4] = 1
leg = (c[:, 2] < 12.2) & (L == 0)
for i, (sx, front) in enumerate(((1, 1), (-1, 1), (1, 0), (-1, 0))):
    k = leg & (c[:, 0]*sx >= 0) & ((c[:, 1] < 0) == bool(front))
    L[k] = 2 + i
    L[k & (fn[:, 2] < -.55) & (c[:, 2] < 1.0)] = 6 + i
L[(ut > .045) & (c[:, 1] > 15)] = 10

def adj():
    e = np.sort(np.stack([F, np.roll(F, -1, 1)], 2).reshape(-1, 2), 1)
    k = np.repeat(np.arange(len(F)), 3)
    o = np.lexsort((e[:, 1], e[:, 0]))
    e, k = e[o], k[o]
    s = (e[1:] == e[:-1]).all(1)
    return e[1:][s], k[:-1][s], k[1:][s]

ed, fa, fb = adj()
for _ in range(
        6
):  # no frayed borders: a triangle whose neighbours mostly belong to another part joins them
    M = np.zeros((len(F), len(PART) + 1))
    np.add.at(M, (fa, L[fb]), 1)
    np.add.at(M, (fb, L[fa]), 1)
    b = M.argmax(1)
    k = (M.max(1) >= 2) & (b != L)
    L[k] = b[k]
for i in range(len(PART)):  # each part in one piece: crumbs go to the neighbour
    k = (L[fa] == i) & (L[fb] == i)
    nc, q = connected_components(
        coo_matrix((np.ones(k.sum()), (fa[k], fb[k])), shape=(len(F), )*2), directed=False)
    m = L == i
    if not m.any():
        continue
    keep = np.argmax(np.bincount(q[m]))
    cr = np.nonzero(m & (q != keep))[0]
    for x in cr:
        nb = np.r_[fb[fa == x], fa[fb == x]]
        nb = nb[L[nb] != i]
        L[x] = L[nb[0]] if len(nb) else L[x]
print({PART[i]: int((L == i).sum()) for i in range(len(PART))})
# ---- cuts: borders between parts, plus one path through every part that is a tube or a cap
seam = {tuple(e) for e in ed[L[fa] != L[fb]]}
ln = np.linalg.norm(P[ed[:, 0]] - P[ed[:, 1]], axis=1)
mid = (P[ed[:, 0]] + P[ed[:, 1]])/2
en = (Nn[ed[:, 0]] + Nn[ed[:, 1]])/2

def path(part, cost, a, b):
    """cheapest way along the edges of one part from any of the points a to any of the points b"""
    k = (L[fa] == part) & (L[fb] == part) | ((L[fa] == part) != (L[fb] == part))
    e = ed[k]
    w = ln[k]*cost(mid[k], en[k])
    G = coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                   shape=(len(P), )*2).tocsr()
    D, pr, src = dijkstra(G, indices=a, min_only=True, return_predecessors=True)
    x = b[np.argmin(D[b])]
    q = [x]
    while pr[x] >= 0:
        x = pr[x]
        q.append(x)
    for g, h in zip(q, q[1:]):
        seam.add((min(g, h), max(g, h)))
    return q

ring = lambda i, k: np.unique(ed[
    ((L[fa] == i) & (L[fb] == k)) | ((L[fa] == k) & (L[fb] == i))].ravel())
inpart = lambda i: np.unique(F[L == i].ravel())
belly = lambda m, q: 1 + 9*np.abs(m[:, 0]) + 6*np.clip(q[:, 2] + .35, 0, None)
line = path(0, belly, ring(0, 1), ring(0, 10))
for i in range(4):
    path(0, lambda m, q: 1 + 2*np.clip(q[:, 2] + .2, 0, None), ring(0, 2 + i), A(line))
H = inpart(1)
front = H[np.argmax((P[H]@A([0, -1, 0])) - 4*np.abs(P[H][:, 0]) -
                    3*np.abs(tohead(P[H])[:, 2] + 1.75))]
path(1, lambda m, q: 1 + 9*np.abs(m[:, 0]) + 4*np.clip(q[:, 2] + .2, 0, None), ring(1, 0),
     A([front]))
for i in range(4):
    sx = 1 if i % 2 == 0 else -1
    path(2 + i, lambda m, q: 1 + 5*np.clip(q[:, 0]*sx + .75, 0, None), ring(2 + i, 0),
         ring(2 + i, 6 + i))
T = inpart(10)
tip = T[np.argmax(P[T][:, 1]*.7 + P[T][:, 2]*.7)]
path(
    10, lambda m, q: 1 + 9*np.abs(m[:, 0]) + 5*np.clip(
        q[:, 2]*.6 - q[:, 1]*.0 + q[:, 2]*0 + .2, 0, None), ring(10, 0), A([tip]))
# ---- ears: thin sheets with an inside and an outside
V, FF, LL, NN, SRC = [P], [F], [L], [Nn], [np.zeros(len(P), int)]
o = len(P)
for q, s in enumerate('LR'):
    # the tip of an ear is many points in one place: weld them
    e, g, I = Z[f'ear{s}v'].astype(float), Z[f'ear{s}f'], Z[f'ear{s}i']
    _, fi, inv = np.unique(
        np.round(e/.012).astype(int), axis=0, return_index=True, return_inverse=True)
    e, I, g = e[fi], I[fi], inv.ravel()[g]
    g = g[(g[:, 0] != g[:, 1]) & (g[:, 1] != g[:, 2]) & (g[:, 0] != g[:, 2])]
    ne = nor(e, g)
    a, b = FS.simplify(e.astype('f4'), g.astype('i4'), target_count=1250, agg=3)
    a = a.astype(float)
    b = b.astype(np.int64)
    d, j = KD(e).query(a, k=4)
    no = nor(a, b)
    w = np.clip(np.einsum('ijk,ik->ij', ne[j], no), .0, 1)/(d+.01)
    m = (ne[j]*w[..., None]).sum(1)
    m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-9
    dd, jj = KD(v).query(a, k=6)
    s_ = (np.einsum('ijk,ijk->ij', a[:, None] - v[jj], n[jj])/
          (dd+.02)).sum(1)/(1/(dd+.02)).sum(1)
    hid = (s_[b] < -.10).all(1)
    rim = np.sort(np.vstack([b[:, [0, 1]], b[:, [1, 2]], b[:, [2, 0]]]), 1)
    rim, c_ = np.unique(rim, axis=0, return_counts=True)
    h = b[hid]
    q_ = connected_components(
        coo_matrix((np.ones(len(h)*3), (h.ravel(), np.roll(h, -1, 1).ravel())),
                   shape=(len(a), )*2), directed=False)[1]
    low = np.unique(q_[np.intersect1d(rim[c_ == 1], h)])
    hid[hid] = np.isin(q_[h[:, 0]], low)
    b = b[
        ~hid]  # the foot of the ear inside the head is never seen: only what hangs together with the open rim of the foot (else a hole near the tip)
    A3 = np.linalg.norm(np.cross(a[b[:, 1]] - a[b[:, 0]], a[b[:, 2]] - a[b[:, 0]]),
                        axis=1)/2
    print('ear', s, 'hidden', int(hid.sum()), 'thinnest triangle %.6f cm2' % A3.min())
    uu, b = np.unique(b, return_inverse=True)
    b = b.reshape(-1, 3)
    a, m = a[uu], m[uu]
    # one clean sheet: no triangle without area, no loose crumbs
    A3 = np.linalg.norm(np.cross(a[b[:, 1]] - a[b[:, 0]], a[b[:, 2]] - a[b[:, 0]]),
                        axis=1)/2
    b = b[A3 > 2e-5]
    q_ = connected_components(
        coo_matrix((np.ones(len(b)*3), (b.ravel(), np.roll(b, -1, 1).ravel())),
                   shape=(len(a), )*2), directed=False)[1]
    b = b[q_[b[:, 0]] == np.argmax(np.bincount(q_[b[:, 0]]))]
    uu, b = np.unique(b, return_inverse=True)
    b = b.reshape(-1, 3)
    a, m = a[uu], m[uu]
    ins = (I[KD(e).query(a[b].mean(1))[1], 1] > .5)
    V.append(a)
    NN.append(m)
    FF.append(b + o)
    LL.append(np.where(ins, 12, 11) + 2*q)
    SRC.append(np.full(len(a), 1 + q))
    o += len(a)
    print('ear', s, len(e), '->', len(a), 'points', len(b), 'triangles, inside',
          int(ins.sum()))
P, F, L, Nn = np.vstack(V), np.vstack(FF), np.concatenate(LL), np.vstack(NN)
ed, fa, fb = adj()
for _ in range(12):  # smooth the line between inside and outside of the ears
    M = np.zeros((len(F), 15))
    np.add.at(M, (fa, L[fb]), 1)
    np.add.at(M, (fb, L[fa]), 1)
    b = M.argmax(1)
    k = (L > 10) & (M.max(1) >= 2) & (b != L)
    if not k.any():
        break
    L[k] = b[k]
for _ in range(4):
    for i in range(11, 15):  # and no crumbs
        k = (L[fa] == i) & (L[fb] == i)
        nc, q = connected_components(
            coo_matrix((np.ones(k.sum()), (fa[k], fb[k])), shape=(len(F), )*2),
            directed=False)
        m = L == i
        keep = np.argmax(np.bincount(q[m]))
        L[m & (q != keep)] = i + 1 if i % 2 else i - 1
print({
    n: int((L == 11 + i).sum())
    for i, n in enumerate(('earLout', 'earLin', 'earRout', 'earRin'))
})
k = (L[fa] != L[fb]) & (L[fa] > 10)
seam |= {tuple(e) for e in ed[k]}
np.savez('game/mesh.npz', v=P, f=F, n=Nn, part=L, src=np.concatenate(SRC), seam=np.array(
    sorted(seam)), names=np.array(PART + ['earLout', 'earLin', 'earRout', 'earRin']))
print('points', len(P), 'triangles', len(F), 'cut edges', len(seam),
      round(time.time() - t0, 1), 's')
