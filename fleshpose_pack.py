"""fleshpose_pack.py sit|lie|sleep: the outer muscles in a resting pose -> viewer/flesh-<pose>.bin (place u16x4, normal i8x4), same order as flesh.bin"""
import sys, json, io, contextlib, numpy as np
from scipy.spatial import cKDTree as KD

ps = sys.argv[1]
SRC = dict(sit='sit', lie='lie', sleep='curl')[ps]
sys.argv = ['pose.py', SRC]
with contextlib.redirect_stdout(io.StringIO()):
    import pose as m

J = json.load(open('viewer/flesh.json'))
nv = J['nv']
LO, HI = J['lo'], J['hi']
raw = open('viewer/flesh.bin', 'rb').read()
p = np.frombuffer(raw, '<u2', nv*4).reshape(-1, 4)[:, :3]/65535*(HI-LO) + LO
n = np.frombuffer(raw, 'i1', nv*4, nv*8).reshape(-1, 4)[:, :3]/127.
# work on the whole muscle surface, then thin it with the same map as flesh.bin
K = np.load('flesh-map.npz')
W = np.load('weights.npz')
p, f = K['v'], K['f']
ids, w = W['Flesh|i'], W['Flesh|w']
sv = np.load(SRC + '.npz')['pressed'].astype(float)
d = sv - m.deform(m.v, m.v, m.ids, m.w, m.U, 1)
dist, j = KD(m.v).query(p, k=6, workers=-1)
u = m.U[j].mean(1)
q = m.deform(p, p, ids, w, u, 1).astype(float)
near = np.linalg.norm(m.v[j] - np.array([0, -26.5, 29.2]), axis=2).min(1) < 4.5
q += d[j].mean(1)*(~near)[:, None]  # not at the lids
# tie each point to the six skin points above it: it keeps its depth under the posed skin
wt = 1/(dist+.05)
wt /= wt.sum(1, keepdims=True)
qs = np.zeros_like(q)
for k in range(6):
    jj = j[:, k]
    qs += wt[:, k:k +
             1]*(m.deform(p, m.v[jj], m.ids[jj], m.w[jj], m.U[jj], 1).astype(float) + d[jj])
print(ps, 'moved by the skin rule, cm: worst',
      round(float(np.linalg.norm(qs - q, axis=1)[~near].max()), 2))
q = np.where(near[:, None], q, qs)

def nor(v, f):
    t = v[f]
    c = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    N = np.stack([np.bincount(f.ravel(), np.repeat(c[:, k], 3), len(v)) for k in range(3)],
                 1)
    return N/(np.linalg.norm(N, axis=1, keepdims=True) + 1e-9)

N = nor(sv, m.f)
_, i = KD(sv).query(q, workers=-1)
h = ((q - sv[i])*N[i]).sum(1)
out = h > -.08
q -= N[i]*np.where(out & (h < 1.5), h + .08, 0)[:, None]  # keep the muscles under the skin
# no lifting over the bones here: in a folded pose parts of the surface face inwards, and hug.py blew up elbow and heel like balls
nn = nor(q, f)
cn = np.bincount(K['c'], minlength=nv)
th = lambda x: np.stack([np.bincount(K['c'], x[K['i'], k], nv)/cn for k in range(3)], 1)
q, nn = th(q), th(nn)
o = np.zeros(nv, [('p', '<u2', 4), ('n', 'i1', 4)])
o['p'][:, :3] = np.round(np.clip((q-LO)/(HI-LO), 0, 1)*65535)
o['p'][:, 3] = np.frombuffer(raw, '<u2', nv*4).reshape(-1, 4)[:, 3]
nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-9
o['n'][:, :3] = np.round(nn*127)
open(f'viewer/flesh-{ps}.bin', 'wb').write(o.tobytes())
print(ps, 'above the skin before %', round(100*out.mean(), 1), round(o.nbytes/1e6, 2),
      'MB lowest', q[:, 2].min().round(2))
