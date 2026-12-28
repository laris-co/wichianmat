"""grow.py: the 306 modelled bones of ยายสาย's kitten, each carried over to the joints and proportions of a grown cat -> adult-bones.npz
The kitten file it starts from is not given away, so this one is for reading; its result is."""
import numpy as np, json, os, re
from layout import *

R = os.path.dirname(os.path.abspath(__file__))
K = json.load(open(R + '/../kitten/rig/joints.json'))
Z = np.load(R + '/kitten-bones.npz')
names = [k[:-2] for k in Z.files if k.endswith('|v')]
V = {n: Z[n + '|v'] for n in names}
kj = lambda n: (A(*K[n]['head']), A(*K[n]['tail']))

def frame(a, b):
    e = b - a
    L = np.linalg.norm(e)
    e = e/L
    x = A(1, 0, 0)
    x -= e*x.dot(e)
    x /= np.linalg.norm(x)
    return np.array([x, e, np.cross(x, e)]), L

def carry(v, ka, kb, aa, ab, cx, cz, knots=None, mid=None):
    F, L = frame(ka, kb)
    G, M = frame(aa, ab)
    q = (v-ka)@F.T
    if mid is not None:
        q[:, 0] -= mid
    c = (cx+cz)/2
    t = q[:, 1]
    k = knots or [(-1, -c), (0, 0), (.27*L, .27*L*c), (.73*L, M - .27*L*c), (L, M),
                  (L + 1, M + c)]
    k = np.array(k)
    s = np.interp(t, k[:, 0], k[:, 1])
    return aa + np.c_[q[:, 0]*cx, s, q[:, 2]*cz]@G

SEG = {
    'scapula': ('scap', 30, 36),
    'upperarm': ('hum', 23, 24),
    'forearm': ('rad', 20, 20),
    'hand': ('hand', 17, 20),
    'toes_f': ('toesf', 17, 24),
    'thigh': ('fem', 18.5, 20),
    'shin': ('tib', 21, 21),
    'foot': ('foot', 17, 21),
    'toes_h': ('toesh', 17, 24)
}
B = json.load(open(R + '/bones.json'))
out = {}
axial = [f'C{i}' for i in range(1, 8)] + [f'T{i}' for i in range(1, 14)
                                          ] + [f'L{i}' for i in range(1, 8)] + ['Sacrum']
tail = [f'Cd{i}' for i in range(1, 23)]
cen = {n: (V[n].max(0) + V[n].min(0))/2 for n in axial + tail}
w = dict(C=1.22, T=1.08, L=1.92)
W = [w[n[0]] if n != 'Sacrum' else 3.5 for n in axial]
W[10 + 7 - 0] = 1.35
W[18] = 1.45
W[19] = 1.6
_u = spline(SPINE)[1][-1]
W[:7] = [sum(W[7:])*(_u/(_u-7.5) - 1)/7]*7
W[0] *= .80
W[1] *= 1.35
W[2] *= .97
W[3] *= .97
W[4] *= .97
W[5] *= .97
W[6] *= .97  # seven neck bones, 7.5 cm together: .29 of chest and loin, as in cats; the second is the longest
WT = [
    1.0, 1.0, 1.0, 1.05, 1.1, 1.2, 1.3, 1.35, 1.4, 1.4, 1.4, 1.35, 1.3, 1.3, 1.25, 1.2,
    1.15, 1.1, 1.05, 1., .95, .9
]
newc = {}

def lay(ns, wd, P, sx, sz, fill):
    c, u = spline(P)
    e = np.r_[0, np.cumsum(wd)]
    m = (e[1:] + e[:-1])/2/e[-1]*u[-1]
    tan = np.gradient(c, axis=0)
    kc = np.array([cen[n] for n in ns])
    kt = np.gradient(kc, axis=0)
    for i, n in enumerate(ns):
        p = A(0, np.interp(m[i], u, c[:, 0]), np.interp(m[i], u, c[:, 1]))
        t = A(0, np.interp(m[i], u, tan[:, 0]), np.interp(m[i], u, tan[:, 1]))
        t /= np.linalg.norm(t)
        k = A(0, *kt[i][1:])
        k /= np.linalg.norm(k)
        up, ku = A(0, -t[2], t[1]), A(0, -k[2], k[1])
        q = V[n] - cen[n]
        ln = np.ptp(q@k)
        L = wd[i]/e[-1]*u[-1]*fill
        sl = L/ln if n[0] != 'T' else 24.
        out[n] = p + np.outer(q[:, 0]*sx(n), A(1, 0, 0)) + np.outer(q@k*sl, t) + np.outer(
            q@ku*sz(n), up)
        newc[n] = (p, t, up)

sx = lambda n: 33 if n == 'C1' else {
    'C': 31,
    'T': 29,
    'L': 23,
    'S': 30
}[n[0]] if n[:2] != 'Cd' else 30
sz = lambda n: {'C': 29, 'T': 29, 'L': 27, 'S': 30}[n[0]] if n[:2] != 'Cd' else 26
lay(axial, W, SPINE, sx, sz, 1.12)
lay(tail, WT, TAIL, sx, sz, .99)
for i in range(1, 9):  # chevrons ride under their tail bone
    n = f'Chevron.{i:02}'
    c = f'Cd{i+3}'
    p, t, up = newc[c]
    q = V[n] - V[n].mean(0)
    out[n] = p - up*.55 - t*.45 + np.outer(q[:, 0]*26, A(1, 0, 0)) + np.outer(
        q[:, 1]*22, t) + np.outer(q[:, 2]*24, up)
# chest: rib r hangs from vertebra r; breastbone and cartilage follow the same map
hc = np.array([cen[f'T{i}'] for i in range(1, 14)])
ha = np.array([newc[f'T{i}'][0] for i in range(1, 14)])
ri = np.arange(1, 14)

def chest(p, r):
    h = np.c_[np.interp(r, ri, hc[:, 1]), np.interp(r, ri, hc[:, 2])]
    a = np.c_[np.interp(r, ri, ha[:, 1]), np.interp(r, ri, ha[:, 2])]
    dy, dz = p[:, 1] - h[:, 0], p[:, 2] - h[:, 1]
    z = dz*26.6
    ax = np.abs(p[:, 0])
    x = np.sign(p[:, 0])*np.where(ax < .02, ax*29, .58 + (ax-.02)*23.5)
    return np.c_[x, a[:, 0] + dy*24 - z*.24, a[:, 1] + z]

endy = []
for i in range(1, 10):
    v = V[f'Cartilage.{i:02}.L']
    endy.append(v[np.argsort(v[:, 0])[:12], 1].mean())
endy = np.array(endy)
for n in names:
    g = B[n]['g']
    if g == 'rib':
        out[n] = chest(V[n], np.full(len(V[n]), float(n[4:6])))
    elif g == 'sternum':
        out[n] = chest(V[n], np.interp(V[n][:, 1], endy, np.arange(1, 10)))
    elif g == 'cartilage':
        i = int(n[10:12])
        v = V[n]
        r = np.full(len(v), float(i))
        end = np.interp(v[:, 1], endy, np.arange(1, 10))
        if i <= 9:
            rib = V[f'Rib.{i:02}.L']
            x1 = np.abs(v[:, 0]).max()
            t = 1 - np.clip(np.abs(v[:, 0])/x1, 0, 1)
            r = r*(1-t) + end*t
        elif i < 13:
            t = np.clip((v[:, 1].max() - v[:, 1])/np.ptp(v[:, 1]), 0, 1)
            r = r - t*.9
        out[n] = chest(v, r)
# hip bones turn about the hip joint
kh = kj('thigh.L')[0]
a = np.radians(0)
for s, q in (('L', 1), ('R', -1)):
    v = V['Pelvis.' + s] - A(q*kh[0], kh[1], kh[2])
    h = J[s]['fem'][0]
    y = v[:, 1]*32
    z = v[:, 2]*30
    out['Pelvis.' + s] = np.c_[h[0] + v[:, 0]*24.5, h[1] + y*np.cos(a) - z*np.sin(a),
                               h[2] + y*np.sin(a) + z*np.cos(a)]
# limbs
for n in names:
    con = B[n]['con'][0][0]
    if '.' not in con or n in out:
        continue
    seg, s = con.rsplit('.', 1)
    if seg not in SEG or s not in 'LR':
        continue
    if n.startswith('Clavicle'):
        v = V[n]
        q = 1 if s == 'L' else -1
        c = v.mean(0)
        out[n] = A(q*2.0, -16.4, 20.7) + (v-c)*A(26, 26, 26)
        continue
    t, cx, cz = SEG[seg]
    ka, kb = kj(con)
    aa, ab = J[s][t]
    L = np.linalg.norm(kb - ka)
    M = np.linalg.norm(ab - aa)
    kn = None
    sg = 1 if s == 'L' else -1
    if seg == 'scapula':
        kn = [(-1, -36), (0, 0), (L, M), (L + 1, M + 36)]
    if seg == 'hand':
        kn = [(-1, -20), (0, 0), (.028, .55), (L - .008, M - .25), (L, M), (L + 1, M + 20)]
    if seg == 'foot':
        kn = [(-1, -24), (0, 0), (.066, 1.9), (L - .008, M - .25), (L, M), (L + 1, M + 20)]
    if seg in ('toes_f', 'toes_h'):
        kn = [(-1, -24), (0, 0), (L, M), (L + 1, M + 22)]
    out[n] = carry(V[n], ka, kb, aa, ab, cx, cz, kn)
for s, q in (('L', 1), ('R', -1)):
    v = V['Clavicle.' + s]
    out['Clavicle.' + s] = A(q*1.9, -15.3, 20.6) + (v - v.mean(0))*26

# skull: longer face, lower vault, smaller against the body
def skull(v):
    y = np.interp(v[:, 1], [-.80, -.741, -.60, -.50, -.258],
                  [-10.1, -8.95, -5.75, -4.0, .1])
    z0 = .86
    z = v[:, 2] - z0
    zz = np.where(z > 0, 2.75*np.tanh(z*15.5/2.75)*1.0, z*14.5)
    x = v[:, 0]*np.interp(v[:, 1], [-.75, -.6, -.5, -.26], [15.5, 16.0, 17, 18])
    a = np.radians(14)
    return np.c_[x, HEAD[1] + y*np.cos(a) - zz*np.sin(a)* -1* -1,
                 HEAD[2] + y*np.sin(a) + zz*np.cos(a)]

out = {n: v for n, v in out.items() if n not in ('Skull', 'Mandible')}
import skull as SK

EX = SK.build()
[out.__setitem__(n, v) for n, (v, f) in EX.items()]
# in a kitten the scapholunar is still three bones; in a grown cat they are one, so the wrist has seven (Reighard and Jennings, Fig. 51)
from sdf import Clay
for s in 'LR':
    P3 = [out.pop(f'{q}.{s}') for q in ('Scaphoid', 'Lunare', 'Centrale')]
    al = np.vstack(P3)
    g = Clay(al.min(0) - .4, al.max(0) + .4, .03)
    for p in P3:
        c = p.mean(0)
        u, _, vt = np.linalg.svd(p - c, full_matrices=False)
        vt = vt*np.sign(np.linalg.det(vt))
        g.ell(c, np.maximum(np.abs((p-c)@vt.T).max(0)*1.02, .08), .16, R=vt, pad=.4)
    v, fc = g.mesh()
    EX[f'Scapholunar.{s}'] = (v, fc)
    out[f'Scapholunar.{s}'] = v
FUSED = ('Scaphoid', 'Lunare', 'Centrale')
miss = [n for n in names if n not in out and not n.startswith(FUSED)]
print('bones', len(out), 'missing', miss)
# the front end of the breastbone lies about a centimetre before the point of the shoulder, higher than the rest of it; ribs, cartilage and collar bones go along
sm_ = lambda x: (lambda t: t*t*(3 - 2*t))(np.clip(x, 0, 1))
for n in out:
    if n.startswith(('Rib.', 'Sternum', 'Cartilage', 'Clavicle')):
        p = out[n]
        w = sm_((-9.5 - p[:, 1])/7.5)*sm_((23.5 - p[:, 2])/5.)
        out[n] = p + np.c_[0*w, 1.1*w, 1.5*w]
# the last bones of the tail are thin: at most half as wide as the skin round them
from scipy.spatial import cKDTree

tl_, _u = spline(TAIL)
tl_ = np.c_[np.zeros(len(tl_)), tl_]
K_ = cKDTree(tl_)
for i in range(15, 23):
    if f'Cd{i}' in out:
        d_, j_ = K_.query(out[f'Cd{i}'])
        r_ = np.interp(
            np.median(j_)/len(tl_), np.linspace(0, 1, 8),
            (1.85, 1.36, 1.02, .86, .74, .61, .46, .20))
        out[f'Cd{i}'] = tl_[j_] + (out[f'Cd{i}'] - tl_[j_])*min(1, .5*r_/d_.max())
d = {}
for n in out:
    d[n + '|v'] = out[n].astype('f4')
    d[n + '|f'] = EX[n][1] if n in EX else Z[n + '|f']
np.savez_compressed(R + '/adult-bones.npz', **d)
al = np.vstack(list(out.values()))
print('box', al.min(0).round(1), al.max(0).round(1))
ln = lambda n: round(float(np.linalg.norm(np.ptp(out[n], axis=0))), 1)
print({
    n: ln(n)
    for n in ('Skull', 'Scapula.L', 'Humerus.L', 'Radius.L', 'Ulna.L', 'Pelvis.L',
              'Femur.L', 'Tibia.L')
})
