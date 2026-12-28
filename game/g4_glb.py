"""g4_glb.py: everything into one plain glTF 2.0 file: skin with painted coat, eyes, whiskers, one skeleton without any scale, clips on the spot.
Run from the folder of the cat: game/gpy.sh game/g4_glb.py <out.glb>   Metres, Y up, looks along +Z, stands on 0, 30 cm at the shoulder.
Hair data for the game's fur, four numbers for every point in _FUR: x y z = from the skin to the tips of the hairs, in metres (the outermost shell stands at point + xyz),
w = how much sky the skin sees, 0..1. One attribute only: Blender 4.5 reads a file with several extra attributes of different kinds wrongly, every other time."""
import sys, os, io, json, struct, time, contextlib

R0 = os.getcwd()
sys.path.insert(0, R0)
import numpy as np
from scipy.spatial import cKDTree as KD
from scipy.spatial.transform import Rotation as RO
from PIL import Image
from layout import *
import gait, run, jump
from gait import IX, SEG

OUT = sys.argv[1]
t0 = time.time()
A = np.array
Z = np.load('game/mesh.npz')
v, f, n, src, part = [Z[k] for k in ('v', 'f', 'n', 'src', 'part')]
uv = np.load('game/uv.npz')['uv']
FZ = np.load('skin.npz')
WG = np.load('weights.npz')
S = np.load('strands.npz')
sm = lambda x, a=0., b=1.: (lambda t: t*t*(3 - 2*t))(np.clip((x-a)/(b-a), 0, 1))
# ---- joints: name, parent, where it turns (standing cat, cm)
sc_, _ = spline(SPINE, 240)
tl_, _ = spline(TAIL, 240)
NS = 239
C = np.vstack([sc_, tl_[1:]])
NC = len(C)
iy = lambda y: int(np.argmin(np.abs(sc_[:, 0] - y)))
TR = [('hips', 13.1), ('spine1', 7.5), ('spine2', 2.5), ('spine3', -2.5), ('spine4', -7.),
      ('chest', -10.6), ('neck1', -14.4), ('neck2', -16.8)]
TU = (.05, .17, .30, .43, .56, .69, .82, .94)
JN = ['root'] + [a for a, _ in TR
                 ] + ['head', 'ear.L', 'ear.R'] + [f'tail{i+1}' for i in range(8)] + [
                     a + '.' + s for s in 'LR'
                     for a in ('scapula', 'humerus', 'radius', 'hand', 'toesF', 'femur',
                               'tibia', 'foot', 'toesH')
                 ] + ['lid.L', 'lid.R']
ID = {a: i for i, a in enumerate(JN)}
PA = {
    'root': None,
    'hips': 'root',
    'head': 'neck2',
    'ear.L': 'head',
    'ear.R': 'head',
    'lid.L': 'head',
    'lid.R': 'head',
    'tail1': 'hips'
}
[PA.__setitem__(b, a) for (a, _), (b, _) in zip(TR, TR[1:])]
[PA.__setitem__(f'tail{i+1}', f'tail{i}') for i in range(1, 8)]
SEGN = dict(scap='scapula', hum='humerus', rad='radius', hand='hand', toesf='toesF',
            fem='femur', tib='tibia', foot='foot', toesh='toesH')
for s in 'LR':
    PA.update({
        f'scapula.{s}': 'chest',
        f'humerus.{s}': f'scapula.{s}',
        f'radius.{s}': f'humerus.{s}',
        f'hand.{s}': f'radius.{s}',
        f'toesF.{s}': f'hand.{s}',
        f'femur.{s}': 'hips',
        f'tibia.{s}': f'femur.{s}',
        f'foot.{s}': f'tibia.{s}',
        f'toesH.{s}': f'foot.{s}'
    })
ST = {a: iy(y) for a, y in TR}
ST.update({f'tail{i+1}': NS + int(round(u*(NC-1-NS))) for i, u in enumerate(TU)})
PV = {'root': A([0, 0, 0.])}
for a, i in ST.items():
    PV[a] = A([0, *C[i]])
PV['head'] = A(HEAD, float)
for s in 'LR':
    j = J[s]
    for a, b in SEGN.items():
        PV[f'{b}.{s}'] = A(j[a][0], float)
    e = FZ[f'ear{s}v'].astype(float)
    k = e[:, 2] < np.quantile(e[:, 2], .18)
    PV[f'ear.{s}'] = e[k].mean(0)
    PV[f'lid.{s}'] = A(FZ['eye']['LR'.index(s)], float)
# ---- weights: the fine skin's, trunk and tail share spread over their joints; four a point
_, j = KD(FZ['v']).query(v, k=6, workers=-1)
W = np.zeros((len(v), len(JN)))
ids, ww = WG['body|i'][j], WG['body|w'][j].astype(float)
TK = [(ST[a], ID[a]) for a in ST]
TK.sort()
si = A([a for a, _ in TK], float)
sj = [b for _, b in TK]
i_ = KD(C).query(v[:, 1:])[1].astype(float)
yy = np.interp(-v[:, 1], -sc_[::-1, 0], np.arange(NS, -1, -1))
lo_ = (v[:, 2] < 21.5) & (v[:, 1] < 14.8)
U = np.where(lo_, np.where(v[:, 1] > -14.3, yy, iy(-14.3)),
             i_)  # where along the spine a point belongs
ed = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0)
dg = np.bincount(ed.ravel(), minlength=len(v))
for _ in range(10):
    U = .4*U + .6*(np.bincount(ed[:, 0], U[ed[:, 1]], len(v)) +
                   np.bincount(ed[:, 1], U[ed[:, 0]], len(v)))/np.maximum(dg, 1)
q = np.clip(np.searchsorted(si, U) - 1, 0, len(si) - 2)
t = sm((U - si[q])/(si[q + 1] - si[q]))
trunk = np.zeros_like(W)
r_ = np.arange(len(v))
sj = A(sj)
trunk[r_, sj[q]] += 1 - t
trunk[r_, sj[q + 1]] += t
for a in range(ids.shape[1]):
    for b in range(ids.shape[2]):
        w_ = ww[:, a, b]/ids.shape[1]
        g = ids[:, a, b]
        m = g == 0
        W[m] += trunk[m]*w_[m, None]
        m = g > 0
        for i_s in np.unique(g[m]):
            k = g == i_s
            nm = SEG[i_s]
            W[k, ID['head'] if nm == 'head' else ID[SEGN[nm[:-1]] + '.' + nm[-1]]] += w_[k]
for q_, s in enumerate('LR'):
    k = src == 1 + q_
    h = np.linalg.norm(v[k] - PV[f'ear.{s}'], axis=1)
    w_ = sm(h, .8, 2.6)
    W[k] = 0
    W[k, ID['head']] = 1 - w_
    W[k, ID[f'ear.{s}']] = w_
o = np.argsort(-W, 1)[:, :4]
w4 = np.take_along_axis(W, o, 1)
lost = 1 - w4.sum(1)
w4 /= w4.sum(1, keepdims=True)
print('weights: share cut off by the limit of four, worst', round(float(lost.max()), 3),
      'mean', round(float(lost.mean()), 4))

# ---- clips: for every joint and key a turn R and the shift that carries the standing cat's points along
def mat(c, s, ty, tz, tx=0.):
    r = np.eye(4)
    r[1, 1] = c
    r[1, 2] = -s
    r[2, 1] = s
    r[2, 2] = c
    r[:3, 3] = (tx, ty, tz)
    return r

def seg(T, D):
    for nm, i in IX.items():
        if nm == 'body':
            continue
        D['head' if nm == 'head' else SEGN[nm[:-1]] + '.' + nm[-1]] = mat(*T[i])

def frame(kind, fr):
    D = {'root': np.eye(4)}
    if kind == 'walk':
        T, _, _ = gait.pose(fr)
        seg(T, D)
        for a, i in ST.items():
            u = max(0., (i-NS)/(NC-1-NS))
            dx, dz = gait.sway(C[i, 0], u, fr)
            D[a] = mat(1, 0, 0, float(dz), float(dx))
    else:
        G = {'run': run, 'jump': jump}[kind]
        T, _, _ = G.pose(fr)
        seg(T, D)
        for a, i in ST.items():
            u = max(0., (i-NS)/(NC-1-NS))
            D[a] = mat(*[float(x) for x in G.affine(A(C[i, 0]), A(C[i, 1]), A(u), fr)])
    for s in 'LR':
        D[f'ear.{s}'] = D[f'lid.{s}'] = D['head']
    return D

def about(p, ax, deg):
    r = np.eye(4)
    r[:3, :3] = RO.from_rotvec(np.radians(deg)*A(ax, float)).as_matrix()
    r[:3, 3] = p - r[:3, :3]@p
    return r

def tl(x, y, z):
    r = np.eye(4)
    r[:3, 3] = (x, y, z)
    return r

POSESRC = open('pose.py').read()
pa_ = POSESRC.index("if 'plan' in sys.argv:")

def resting(name):
    old = sys.argv
    sys.argv = ['pose.py', name, 'quick']
    ns = {'__name__': 't', '__file__': R0 + '/pose.py'}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(POSESRC[:pa_], 'pose.py', 'exec'), ns)
    sys.argv = old
    D = {'root': np.eye(4)}
    for nm, i in IX.items():
        if nm == 'body':
            continue
        r = np.eye(4)
        r[:3] = ns['AF'][i]
        D['head' if nm == 'head' else SEGN[nm[:-1]] + '.' + nm[-1]] = r
    m, off = ns['M'], ns['off']
    for a, i in ST.items():
        r = np.eye(4)
        r[:3, :3] = m[i]
        r[:3, 3] = off[i]
        D[a] = r
    for s in 'LR':
        D[f'ear.{s}'] = D[f'lid.{s}'] = D['head']
    return D

KIDS = {a: [b for b in JN if PA.get(b) == a] for a in JN}
# ---- lids: a thin shell for each eye, on a joint of its own. Open, it lies inside the brow; turned down by SHUT degrees it fills the opening
er = float(FZ['er'])
GZ = (13., .25)
h_, R_ = .20*er, .90*er

def gaze(s):
    w = A(head(s*np.sin(np.radians(GZ[0])), np.cos(np.radians(GZ[0])), GZ[1])) - A(
        head(0, 0, 0))
    w /= np.linalg.norm(w)
    up = A([0, 0, 1.]) - w*w[2]
    up /= np.linalg.norm(up)
    return w, up, np.cross(up, w)

ball = lambda z: np.maximum(
    er, h_*z + np.sqrt(np.maximum(R_*R_ - h_*h_*(1 - z*z), 0))
)  # how far the front of the eye stands from its centre, z = cosine from the gaze

def crossings(c, D):
    """distances at which rays from c in the directions D cut the skin"""
    T = v[f] - c
    T = T[np.linalg.norm(T, axis=2).min(1) < 9]
    a = T[:, 0]
    e1, e2 = T[:, 1] - a, T[:, 2] - a
    g = np.cross(-a, e1)
    eg = (e2*g).sum(1)
    out = []
    for d in D:
        h = np.cross(d, e2)
        q = (e1*h).sum(1)
        i = 1/np.where(np.abs(q) > 1e-12, q, np.inf)
        p = i*(-a*h).sum(1)
        r = i*(g@d)
        k = i*eg
        out.append(np.sort(k[(p >= -1e-9) & (r >= -1e-9) & (p + r <= 1 + 1e-9) & (k > 0)]))
    return out

LID = {}
for s_, s in ((1, 'L'), (-1, 'R')):
    w, up, xx = gaze(s_)
    c = PV[f'lid.{s}']
    way = lambda a, b: np.sin(np.radians(a))[..., None]*xx*s_ + np.cos(
        np.radians(a))[..., None]*(np.sin(np.radians(b))[..., None]*up + np.cos(
            np.radians(b))[..., None]*w)  # a: toward the ear, b: up, degrees from the gaze
    aa, bb = np.arange(-50., 86, 5), np.arange(-48., 40, 1)
    op_ = A([
        len(r := q[q > .94*er]) % 2 == 0 and not (r < 1.9*er).any()
        for q in crossings(c,
                           way(*np.meshgrid(aa, bb, indexing='ij')).reshape(-1, 3))
    ]).reshape(len(aa), len(bb))
    lim = []

    def gap(k):
        r = np.flatnonzero(np.diff(np.r_[0, op_[k].astype(int), 0])).reshape(-1, 2)
        i, j = max(r.tolist(), key=lambda q: q[1] - q[0], default=(0, 0))
        return (aa[k], bb[i] - .5, bb[j - 1] + .5) if j - i >= 4 else None

    for step in (-1, 1):  # from the middle outward, column by column, until the lids meet
        k = 12 if step > 0 else 11
        while gap(k):
            lim.append(gap(k))
            k += step
    lim.sort()
    lim = A(lim)
    a = np.linspace(lim[0, 0] - 6, lim[-1, 0] + 6, 17)
    lo, hi = np.interp(a, lim[:, 0], lim[:, 1]), np.interp(a, lim[:, 0], lim[:, 2])
    B = np.stack([lo - 5, lo - .5, lo + 1.5, lo + 4.5] +
                 [lo + 4.5 + (hi+6-lo-4.5)*k/6 for k in range(1, 7)], 1)
    d = way(np.repeat(a[:, None], 10, 1), B)
    P = c + d*(ball(d@w) + .04*er)[..., None]
    LID[s] = dict(P=P.reshape(-1, 3), lim=lim, axis=xx, high=float((hi - lo).max()))
SHUT = max(q['high'] for q in LID.values()) + 11

def lid(D, k):
    return {
        **D,
        **{
            f'lid.{s}': D[f'lid.{s}']@about(PV[f'lid.{s}'], LID[s]['axis'], SHUT*k)
            for s in 'LR'
        }
    } if k else D  # k: 0 open, 1 shut

def below(a):
    return [a] + [c for b in KIDS[a] for c in below(b)]

def life(D0, t, T, standing=False, amount=1.):
    """a breathing, looking, tail-swaying cat: small turns laid over a resting pose; t 0..1 through the loop, so the end meets the beginning"""
    D = {a: m.copy() for a, m in D0.items()}
    w = 2*np.pi*t
    p = lambda a: D[a][:3, :3]@PV[a] + D[a][:3, 3]
    br = np.sin(2*w)*amount
    if standing:  # the chest rises a little with every breath; the legs give so the paws stay
        for a, k in (('spine2', .25), ('spine3', .7), ('spine4', 1.), ('chest', 1.),
                     ('neck1', 1.), ('neck2', 1.)):
            D[a] = tl(0, 0, .10*br*k)@D[a]
        D['head'] = tl(0, 0, .10*br)@D['head']
        for s in 'LR':
            j = J[s]
            D[f'scapula.{s}'] = tl(0, 0, .10*br)
            a0, b0 = map(gait.yz, j['hum'])
            c0 = gait.yz(j['rad'][1])
            a1 = a0 + [0, .10*br]
            l1, l2 = np.linalg.norm(b0 - a0), np.linalg.norm(c0 - b0)
            b1, c1, _ = gait.ik2(a1, c0, l1, l2, 1)
            for nm, h0, h1, e0, e1 in (('humerus', a0, a1, b0, b1), ('radius', b0, b1, c0,
                                                                     c1)):
                th = gait.ang(e1 - h1) - gait.ang(e0 - h0)
                r = gait.R(th)
                q = h1 - r@h0
                D[f'{nm}.{s}'] = mat(r[0, 0], r[1, 0], q[0], q[1])
    else:
        q0 = p('neck1')
        [D.__setitem__(a,
                       about(q0, (1, 0, 0), -.5*br)@D[a])
         for a in below('neck1')]  # the neck lifts a touch with every breath
    # the head looks slowly from side to side, the neck carries a third of it
    hp = p('neck2')
    yaw = (5.5*np.sin(w) + 2.0*np.sin(2*w + .6) - 2.0*np.sin(.6))*amount
    nod = (1.3*np.sin(w + 1.1) - 1.3*np.sin(1.1) + .5*br)
    for a in below('neck2'):
        D[a] = about(hp, (0, 0, 1), yaw*.35)@D[a]
    hp = p('head')
    for a in below('head'):
        D[a] = about(hp, (1, 0, 0), nod)@about(hp, (0, 0, 1), yaw*.65)@D[a]
    for s, t1 in (('L', .38), ('R', .71)):  # each ear flicks once
        k = np.exp(-((t-t1)/.018)**2) - .5*np.exp(-((t-t1-.035)/.02)**2)
        q = 1 if s == 'L' else -1
        ep = p(f'ear.{s}')
        D[f'ear.{s}'] = about(ep, (0, 0, 1), -q*14*k)@about(ep,
                                                            (0, 1, 0), q*5*k)@D[f'ear.{s}']
    return lid(D, {33: .0, 34: 1., 35: .4}.get(round(t*60), 0))  # and the eyes blink once

def tailsway(D, t, ax, amp, first=1):
    for i in range(first, 9):
        a = f'tail{i}'
        q = D[a][:3, :3]@PV[a] + D[a][:3, 3]
        k = amp*(i/8)**.7*(np.sin(2*np.pi*t - .55*i) - np.sin(-.55*i))
        for b in below(a):
            D[b] = about(q, ax, k)@D[b]
    return D

REST = {'root': np.eye(4), **{a: np.eye(4) for a in JN}}
CL = {}
CL['idle'] = (5., [
    tailsway(life(REST, k/60, 5., standing=True), k/60, (0, 0, 1), 4.2) for k in range(61)
])
CL['walk'] = (26/30, [frame('walk', k % 26) for k in range(27)])
CL['run'] = (26/60, [frame('run', k % 26) for k in range(27)])
CL['jump'] = (52/30, [frame('jump', k % 52) for k in range(53)])

def quiet(name, amt=1., tail=2.2, first=6):
    D0 = resting(name)
    return [
        tailsway(life(D0, k/60, 5., amount=amt), k/60, (0, 0, 1), tail, first=first)
        for k in range(61)
    ]

CL['sit'] = (5., quiet('sit', .8))
CL['lie'] = (5., quiet('lie', .7))
CL['sleep'] = (5., [lid(resting('curl'), 1.)]*2)

# ---- nothing sinks into the floor: a paw that would go under it is pushed up into its wrist, a resting cat is lifted until at most 5 mm lie in the carpet
def low_of(D, sel):
    M = np.stack([D[a] for a in JN])
    X = np.c_[v[sel], np.ones(len(sel))]
    return float(np.einsum('nk,nkij,nj->ni', w4[sel], M[o[sel]], X)[:, 2].min())

dom = o[:, 0]
PAW = {
    (s, k): np.nonzero(np.isin(dom, [ID[a + '.' + s], ID[b + '.' + s]]))[0]
    for s in 'LR'
    for k, (a, b) in (('f', ('toesF', 'hand')), ('h', ('toesH', 'foot')))
}

def settle(fr, rest=False):
    if rest:
        h = max(0., -min(low_of(D, np.arange(len(v))) for D in fr[::12]) - .5)
        return [{a: tl(0, 0, h)@m for a, m in D.items()} for D in fr] if h else fr
    out = []
    for D in fr:
        D = dict(D)
        for (s, k), sel in PAW.items():
            a, b = ('toesF', 'hand') if k == 'f' else ('toesH', 'foot')
            for _ in range(3):
                h = -.05 - low_of(D, sel)
                if h <= .01:
                    break
                D[f'{a}.{s}'] = tl(0, 0, h)@D[f'{a}.{s}']
                D[f'{b}.{s}'] = tl(0, 0, .6*h)@D[f'{b}.{s}']
        out.append(D)
    return out

for k_c in CL:
    CL[k_c] = (CL[k_c][0], settle(CL[k_c][1], k_c in ('lie', 'sleep', 'sit')))
# ---- to the file's axes: x, z, -y in metres
wi = (np.abs(v[:, 0]) < 2.2) & (v[:, 1] > -11.5) & (v[:, 1] < -8.)
SC = .30/(v[wi][:, 2].max() + .4)
K_ = .01*0 + SC
Q3 = A([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)
to = lambda p: (p@Q3.T)*K_
print('shoulder height', round(float(v[wi][:, 2].max()), 2), 'cm of skin; scale',
      round(SC*100, 4), '-> 30 cm with fur; lowest point', round(float(v[:, 2].min()), 2),
      'cm')
ground = -v[:, 2].min()*0
piv = A([to(PV[a]) for a in JN])
par = [ID[PA[a]] if PA[a] else -1 for a in JN]

def tracks(fr):
    G_ = np.zeros((len(fr), len(JN), 4, 4))
    for k, D in enumerate(fr):
        for i, a in enumerate(JN):
            m = D[a]
            r = Q3@m[:3, :3]@Q3.T
            G_[k, i, :3, :3] = r
            G_[k, i, :3, 3] = to(m[:3, :3]@PV[a] + m[:3, 3])
            G_[k, i, 3, 3] = 1
    q = np.zeros((len(fr), len(JN), 4))
    p = np.zeros((len(fr), len(JN), 3))
    for i in range(len(JN)):
        if par[i] < 0:
            L = G_[:, i]
        else:
            L = np.linalg.inv(G_[:, par[i]])@G_[:, i]
        q[:, i] = RO.from_matrix(L[:, :3, :3]).as_quat()
        p[:, i] = L[:, :3, 3]
    for k in range(1, len(fr)):
        fl = (q[k]*q[k - 1]).sum(1) < 0
        q[k][fl] *= -1
    return G_, q, p

# ---- points split where the colour map is cut
key = np.c_[f.ravel(), np.round(uv.reshape(-1, 2)*16384).astype(int)]
_, fi, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
vi = f.ravel()[fi]
T_ = uv.reshape(-1, 2)[fi]
F_ = inv.ravel().reshape(-1, 3)
print('points in the file', len(vi), 'triangles', len(F_))
# ---- hair data
NO = int(S['nouter'])
H = S['Fur'][:NO*6].reshape(-1, 6, 3)
L = np.zeros(len(v))
FL = np.zeros((len(v), 3))
LIFT = np.zeros(len(v))

def hairs(H, m):
    d, j = KD(H[:, 0]).query(v[m], k=40, workers=-1)
    D = (H[j, -1] - H[j, 0]).astype(float)
    near = np.clip(1 - (d-.10)/.18, 0, 1)
    w = near.sum(1)
    e = 1e-9
    mid = H[j, 1:].astype(float) - H[j, :1]
    lift = (np.einsum('ijkl,il->ijk', mid, n[m]).max(2)*near).sum(1)/(w+e)
    ln = (np.linalg.norm(D, axis=2)*near).sum(1)/(w+e)
    mv = (D*near[..., None]).sum(1)/(w[:, None] + e)
    cover = np.clip(w/8, 0, 1)
    return lift*cover, ln*cover, mv*cover[:, None]

m = np.nonzero(src == 0)[0]
LIFT[m], L[m], FL[m] = hairs(H, m)
for q_, s in enumerate('LR'):
    m = np.nonzero(src == 1 + q_)[0]
    LIFT[m], L[m], FL[m] = hairs(S['Ear' + s].reshape(-1, 6, 3), m)
tang = FL - n*(FL*n).sum(1, keepdims=True)
fur = np.clip(LIFT/.44, 0, 1.4)
flow = tang/np.maximum(.88*fur, .05)[:, None]
g = np.linalg.norm(flow, axis=1)
flow *= np.minimum(1, 1/np.maximum(g, 1e-9))[:, None]
nb = lambda x: np.stack([
    np.bincount(ed[:, 0], x[ed[:, 1], c], len(v)) + np.bincount(ed[:, 1], x[ed[:, 0], c],
                                                                len(v))
    for c in range(x.shape[1])
], 1)/np.maximum(dg, 1)[:, None]
for _ in range(3):
    flow = .5*flow + .5*nb(flow)
    flow -= n*(flow*n).sum(1, keepdims=True)
    fur = np.where(fur > .03, .6*fur + .4*nb(fur[:, None])[:, 0], fur)
cr = lambda x: np.cross(x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]])
base = cr(v)
first = None
floor = np.minimum(fur, .19/.44)*(
    L > .12
)  # wherever there is a coat it stays at least 1.9 mm thick (shorter than 1.2 mm a viewer draws no hair: that made grey patches); a fold gives way by laying the hair flatter
for it in range(80):  # the outermost layer of fur must not fold over itself
    top = v + (n*.44 + flow*.88)*fur[:, None]
    c = cr(top)
    bad = (c*base).sum(1) < .06*np.linalg.norm(c, axis=1)*np.linalg.norm(base, axis=1)
    first = int(bad.sum()) if first is None else first
    if not bad.any():
        break
    hit = np.zeros(len(v))
    hit[f[bad].ravel()] = 1
    hit = np.maximum(hit, .6*(nb(hit[:, None])[:, 0] > 0))
    flow *= (1 - .30*hit)[:, None]
    fur = np.maximum(fur*(1 - .05*hit), floor)
print(
    'fur: thickness of the coat, cm: middle %.2f, 95 %% %.2f; hair length %.2f; folded triangles %d -> %d after %d rounds'
    % (np.median(fur[src == 0]*.44), np.quantile(fur*.44, .95), np.median(
        L[src == 0]), first, int(bad.sum()), it))
cen = v[f].mean(1)
fa = np.linalg.norm(base, axis=1)/2
fnn = base/np.maximum(2*fa, 1e-9)[:, None]
g = np.floor(cen/1.1).astype(int)
_, c_ = np.unique(np.c_[g, np.round(fnn*1.2).astype(int)], axis=0, return_inverse=True)
c_ = c_.ravel()
sA = np.bincount(c_, fa)
sP = np.stack([np.bincount(c_, cen[:, k]*fa) for k in range(3)], 1)/sA[:, None]
sN = np.stack([np.bincount(c_, fnn[:, k]*fa) for k in range(3)], 1)/sA[:, None]
op = np.ones(len(v))
for a in range(0, len(v), 1500):  # patches of skin near by hide a part of the sky
    d = sP[None] - v[a:a + 1500, None] - .25*n[a:a + 1500, None]
    r2 = (d*d).sum(2) + .05
    r = np.sqrt(r2)
    u = np.clip(np.einsum('ijk,ik->ij', d, n[a:a + 1500])/r, 0, 1)
    e = np.clip(-np.einsum('ijk,jk->ij', d, sN)/r, 0, 1)
    op[a:a + 1500] = 1 - np.clip(
        (sA*u*e/(np.pi*r2 + sA)*np.clip(1 - r/9., 0, 1)*1.15).sum(1), 0, .85)
print('sky quantiles', np.quantile(op, [0, .02, .1, .25, .5, .9]).round(2))
# ---- face: eyes and whiskers, ride on the head
EV, EN, ET, EF = [], [], [], []
no = 0
for i, s in enumerate((1, -1)):
    w, up, xx = gaze(s)
    a, b = np.meshgrid(np.linspace(0, np.radians(76), 10), np.linspace(0, 2*np.pi, 29))
    X, Y, Zz = (np.sin(a)*np.cos(b)).ravel(), (np.sin(a)*
                                               np.sin(b)).ravel(), np.cos(a).ravel()
    d = X[:, None]*xx + Y[:, None]*up + Zz[:, None]*w
    rad = ball(Zz)
    P = A(FZ['eye'][i], float) + d*rad[:, None]
    r = (np.arange(28)[:, None]*10 + np.arange(9)[None]).ravel()
    EF.append(np.r_[np.c_[r, r + 10, r + 1], np.c_[r + 1, r + 10, r + 11]] + no)
    EV.append(P)
    EN.append(d)
    ET.append(np.c_[X/.98*.5 + .5, .5 - Y/.98*.5])
    no += len(P)
ef = np.vstack(EF)
q = cr_ = np.linalg.norm(
    np.cross(
        np.vstack(EV)[ef[:, 1]] - np.vstack(EV)[ef[:, 0]],
        np.vstack(EV)[ef[:, 2]] - np.vstack(EV)[ef[:, 0]]), axis=1) > 1e-6
ef = ef[q]
ev, en, et = np.vstack(EV), np.vstack(EN), np.vstack(ET)
fl_ = (np.cross(ev[ef[:, 1]] - ev[ef[:, 0]], ev[ef[:, 2]] - ev[ef[:, 0]])*
       en[ef[:, 0]]).sum(1) < 0
ef[fl_] = ef[fl_][:, ::-1]
WV, WN, WF = [], [], []
no = 0
for c in S['Whiskers'].reshape(-1, 8, 3).astype(float):
    c = c[[0, 1, 2, 4, 5, 7]]
    m = len(c)
    for i, x in enumerate(c):
        d = c[min(i + 1, m - 1)] - c[max(i - 1, 0)]
        d /= np.linalg.norm(d)
        a = np.cross(d, [0, 0, 1.])
        a /= np.linalg.norm(a) + 1e-9
        b = np.cross(a, d)
        r = .022*(1 - .85*i/(m-1))
        for g in (0, 2.094, 4.189):
            u = a*np.cos(g) + b*np.sin(g)
            WV.append(x + r*u)
            WN.append(u)
        if i:
            WF += [
                t for k in range(3) for t in ((no - 3 + k, no - 3 + (k+1) % 3, no + k),
                                              (no - 3 + (k+1) % 3, no + (k+1) % 3, no + k))
            ]
        no += 3
wv, wn, wf = A(WV), A(WN), A(WF)
fl_ = (np.cross(wv[wf[:, 1]] - wv[wf[:, 0]], wv[wf[:, 2]] - wv[wf[:, 0]])*
       wn[wf[:, 0]]).sum(1) < 0
wf[fl_] = wf[fl_][:, ::-1]
LV, LN, LT, LF, LJ, LH, LW, LO = [], [], [], [], [], [], [], []
k = (np.arange(16)[:, None]*10 + np.arange(9)[None]).ravel()
g = np.r_[np.c_[k, k + 10, k + 1], np.c_[k + 1, k + 10, k + 11]]
for s in 'LR':
    P, c = LID[s]['P'], PV[f'lid.{s}']
    up_ = np.cross(P[g[:, 1]] - P[g[:, 0]], P[g[:, 2]] - P[g[:, 0]])
    F = g if (up_*(P[g[:, 0]] - c)).sum() > 0 else g[:, ::-1]
    up_ = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    N_ = np.stack(
        [np.bincount(F.ravel(), np.repeat(up_[:, k], 3), len(P)) for k in range(3)], 1)
    N_ /= np.linalg.norm(N_, axis=1, keepdims=True)
    M = about(c, LID[s]['axis'], -SHUT)[:3]
    X = P@M[:, :3].T + M[:, 3]
    d = X - c
    r = np.linalg.norm(d, axis=1)
    out = sum(1 for q, r_ in zip(crossings(c, d/r[:, None]), r) if not (q > r_).any())
    w, up, xx = gaze(1 if s == 'L' else -1)
    z = (xx*(1 if s == 'L' else -1)*.8 + up*.45)[None]
    N1 = N_@M[:, :3].T
    z = np.repeat(z@M[:, :3].T, len(P), 0)
    z -= N1*(z*N1).sum(1, keepdims=True)
    row = np.tile(np.arange(10), 17)
    col_ = np.repeat(np.arange(17), 10)
    LV.append(X)
    LN.append(N1)
    LT.append(np.c_[(8 + 72*col_/16)/2048, (8 + 48*row/9)/2048])
    LF.append(F + 170*len(LJ))
    LJ.append(np.tile([ID[f'lid.{s}'], 0, 0, 0], (len(P), 1)))
    LH.append(A([0, 0, 0, .05, .10, .13, .13, .13, .13, .13])[row])
    LW.append(.7*z/np.linalg.norm(z, axis=1, keepdims=True))
    LO.append(A([.25, .25, .3, .6, .8, .9, .9, .9, .9, .85])[row])
    print(
        f'lid {s}: the gap runs from {LID[s]["lim"][0,0]:.0f} to {LID[s]["lim"][-1,0]:.0f} degrees and is up to {LID[s]["high"]:.0f} high; turns by {SHUT:.0f}; points of the open lid outside the skin: {out}'
    )

def eyepicture(N=512):
    rg = np.random.default_rng(4)
    x = (np.arange(N) + .5)/N*2 - 1
    X, Y = np.meshgrid(x*.98, -x*.98)
    r = np.hypot(X, Y)/.80
    a = np.arctan2(Y, X)
    l = lambda h: A([((int(h[i:i + 2], 16)/255 + .055)/1.055)**2.4 for i in (1, 3, 5)])
    ks = [(.26, '#363f49'), (.36, '#566680'), (.50, '#7690b1'), (.66, '#8ca6c4'),
          (.80, '#6d88ab'), (.91, '#435a7c'), (.965, '#1b2433'), (1.0, '#0a0c12')]
    col = np.stack(
        [np.interp(r, [k for k, _ in ks], [l(c)[i] for _, c in ks]) for i in range(3)], 2)
    fib = sum(rg.normal()*np.cos(k*a + rg.uniform(0, 6.28) + rg.normal()*1.2*r)
              for k in range(18, 95))/9.
    fib2 = sum(rg.normal()*np.cos(k*a + rg.uniform(0, 6.28) + rg.normal()*2.*r)
               for k in range(5, 18))/5.
    v_ = np.clip(1 + .24*fib + .10*fib2, .5, 1.6)*np.interp(
        -Y, [-.6, .42], [.5, 1.05])*np.interp(X*.5 - Y*.86*1., [.08, .66], [.94, 1.3])
    col *= v_[..., None]
    pu = (np.abs(X)/.235)**2 + (np.abs(Y)/.325)**2
    k = np.clip((pu-.9)/.22, 0, 1)
    k = (k*k*(3 - 2*k))[..., None]
    col = col*k + A([.0025, .002, .002])*(1-k)
    hx, hy = X + .17, Y - .255
    d = np.hypot(np.maximum(np.abs(hx) - .055, 0), np.maximum(np.abs(hy) - .058, 0))
    hl = np.clip(1 - (d-.022)/.016, 0, 1)[..., None]
    col = col*(1-hl) + A([.95, .97, 1.])*hl
    hx, hy = X - .30, Y + .36
    d2 = np.hypot(hx/1.5, hy)
    hl = .10*np.clip(1 - d2/.17, 0, 1)[..., None]
    col += hl*A([.7, .85, 1.])
    o = np.where(col < .0031308, col*12.92, 1.055*np.clip(col, 1e-9, None)**(1/2.4) - .055)
    return Image.fromarray((np.clip(o, 0, 1)*255 + .5).astype('u1'))

# ---- the file
BIN = bytearray()
BV, AC = [], []

def view(b, target=None):
    while len(BIN) % 4:
        BIN.append(0)
    BV.append({
        'buffer': 0,
        'byteOffset': len(BIN),
        'byteLength': len(b),
        **({
            'target': target
        } if target else {})
    })
    BIN.extend(b)
    return len(BV) - 1

def acc(a, typ, ct, target=None, mm=False, norm=False):
    a = np.ascontiguousarray(a)
    q = {
        'bufferView': view(a.tobytes(), target),
        'componentType': ct,
        'count': len(a),
        'type': typ
    }
    if mm:
        q['min'] = np.atleast_1d(a.min(0)).astype(float).tolist()
        q['max'] = np.atleast_1d(a.max(0)).astype(float).tolist()
    if norm:
        q['normalized'] = True
    AC.append(q)
    return len(AC) - 1

fl32 = lambda x: x.astype('<f4')

def weights8(w):
    w = np.round(w*255).astype(int)
    w[np.arange(len(w)), w.argmax(1)] += 255 - w.sum(1)
    return w.astype('u1')

def prim(P, N, T, Fc, Jt, Wt, mat_, extra={}):
    at = {
        'POSITION': acc(fl32(to(P)), 'VEC3', 5126, 34962, mm=True),
        'NORMAL': acc(fl32(N@Q3.T), 'VEC3', 5126, 34962),
        'TEXCOORD_0': acc(fl32(T), 'VEC2', 5126, 34962),
        'JOINTS_0': acc(Jt.astype('u1'), 'VEC4', 5121, 34962),
        'WEIGHTS_0': acc(weights8(Wt), 'VEC4', 5121, 34962, norm=True)
    }
    for k, (a, ty) in extra.items():
        at[k] = acc(fl32(a), ty, 5126, 34962)
    ix = Fc.ravel()
    return {
        'attributes':
        at,
        'indices':
        acc(
            ix.astype('<u2') if len(P) < 65535 else ix.astype('<u4'), 'SCALAR',
            5123 if len(P) < 65535 else 5125, 34963),
        'material':
        mat_
    }

o4 = o[vi]
w4_ = w4[vi]
uvf = np.c_[T_[:, 0], 1 - T_[:, 1]]
one = lambda m: (np.tile([ID['head'], 0, 0, 0], (m, 1)), np.tile([1., 0, 0, 0], (m, 1)))
tips = (np.r_[n[vi], np.vstack(LN)]*.44 +
        np.r_[flow[vi], np.vstack(LW)]*.88)*np.r_[fur[vi], np.hstack(LH)][:, None]
body = prim(np.r_[v[vi], np.vstack(LV)], np.r_[n[vi], np.vstack(LN)], np.r_[uvf,
                                                                            np.vstack(LT)],
            np.vstack([F_] + [q + len(vi) for q in LF]), np.vstack([o4] + LJ),
            np.vstack([w4_, np.tile([1., 0, 0, 0], (340, 1))]), 0,
            {'_FUR': (np.c_[tips*K_@Q3.T, np.r_[op[vi], np.hstack(LO)]], 'VEC4')
             })  # the lids belong to the coat, so they carry hair
eye = prim(ev, en, et, ef, *one(len(ev)), 1)
wh = prim(wv, wn, np.zeros((len(wv), 2)), wf, *one(len(wv)), 2)
bio = io.BytesIO()
eyepicture().save(bio, 'JPEG', quality=92, subsampling=0)
imgs = [{
    'bufferView': view(open('game/coat.jpg', 'rb').read()),
    'mimeType': 'image/jpeg',
    'name': 'coat'
}, {
    'bufferView': view(bio.getvalue()),
    'mimeType': 'image/jpeg',
    'name': 'eye'
}]
nodes = []
[
    nodes.append({
        'name':
        a,
        'translation': (piv[i] - (piv[par[i]] if par[i] >= 0 else 0)).round(6).tolist(),
        **({
            'children': [ID[b] for b in KIDS[a]]
        } if KIDS[a] else {})
    }) for i, a in enumerate(JN)
]
ibm = np.tile(np.eye(4), (len(JN), 1, 1))
ibm[:, :3, 3] = -piv
IB = acc(fl32(ibm.transpose(0, 2, 1).reshape(-1, 16)), 'MAT4', 5126)
base_ = len(nodes)
nodes += [{
    'name': 'SiameseBody',
    'mesh': 0,
    'skin': 0
}, {
    'name': 'SiameseFace',
    'mesh': 1,
    'skin': 0
}, {
    'name': 'Siamese',
    'children': [0, base_, base_ + 1]
}]
AN = []
ERR = {}
for name, (dur, fr) in CL.items():
    G_, q, p = tracks(fr)
    ts = acc(fl32(np.linspace(0, dur, len(fr))), 'SCALAR', 5126, mm=True)
    ch, sa = [], []
    for i in range(1, len(JN)):
        if np.abs(q[:, i] - [0, 0, 0, 1]).max() > 1e-5:
            sa.append({
                'input':
                ts,
                'output':
                acc(fl32(q[:, i]/np.linalg.norm(q[:, i], axis=1, keepdims=True)), 'VEC4',
                    5126),
                'interpolation':
                'LINEAR'
            })
            ch.append({'sampler': len(sa) - 1, 'target': {'node': i, 'path': 'rotation'}})
        rest = piv[i] - piv[par[i]]
        if np.abs(p[:, i] - rest).max() > 1e-4:
            sa.append({
                'input': ts,
                'output': acc(fl32(p[:, i]), 'VEC3', 5126),
                'interpolation': 'LINEAR'
            })
            ch.append({
                'sampler': len(sa) - 1,
                'target': {
                    'node': i,
                    'path': 'translation'
                }
            })
    AN.append({'name': name, 'channels': ch, 'samplers': sa})
    X = np.c_[to(v), np.ones(len(v))]
    M4 = G_@ibm
    low = []
    for k in range(0, len(fr), max(1, len(fr) // 13)):
        Pk = np.einsum('nk,nkij,nj->ni', w4, M4[k][o], X)[:, :3]
        low.append(Pk[:, 1].min())
    jump_ = float(np.abs(q[0] - q[-1]).max() + np.abs(p[0] - p[-1]).max())
    print('%-5s %.3f s, %2d keys, %3d tracks; lowest point %.1f .. %.1f mm; loop gap %.5f' %
          (name, dur, len(fr), len(ch), 1000*min(low), 1000*max(low), jump_))
js = {
    'asset': {
        'version': '2.0',
        'generator': 'laris-labs siamese g4_glb.py',
        'extras': {
            'about':
            'Seal point Thai cat (Wichienmaat), own 3D model made by AI. Bones grown from Yai Sai Samorn\'s kitten skeleton.',
            'metres_per_cycle': {
                'walk': round(gait.STRIDE*K_, 3),
                'run': round(run.STRIDE*K_, 3)
            },
            'fur':
            '_FUR xyz: from the skin to the tips of the hairs, metres; outermost shell = point + xyz. _FUR w: how much sky the skin sees, 0..1'
        }
    },
    'scene':
    0,
    'scenes': [{
        'name': 'Siamese',
        'nodes': [base_ + 2]
    }],
    'nodes':
    nodes,
    'skins': [{
        'name': 'SiameseRig',
        'joints': list(range(len(JN))),
        'skeleton': 0,
        'inverseBindMatrices': IB
    }],
    'meshes': [{
        'name': 'SiameseBody',
        'primitives': [body]
    }, {
        'name': 'SiameseFace',
        'primitives': [eye, wh]
    }],
    'materials': [{
        'name': 'Coat',
        'pbrMetallicRoughness': {
            'baseColorTexture': {
                'index': 0
            },
            'metallicFactor': 0,
            'roughnessFactor': .88
        }
    }, {
        'name': 'Eye',
        'pbrMetallicRoughness': {
            'baseColorTexture': {
                'index': 1
            },
            'metallicFactor': 0,
            'roughnessFactor': .12
        }
    }, {
        'name': 'Whisker',
        'pbrMetallicRoughness': {
            'baseColorFactor': [.90, .84, .74, 1],
            'metallicFactor': 0,
            'roughnessFactor': .5
        }
    }],
    'textures': [{
        'source': 0,
        'sampler': 0
    }, {
        'source': 1,
        'sampler': 0
    }],
    'images':
    imgs,
    'samplers': [{
        'magFilter': 9729,
        'minFilter': 9987,
        'wrapS': 33071,
        'wrapT': 33071
    }],
    'animations':
    AN,
    'accessors':
    AC,
    'bufferViews':
    BV
}
while len(BIN) % 4:
    BIN.append(0)
js['buffers'] = [{'byteLength': len(BIN)}]
jb = json.dumps(js, separators=(',', ':'), ensure_ascii=False).encode()
jb += b' '*(-len(jb) % 4)
open(OUT, 'wb').write(
    struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(jb) + 8 + len(BIN)) +
    struct.pack('<II', len(jb), 0x4E4F534A) + jb +
    struct.pack('<II', len(BIN), 0x004E4942) + bytes(BIN))
print('GLB', OUT, round(os.path.getsize(OUT)/1e6, 2), 'MB; triangles',
      len(F_) + len(ef) + len(wf) + 288*2, '(coat', len(F_), 'eyes', len(ef), 'whiskers',
      len(wf), 'lids', 288*2, '); joints', len(JN), round(time.time() - t0, 1), 's')
