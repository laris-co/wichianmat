"""pose.py sit|lie|sleep [quick]: the grown cat at rest -> <pose>.npz (skin, hair, ears, bones, head) and <pose>-skin.npz
1. spine and tail are one curve, bent by angles; the legs reach their places by two-bone reach, knees may turn outward
2. the same clay as in body.py is laid over the bent skeleton once more, spread a little where the cat rests on it, flat where it touches the floor
3. the skin, first bent by its bones, is pressed onto that clay: no crumpled elbow, a full thigh, soft folds
4. on trunk and legs the clay itself becomes the skin, and every hair is planted anew close to the place it came from; head, paws and tail keep theirs
quick = skin only, for a look"""
import numpy as np, json, sys, time, os
from scipy.spatial import cKDTree as KD
from scipy.ndimage import map_coordinates, gaussian_filter
import scipy.sparse as sp
from layout import *
import gait as G, body as BD, headform as HF
from sdf import Clay

NAME = sys.argv[1] if len(sys.argv) > 1 else 'sit'
QUICK = 'quick' in sys.argv
t0 = time.time()
sm = lambda x, a, b: (lambda t: t*t*(3 - 2*t))(np.clip((x-a)/(b-a), 0, 1))
nrm = lambda v: v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
R2 = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
wr = lambda a: (a + np.pi) % (2*np.pi) - np.pi
ang = lambda v: np.arctan2(v[1], v[0])
POSE = dict(
    # back: places along the spine (y at rest; the upright neck is counted on forward by its length, its top is at -19.6) and how far each has turned, in degrees. end: where the root of the tail comes to lie. tail: the points it passes on the floor
    # sit: found by a search for the outline of six real cats sitting calmly: the back slopes 21, 42, 59, 76, 92 degrees at a tenth, three, five, seven and nine tenths of its length, the crown stands 1.28 times as high as the shoulders, forearms lean 12 degrees; the neck itself stays upright (X-ray film)
    sit=dict(
        back=((-18.5, 2), (-14.5, 0), (-11.5, 19.8), (-7, 25), (2, 67.8), (11, 93.5)),
        ends=(1, 60), ker=33, paw=1.6, end=(10.4, 4.66),
        tail=[(.2, 12.2, 2.8), (1.5, 13.7, 1.65), (4.6, 13.6, 1.28), (7.9, 10.7, 1.12),
              (9.5, 5.8, 1.0), (9.2, .2, .9), (7.4, -4.9, .77), (3.9, -9.2, .61),
              (-.6, -11.2, .40)], head=2., haunch=1.13, shin=1.10, swing=-1,
        fill=((13.2, 4.6, .40), (18.5, 3.5, .12), (6.0, 4.0, .08)), step=1.5),
    # lie: like a sphinx, the breast on the floor and the neck rising from it. swing: how far the shoulder blade turns; at -24 the shoulders stood ahead of the breastbone and the breast hung before the legs like a bag. slide: how far the blade moves ahead and up along the ribs (cm): a cat at rest sinks between her shoulder blades; without it the elbows lay beside the belly
    lie=dict(
        back=((-18.5, -6), (-14.5, -9), (-11.0, -16), (-7, -7), (-1, 3), (5, 21), (11, 42)),
        ends=(-7, 48), ker=41, end=(13.2, 8.6), floor=-.75, tail=[(.2, 14.3, 3.6),
                                                                  (1.4, 15.6, 1.75),
                                                                  (4.8, 15.2, 1.28),
                                                                  (8.3, 12.2, 1.10),
                                                                  (10.0, 6.4, .95),
                                                                  (10.0, .2, .72),
                                                                  (9.0, -5.9, .40)],
        head=2., haunch=1.13, shin=1.10, spread=.12, swing=-10, slide=(-1., 2.5),
        taut=((-9.3, 27.4, 1.5, 4.2), (14.0, 28.2, 1.8, 4.4)), paws=dict(
            L=(3.45, 2.60, 2.25), R=(-3.45, -2.85, -2.75))),
    sleep=dict(
        back=((-18.0, -86), (-16.2, -58), (-13.8, -26), (-9.5, -4), (-3, 10), (4, 24),
              (11, 46)), ends=(-94, 52), ker=31, end=(13.2, 8.6),
        floor=-.15, tail=[(.2, 14.3, 3.6), (1.4, 15.6, 1.9), (4.8, 15.2, 1.5),
                          (8.3, 12.2, 1.4), (10.0, 6.4, 1.3), (10.0, .2, 1.2),
                          (9.0, -5.9, 1.1)], head=3., haunch=1.13, shin=1.10, spread=.12,
        swing=-44, paws=dict(L=(3.40, 2.05, 1.50), R=(-3.40, -1.95, -1.30)), asleep=1),
    # curled up on its right side. turn: which way the body runs, seen from above, from the hips round to the head; roll: how far the back has risen from lying on its side; fore, hind: the places of the joints
    curl=dict(
        turn=((-19.6, 263), (-17.45, 250), (-14.35, 228), (-11.3, 206), (-6, 179),
              (-1, 150), (5, 116), (11, 92), (14.8, 82)),
        roll=((-19.6, 44), (-12.4, 36), (-4, 22), (4, 12), (14.8, 7)),
        ker=31,
        start=(12.2, -1.5),
        nose=(322, -8),
        tilt=30,
        lift=3.4,
        sink=1.1,
        tone=.25,
        tail=[(11.9, -4.5, 1.9), (9.1, -6.3, 1.6), (5.0, -7.0, 1.36), (.6, -7.8, 1.22),
              (-3.4, -8.0, 1.12), (-6.6, -6.3, 1.04), (-8.5, -3.4, .96), (-9.2, -.7, .9)],
        haunch=1.10,
        shin=1.08,
        swing=-12,
        asleep=1,
        thin=2.2,
        taut=((-9.3, 27.4, 2.4, 5.6), (15.0, 27.2, 1.9, 4.6)),
        # where elbow, wrist, front paw and knee, heel, hind paw go (cm on the floor plan): both forepaws come out under the chin side by side, the hind paws lie next to them
        fore=dict(L=((1.6, 4.7, 3.3), (-6.9, 1.2, 1.75), (-4.7, -2.1, 1.3)),
                  R=((1.9, 7.6, 1.5), (-7.0, 4.9, 1.25), (-4.7, 2.6, 1.15))),
        hind=dict(L=((3.6, 7.0, 4.4), (5.0, -4.3, 2.7), (-.3, -5.5, 1.45)),
                  R=((3.2, 6.4, 2.0), (4.3, -4.4, 1.3), (-.7, -2.6, 1.2)))))[NAME]
# ---- 1. the curve from the top of the neck to the tip of the tail
sc_, _ = spline(SPINE, 240)
tc_, _ = spline(TAIL, 240)
C = np.vstack([sc_, tc_[1:]])
n = len(C)
NS = 239
T = nrm(np.gradient(C, axis=0))
_s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(sc_, axis=0), axis=1))]
_k = int(np.argmin(np.abs(sc_[:, 0] + 11.45)))
YU = np.where(np.arange(len(sc_)) < _k, -11.45 - (_s[_k] - _s), sc_[:, 0])
iy = lambda y: int(np.argmin(np.abs(YU - y)))
if 'turn' in POSE:
    POSE.update(back=((0, 0), ), ends=(0, 0), end=(0, 0))
th = np.interp(
    np.arange(NS + 1), [0] + [iy(y) for y, _ in POSE['back']] + [NS],
    np.radians([POSE['ends'][0]] + [a for _, a in POSE['back']] + [POSE['ends'][1]]))
k = POSE['ker']
ker = np.hanning(k)
ker /= ker.sum()
th = np.convolve(np.pad(th, k // 2, mode='edge'), ker, 'valid')
P2 = np.zeros((NS + 1, 2))
P2[NS] = POSE['end']
for i in range(NS, 0, -1):
    a = (th[i] + th[i - 1])/2
    P2[i - 1] = P2[i] + R2(-a)@(C[i - 1] - C[i])
if 'floor' in POSE:  # chest and belly come to rest on the floor
    low = [(y, (P2[iy(y)] + R2(-th[iy(y)])@(np.array([y, z]) - C[iy(y)]))[1])
           for y, z in zip(np.arange(-12, 10, 1.),
                           np.interp(np.arange(-12, 10, 1.), BD.T[:, 0], BD.T[:, 2]))]
    P2[:, 1] += POSE['floor'] - min(z for _, z in low)
    print(
        'belly above the floor, front to back',
        [round(float(z - min(z for _, z in low) + POSE['floor']), 1) for _, z in low][::3],
        'root of the tail', P2[NS].round(1))

def through(P):
    P = np.array(P, float)
    Q = np.vstack([2*P[0] - P[1], P, 2*P[-1] - P[-2]])
    o = []
    for a, b, c, d in zip(Q, Q[1:], Q[2:], Q[3:]):
        t = np.linspace(0, 1, 60, endpoint=False)[:, None]
        o.append(.5*(2*b + (c-a)*t + (2*a - 5*b + 4*c - d)*t**2 + (3*b - a - 3*c + d)*t**3))
    o = np.vstack(o + [P[-1:]])
    return o, np.r_[0, np.cumsum(np.linalg.norm(np.diff(o, axis=0), axis=1))]

LT = np.linalg.norm(np.diff(tc_, axis=0), axis=1).sum()
at_ = lambda key: np.convolve(
    np.pad(
        np.interp(np.arange(NS + 1), [iy(y) for y, _ in POSE[key]],
                  np.radians([a
                              for _, a in POSE[key]])), k // 2, mode='edge'), ker, 'valid')
if 'turn' in POSE:  # the curled cat: the spine runs round in the plane of the floor, each slice lifted until it rests on it
    ps, bt = at_('turn'), at_('roll')
    fw = np.c_[np.cos(ps), np.sin(ps), 0*ps]
    P3 = np.zeros((NS + 1, 3))
    P3[NS, :2] = POSE['start']
    dl = np.linalg.norm(np.diff(C[:NS + 1], axis=0), axis=1)
    for i in range(NS, 0, -1):
        P3[i - 1] = P3[i] + dl[i - 1]*nrm(fw[i] + fw[i - 1])
    u3 = np.c_[np.sin(ps)*np.cos(bt), -np.cos(ps)*np.cos(bt), np.sin(bt)]
    yy = np.clip(C[:NS + 1, 0], -13.6, 18.8)
    top_, bot_, wd_ = [np.interp(yy, BD.T[:, 0], BD.T[:, c]) for c in (1, 2, 3)]
    ne = 1 - sm(YU, -15., -11.5)
    mz = (top_+bot_)/2 - C[:NS + 1, 1]
    rz_ = (top_-bot_)/2
    mz, rz_, wd_ = mz*(1-ne), rz_*(1-ne) + 4.0*ne, wd_*(1-ne) + 3.9*ne
    P3[:, 2] = -(mz*np.sin(bt) - np.hypot(wd_*np.cos(bt), rz_*np.sin(bt))) - .12 - POSE.get(
        'sink', 0.)
    ph = np.convolve(np.pad(P3[:, 2], 20, mode='edge'),
                     np.hanning(41)/np.hanning(41).sum(), 'valid')
    P3[:, 2] = ph + POSE['lift']*(1 - sm(YU, -19., -12.))
    t3 = nrm(np.gradient(P3, axis=0))
    u3 = nrm(u3 - t3*(u3*t3).sum(1)[:, None])
    print('spine above the floor', ph[::40].round(1), 'from', P3[0].round(1), 'to',
          P3[NS].round(1))
o, s = through([P3[NS] if 'turn' in POSE else (0, *P2[NS])] + POSE['tail'])
u = np.linspace(0, min(LT, s[-1]), n - NS)
tl = np.c_[[np.interp(u, s, o[:, k]) for k in range(3)]].T
print(NAME, 'tail', round(LT, 1), 'cm, room for it', round(s[-1], 1))
Q = np.zeros((n, 3))
Q[:NS + 1, 1:] = P2
Q[NS:] = tl
F0 = np.zeros((n, 3, 3))
F0[:, 0] = (1, 0, 0)
F0[:, 1, 1:] = T
F0[:, 2, 1] = -T[:, 1]
F0[:, 2, 2] = T[:, 0]
F1 = np.zeros((n, 3, 3))
for i in range(NS + 1):
    r = R2(-th[i])
    F1[i, 0] = (1, 0, 0)
    F1[i, 1, 1:] = r@T[i]
    F1[i, 2, 1:] = r@F0[i, 2, 1:]
if 'turn' in POSE:
    Q[:NS + 1] = P3
    F1[:NS + 1, 0] = np.cross(t3, u3)
    F1[:NS + 1, 1] = t3
    F1[:NS + 1, 2] = u3
tt = nrm(np.gradient(tl, axis=0))
x = F1[NS, 0]
for i in range(NS + 1, n):
    t = tt[i - NS]
    k = sm(i - NS, 0, 40)
    t = nrm(F1[NS, 1]*(1-k) + t*k)
    x = nrm(x - t*x.dot(t))
    F1[i] = (x, t, np.cross(x, t))  # the frame is carried along without twisting
M = np.einsum('nki,nkj->nij', F1, F0)
off = Q - np.einsum('nij,nj->ni', M, np.c_[np.zeros(n), C])
tr = lambda i, p: M[i]@np.asarray(p, float) + off[i]
# ---- the legs: each bone turns in its own plane first, then swings outward or inward
AF = np.zeros((len(G.SEG), 3, 4))
AF[:, :3, :3] = np.eye(3)
IX = G.IX

def rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

def least(u, v):
    u, v = nrm(u), nrm(v)
    k = np.cross(u, v)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + K + K@K/(1 + u@v)

def lay(nm, h0, e0, h1, e1):
    R = rx(wr(ang((e1 - h1)[1:]) - ang((e0 - h0)[1:])))
    R = least(R@(e0-h0), e1 - h1)@R
    AF[IX[nm], :, :3] = R
    AF[IX[nm], :, 3] = h1 - R@h0

def rigidly(nm, h0, h1, R):
    AF[IX[nm], :, :3] = R
    AF[IX[nm], :, 3] = h1 - R@h0

def flatlen(a, b, x0, x1):
    L = np.linalg.norm(b - a)
    return np.sqrt(max(L*L - (x1 - x0)**2, 1.))

AF[1, :, :3] = M[0]
AF[1, :, 3] = off[0]
if 'nose' in POSE:  # where the nose points, and how far the crown leans out of the curl
    a, b = np.radians(POSE['nose'])
    f_ = np.array([np.cos(a)*np.cos(b), np.sin(a)*np.cos(b), np.sin(b)])
    c = np.radians(POSE['tilt'])
    u_ = np.array([np.sin(a)*np.sin(c), -np.cos(a)*np.sin(c), np.cos(c)])
    u_ = nrm(u_ - f_*(u_@f_))
    bas = lambda f, u: np.stack([np.cross(u, f), f, u], 1)
    o0 = head(0, 0, 0)
    rigidly(
        'head', HEAD, tr(0, HEAD),
        bas(f_, u_)@bas(head(0, 1, 0) - o0,
                        head(0, 0, 1) - o0).T if abs(HS - 1) < 1e-9 else
        bas(f_, u_)@bas(nrm(head(0, 1, 0) - o0), nrm(head(0, 0, 1) - o0)).T)
elif POSE['head'] is not None:
    h1 = tr(0, HEAD)
    R = rx(np.radians(POSE['head']))
    rigidly('head', HEAD, h1, R)
ISH, IHP = iy(-10.6), iy(13.1)
jo = {}
short = 0.

def into(nm, i):
    k = IX[nm]
    AF[k, :, 3] = M[i]@AF[k, :, 3] + off[i]
    AF[k, :, :3] = M[i]@AF[k, :, :3]

def fold(names, pts, h1, dirs, i, toe, rt):
    """a folded leg, bone after bone, first beside the standing trunk, then carried along with it"""
    J_ = [h1]
    for nm, h0, e0, d in zip(names, pts, pts[1:], dirs):
        e1 = J_[-1] + np.linalg.norm(e0 - h0)*nrm(M[i].T@(np.array(d, float) - off[i]) -
                                                  J_[-1])
        lay(nm, h0, e0, J_[-1], e1)
        J_.append(e1)
    rigidly(toe, pts[-1], J_[-1], AF[IX[names[-1]], :, :3]@rt)
    [into(nm, i) for nm in (*names, toe)]
    return [tr(i, p) for p in J_]

for s, q in (('L', 1), ('R', -1)) if 'fore' in POSE else ():
    j = J[s]
    top, sh = j['scap']
    R = rx(np.radians(POSE['swing']))
    rigidly('scap' + s, top, top, R)
    a1 = top + R@(sh-top)
    into('scap' + s, ISH)
    jo['f' + s] = fold(['hum' + s, 'rad' + s, 'hand' + s],
                       [sh, j['hum'][1], j['rad'][1], j['hand'][1]], a1, POSE['fore'][s],
                       ISH, 'toesf' + s, rx(0.))
    hp, kn = j['fem']
    jo['h' + s] = fold(['fem' + s, 'tib' + s, 'foot' + s],
                       [hp, kn, j['tib'][1], j['foot'][1]], hp, POSE['hind'][s], IHP,
                       'toesh' + s, rx(0.))
for s, q in (('L', 1), ('R', -1)) if 'fore' not in POSE else ():
    j = J[s]
    top, sh = j['scap']
    el = j['hum'][1]
    wri = j['rad'][1]
    mc = j['hand'][1]
    swing = POSE['swing']
    R = rx(-th[ISH] + np.radians(swing))
    t1 = tr(ISH, top) + np.array([0., *POSE.get('slide', (0., 0.))])
    rigidly('scap' + s, top, t1, R)
    a1 = t1 + R@(sh-top)
    if NAME == 'sit':
        xe, xw, xm = q*2.85, q*2.05, q*1.80
        m1 = np.array([
            xm, a1[1] + POSE.get('paw', 1.7) + (0 if q > 0 else POSE.get('step', .5)), mc[2]
        ])
        Rh = rx(np.radians(-4))
        c1 = m1 + Rh@(wri-mc)
        c1[0] = xw
        b, _, ov = G.ik2(a1[1:], c1[1:], flatlen(sh, el, a1[0], xe), flatlen(
            el, wri, xe, xw), 1)
        b1 = np.array([xe, *b])
        toe = 0.
    else:
        xe, xw, xm = POSE['paws'][s]
        ze = 1.68
        L1 = flatlen(sh, el, a1[0], xe)
        b1 = np.array([
            xe, a1[1] + np.sqrt(max(1., L1*L1 - (a1[2] - ze)**2)) + (0 if q > 0 else .7), ze
        ])
        L2 = flatlen(el, wri, xe, xw)
        c1 = np.array([xw, b1[1] - L2*np.cos(.06), ze - L2*np.sin(.06)])
        d = np.linalg.norm(mc - wri)
        m1 = np.array([xm, c1[1] - d*np.cos(.03), max(c1[2] - d*np.sin(.03), 1.2)])
        ov = 0.
        toe = 4.
    short = max(short, ov)
    lay('hum' + s, sh, el, a1, b1)
    lay('rad' + s, el, wri, b1, c1)
    lay('hand' + s, wri, mc, c1, m1)
    rigidly('toesf' + s, mc, m1, rx(np.radians(toe)))
    jo['f' + s] = (a1, b1, c1, m1)
    hp, kn = j['fem']
    hk = j['tib'][1]
    mt = j['foot'][1]
    a1 = tr(IHP, hp)
    xk, xh, xm, dy = dict(sit=(4.45, 4.15, 4.35, -1.2), lie=(5.2, 4.9, 4.8, .2),
                          sleep=(5.2, 4.9, 4.7, 1.0))[NAME]
    xk, xh, xm = q*xk, q*xh, q*xm
    c1 = np.array([xh, a1[1] + dy, 1.35])
    b, _, ov = G.ik2(a1[1:], c1[1:], flatlen(hp, kn, a1[0], xk), flatlen(kn, hk, xk, xh),
                     -1)
    short = max(short, ov)
    b1 = np.array([xk, *b])
    d = flatlen(hk, mt, xh, xm)
    m1 = np.array([xm, c1[1] - d, 1.25])
    jo['h' + s] = (a1, b1, c1, m1)
    lay('fem' + s, hp, kn, a1, b1)
    lay('tib' + s, kn, hk, b1, c1)
    lay('foot' + s, hk, mt, c1, m1)
    rigidly('toesh' + s, mt, m1, rz(np.radians(7*q))@rx(np.radians(5)))
print(
    'a leg falls short by, cm', round(short, 2), {
        k: [tuple(np.round(p, 1)) for p in v]
        for k, v in jo.items() if k[1] == 'L' or 'fore' in POSE
    }, 'top of the neck', P2[0].round(1))
if 'plan' in sys.argv:  # only the numbers, before any clay
    ch = np.array([
        rigid_(p) for p in (head(0, 8.6, -1.95), head(0, 5., -2.2), head(0, 9.7, .2),
                            head(0, 2.5, 4.2))
    ]) if (rigid_ := lambda p: AF[1, :, :3]@p + AF[1, :, 3]) else 0
    print('chin', ch[0].round(1), 'under the jaw', ch[1].round(1), 'nose', ch[2].round(1),
          'crown', ch[3].round(1), 'withers',
          tr(iy(-9), (0, -9, 27.6)).round(1), 'top of the back',
          max((tr(iy(y), (0, y, z))[2], y) for y, z in zip(BD.T[:, 0], BD.T[:, 1])))
    sys.exit()
# ---- the skin at rest and how it hangs on the bones
Z = np.load('skin.npz')
v, f = Z['v'].astype(float), Z['f']
W = np.load('weights.npz')
ids, w = W['body|i'], W['body|w']
N = len(v)
SH = 'asleep' in POSE
if SH:
    from blink import lids
    v = lids(v, v, 1.).astype(float)  # the eyes are closed
e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
A_ = sp.coo_matrix(
    (np.ones(len(e)*2, 'f4'), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
    (N, N)).tocsr()
A_.data[:] = 1
A_ = sp.diags((1/np.maximum(1, np.asarray(A_.sum(1)).ravel())).astype('f4'))@A_

def par(P):
    """where along the curve a point belongs"""
    i = KD(C).query(P[:, 1:], workers=-1)[1].astype('f4')
    k0 = iy(-11.6)
    yy = np.interp(P[:, 1], sc_[k0:, 0], np.arange(k0, NS + 1))
    lo = (P[:, 2] < 21.5) & (P[:, 1] < 14.8)
    return np.where(lo, yy, i).astype(
        'f4')  # breast and forelegs hang on the first ribs, not on the neck above them

U = par(v)
for k in range(1500):
    U = A_@U

def deform(P, root, ids, w, U, per):
    U = np.clip(U, 0, n - 1.001)
    i = U.astype(int)
    fr = (U - i)[:, None, None]
    B = np.concatenate([M, off[:, :, None]], 2)
    Bt = B[i]*(1-fr) + B[i + 1]*fr
    X = np.zeros((len(root), 3, 4))
    for k in range(ids.shape[1]):
        X += np.where(
            (ids[:, k] == 0)[:, None, None], Bt, AF[ids[:, k]])*w[:, k][:, None, None]
    r1 = np.einsum('nij,nj->ni', X[:, :, :3], root) + X[:, :, 3]
    a = nrm(X[:, :, 0])
    b = X[:, :, 1]
    b = nrm(b - a*(a*b).sum(1, keepdims=True))
    Rr = np.stack([a, b, np.cross(a, b)], 2)
    q = P.reshape(len(root), per, 3) - root[:, None]
    return (r1[:, None] + np.einsum('nij,npj->npi', Rr, q)).reshape(-1, 3).astype('f4')

rigid = lambda P, s: (P@AF[IX[s], :, :3].T + AF[IX[s], :, 3]).astype('f4')

def normal(m):
    t = m[f]
    c = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    return nrm(
        np.stack([np.bincount(f.ravel(), np.repeat(c[:, k], 3), N)
                  for k in range(3)], 1) + 1e-12)

# ---- 2. the clay over the bent skeleton
def posed_clay(h=.12):
    P = np.vstack([p for a in jo.values() for p in a] + [Q[:NS + 1]])
    Rk, tk = AF[1, :, :3], AF[1, :, 3]
    hc = Rk@head(0, 3.6, .4) + tk
    lo, hi = np.minimum(np.minimum(P.min(0) - 5.5,
                                   Q.min(0) - 1.5), hc - 8.2), np.maximum(
                                       np.maximum(P.max(0) + 6.5,
                                                  Q.max(0) + 1.5), hc + 8.2)
    lo[2] = -.6
    g = Clay(lo, hi, h)
    rest = Clay((-6.6, -22.5, 10.), (6.6, 21.5, 37.), h)
    rest_axial(rest)
    R0, st = unbend(g)
    sp_ = POSE.get('spread', 0.)
    jp = np.zeros(R0.shape[:3], bool)
    for ax_ in range(3):
        dj = np.linalg.norm(np.diff(R0, axis=ax_), axis=-1) > 1.6
        sl = [slice(None)]*3
        sl[ax_] = slice(0, -1)
        jp[tuple(sl)] |= dj
        sl[ax_] = slice(1, None)
        jp[tuple(sl)] |= dj
    jp = jp.astype('f4')
    g.back = (R0, st, jp, sp_)
    for a in range(
            0, len(g.ax[0]), 12
    ):  # trunk and neck: every point of the grid asks where it would be on the standing cat
        b = (slice(a, a + 12), slice(None), slice(None))
        p = g.pts(b).reshape(-1, 3).astype(float)
        c = ((p - g.lo)/st).T
        r = np.stack(
            [map_coordinates(R0[..., k], c, order=1, mode='nearest') for k in range(3)], 1)
        jm = map_coordinates(jp, c, order=1, mode='nearest') > 0
        ci = np.clip(np.rint(c[:, jm]).astype(int), 0, np.array(R0.shape[:3])[:, None] - 1)
        r[jm] = R0[ci[0], ci[1], ci[2]]
        r[:, 0] /= 1 + sp_*(1 - sm(p[:, 2], 1., 9.)) + sum(a_*np.exp(-(
            (p[:, 2] - z_)/w_)**2) for z_, w_, a_ in POSE.get('fill', ()))
        g.D[b] = map_coordinates(rest.D, ((r - rest.lo)/rest.h).T, order=1, mode='constant',
                                 cval=9.).reshape(g.D[b].shape)
    rad = np.interp(np.linspace(0, 1, n - NS), TAILS/TAILS[-1], BD.TAILR)
    g.chain(np.c_[tl, rad][::6], 1.7, sub=3)
    at = {nm: AF[i] for nm, i in IX.items()}
    at['body'] = lambda p: tr(iy(p[1]), p)
    at['pelvis'] = np.c_[M[IHP], off[IHP]]
    BD.limbs(g, at, haunch=POSE['haunch'], shin=POSE['shin'], hold=.7)
    z = g.ax[2][None, None, :]
    wz = sm(z, 1.6, 4.5)
    g.D = (
        g.D*(1-wz) +
        wz*gaussian_filter(np.clip(g.D, -3, 3), .42/h, mode='nearest', truncate=3)).astype(
            'f4')  # skin and coat hide the seams
    for y_, z_, sg, ra in POSE.get(
            'taut', ((-9.3, 27.4, 1.5, 4.2), )
    ):  # over the shoulder blades (and the rump of the curled cat) the skin lies taut: a wide smoothing there, none elsewhere
        c0 = np.asarray(tr(iy(y_), (0, y_, z_)), float)
        b = g.box(c0 - (ra*2.1 + 3*sg), c0 + (ra*2.1 + 3*sg))
        D_ = gaussian_filter(np.clip(g.D[b], -4, 4), sg/h, mode='nearest', truncate=3)
        r2 = ((g.pts(b) - c0)**2).sum(-1)
        w_ = np.exp(-r2/ra**2)*sm(g.pts(b)[..., 2], 1.6, 4.5)
        print('taut skin round', c0.round(1), 'the surface comes in by up to',
              round(float((np.abs(D_ - g.D[b])*w_*(np.abs(g.D[b]) < .1)).max()), 2))
        g.D[b] = (g.D[b]*(1-w_) + D_*w_).astype('f4')
    BD.tone(
        g, at, POSE.get('tone', .8)
    )  # the same shallow relief of muscles and joints as on the standing cat, riding on the bent bones
    rh = Clay((-6.0, -27.6, HEAD[2] - 9.), (6.0, -9.0, HEAD[2] + 6.5), h)
    HF.add_head(rh, fine=False)
    b = g.box(hc - 10., hc + 10.)
    r = (g.pts(b).astype(float) - tk)@Rk
    d = map_coordinates(rh.D, ((r - rh.lo)/h).reshape(-1, 3).T, order=1, mode='constant',
                        cval=9.).reshape(r.shape[:3]).astype('f4')
    g.add(
        b, d, (.12 + 1.0*(1 - sm(tohead(r)[..., 1], .8, 2.8))).astype('f4')
    )  # the stiff head, grown onto the neck; the face stays free of whatever it rests on
    d = .06 - z
    k = .5
    hh = np.clip(.5 + .5*(d - g.D)/k, 0, 1)
    g.D = (g.D*(1-hh) + d*hh + k*hh*(1-hh)).astype('f4')
    return g  # flat on the floor

SL_ = np.linalg.norm(np.diff(C[:NS + 1], axis=0),
                     axis=1).mean()  # cm of spine from one node to the next
RL = np.einsum('nij,nkj->nik', M[1:NS + 1], M[:NS])
BW = np.stack(
    [RL[:, 2, 1] - RL[:, 1, 2], RL[:, 0, 2] - RL[:, 2, 0], RL[:, 1, 0] - RL[:, 0, 1]],
    1)/2/np.linalg.norm(np.diff(C[:NS + 1], axis=0), axis=1)[:, None]
BW = np.vstack([BW, BW[-1:]])
BG = np.cross(
    F1[:NS + 1, 1], BW
)  # how much more the back is bent than on the standing cat, per cm, and toward which side it opens
BG = np.stack([
    np.convolve(np.pad(BG[:, i], 15, mode='edge'),
                np.hanning(31)/np.hanning(31).sum(), 'valid') for i in range(3)
], 1)
BL = np.linalg.norm(BG, axis=1, keepdims=True)
BD_ = BG/np.maximum(BL, 1e-6)
THIN = POSE.get('thin', 1.6)

def unbend(g, st=.5, sig=1.5):
    """the turns of the near stretch of the spine, averaged: nothing jumps on the hollow side of a bend. On the outer side of a bend the flesh is drawn out and gets thinner: the wedge of muscle behind the upright neck would stand up like a horn otherwise"""
    ax = [np.arange(a[0], a[-1] + 2*st, st) for a in g.ax]
    p = np.stack(np.meshgrid(*ax, indexing='ij'), -1)
    s = p.shape
    p = p.reshape(-1, 3)
    k = np.arange(0, NS + 1, 3)
    o = []
    for q in np.array_split(p, len(p) // 20000 + 1):
        d = ((q[:, None] - Q[k][None])**2).sum(2)
        w_ = np.exp(-(d - d.min(1, keepdims=True))/(2*sig**2) -
                    ((k[None] - k[d.argmin(1)][:, None])*SL_/4.5)**2)
        w_ /= w_.sum(1, keepdims=True)
        dq = q[:, None] - Q[k][None]
        a_ = np.einsum('nkj,kj->nk', dq, BD_[k])
        add = np.minimum(THIN*BL[k][:, 0]*np.clip(a_, 0, 6.)**2/2, 2.2)
        o.append(
            np.einsum('nk,kji,nkj->ni', w_, M[k],
                      q[:, None] - off[k][None] + add[..., None]*BD_[k][None]))
    return np.vstack(o).reshape(s), st

def rest_axial(g):
    T = BD.TAIL
    BD.TAIL = np.array([(-60., -60.), (-61., -60.)])
    BD.axial(g)
    BD.TAIL = T

def whence(p, m_, g, As):
    """which place of the standing cat each place of the new skin is. Every bone is asked where the place would lie if it stood up, and so is the spine; the one whose own skin is there answers. The nearest skin alone would paint a foreleg with the colour of the thigh that leans on it"""
    T_ = KD(v)
    nn = normal(v)
    S_, J_, B_ = [], [], []
    a_ = np.arange(len(p))
    say = lambda d, tol, own, na: np.exp(-(d/tol)**2)*own*np.clip((na-.1)/.5, 0, 1)
    for s, k in IX.items():
        if s in ('body', 'head'):
            continue
        R, t = AF[k, :, :3], AF[k, :, 3]
        d, j = T_.query((p-t)@R, workers=-1)
        S_.append(
            say(d, 1.1 if s[:3] == 'fem' else .75 if s[:3] == 'tib' else .55,
                np.where(ids[j] == k, w[j], 0).sum(1)*(.55 if s[:3] == 'tib' else 1.),
                ((nn[j]@R.T)*m_).sum(1)))
        J_.append(j)
        B_.append(k)  # a folded shin lies under the thigh, not over it
    R0, st, jp, sp_ = g.back
    c = ((p - g.lo)/st).T
    r = np.stack(
        [map_coordinates(R0[..., k], c, order=1, mode='nearest') for k in range(3)], 1)
    jm = map_coordinates(jp, c, order=1, mode='nearest') > 0
    ci = np.clip(np.rint(c[:, jm]).astype(int), 0, np.array(R0.shape[:3])[:, None] - 1)
    r[jm] = R0[ci[0], ci[1], ci[2]]
    r[:,
      0] /= 1 + sp_*(1 - sm(p[:, 2], 1., 9.)) + sum(a*np.exp(-((p[:, 2] - z_)/w_)**2)
                                                    for z_, w_, a in POSE.get('fill', ()))
    d, j = T_.query(r, workers=-1)
    S_.append(
        say(d, .70,
            np.where(ids[j] == 0, w[j], 0).sum(1),
            (np.einsum('nij,nj->ni', M[np.clip(U[j], 0, n - 1).astype(int)], nn[j])*
             m_).sum(1)))
    J_.append(j)
    B_.append(0)
    S_ = np.stack(S_, 1).astype('f4')
    for _ in range(6):
        S_ = .5*S_ + .5*(As@S_)
    # colours run softly from bone to bone inside one leg and from leg to trunk; where two legs only touch, the crease stays a clean line
    b = S_.argmax(1)
    J_ = np.stack(J_, 1)
    names = {k: s for s, k in IX.items()}
    leg = np.array([
        0 if k == 0 else {
            's': 1,
            'h': 1,
            'r': 1,
            't': 2,
            'f': 2
        }[names[k][0]]*(1 if names[k][-1] == 'L' else -1) for k in B_
    ])
    leg = np.array([(1 if names[k][:5] == 'toesf' else l) if l > 0 else
                    (-1 if names[k][:5] == 'toesf' else l) for k, l in zip(B_, leg)])
    mine = (leg[None] == leg[b][:, None]) | (leg[None] == 0) | (leg[b] == 0)[:, None]
    W_ = np.where(mine, S_, 0).astype('f4')
    for _ in range(26):
        W_ = .5*W_ + .5*(As@W_)
    W_ = np.where(mine, W_, 0)**2
    W_ /= np.maximum(W_.sum(1, keepdims=True), 1e-9)
    return J_[a_, b], np.array(B_)[b], S_[a_, b], J_, W_

# ---- 3. the skin pressed onto the clay
def press(x, g, w0, rounds=26):
    at = lambda p: map_coordinates(g.D, ((p - g.lo)/g.h).T, order=1, mode='nearest')
    E = np.eye(3)*g.h
    d = at(x)
    deep = sm(-d, 1.1, 2.0)
    for _ in range(12):
        deep = np.maximum(deep*.9, A_@deep)
    ww = (w0*(1-deep)).astype('f4')[:, None]
    print(
        'before pressing: skin off the clay, cm: middle %.2f, 95 %% %.2f; folded inside %.1f %%'
        % (np.median(np.abs(d)), np.percentile(np.abs(d), 95), 100*(deep > .5).mean()))
    for r in range(rounds):
        d = at(x)
        gr = np.stack([(at(x + e) - at(x - e))/(2*g.h) for e in E], 1)
        x = x - ww*(np.clip(d, -.25, .25)/np.maximum((gr*gr).sum(1), .3))[:, None]*gr
        if r < rounds - 3:
            for _ in range(3):
                l = A_@x - x
                nn = normal(x)
                x = x + ww*.55*(l - nn*(l*nn).sum(1)[:, None]*.75)
    return x, deep, np.abs(at(x))*(ww[:, 0] > .5)

def renew(x, g, hw, B0):
    """the posed clay itself becomes the skin of trunk and legs, so nothing can crumple; head, paws and tail keep their own. The old skin, pressed onto the same clay, only tells where each place came from.
    Returns the old skin with the replaced places tucked inside, which places those are, and the new skin: points, faces, normals, place on the standing cat, and a way to carry any quantity over"""
    from skimage.measure import marching_cubes
    from scipy.ndimage import label
    from hug import Hug
    o = g.D > 0
    lab, _ = label(o)
    D_ = np.where(o & (lab != lab[0, 0, -1]), -.05, g.D)
    at = lambda p: map_coordinates(D_, ((p - g.lo)/g.h).T, order=1, mode='nearest')
    grad = lambda p: nrm(np.stack([at(p + e) - at(p - e) for e in np.eye(3)*g.h], 1))

    def sz(m):
        q_ = m[f]
        return np.linalg.norm(np.cross(q_[:, 1] - q_[:, 0], q_[:, 2] - q_[:, 0]), axis=1)

    grow = lambda m: m | (A_@m.astype('f4') > 1e-6)
    B_ = sp.csr_matrix(A_)

    def parts(m):
        i = np.nonzero(m)[0]
        _, c = sp.csgraph.connected_components(B_[i][:, i])
        return i, np.bincount(c)[c] if len(i) else np.zeros(0)

    rat = sz(x)/np.maximum(sz(v), 1e-9)
    rat = np.bincount(f.ravel(), np.repeat(rat, 3), N)/np.maximum(
        np.bincount(f.ravel(), minlength=N), 1)
    gn, nn, d = grad(x), normal(x), at(x)
    na = (nn*gn).sum(1)
    fine = np.where(
        np.isin(ids, [IX[a + s] for a in ('hand', 'toesf', 'foot', 'toesh') for s in 'LR']),
        w, 0).sum(1) > .5
    fine |= U > NS + 70  # paws and tail are finer than the clay: only what is folded into the body goes there
    body = (hw < .85) & ~fine
    fo = fine & ((na < .1) | (d < -.25))
    fo = A_@(A_@fo.astype('f4')) > .16
    for _ in range(7):
        fo = grow(fo)
    for _ in range(2):
        fo = fo & (A_@fo.astype('f4') > .999)
    fo &= fine
    i, c = parts(fo)
    fo[i[c < 60]] = False
    bad = body | fo
    i, c = parts(~bad & (hw < .5))
    bad[i[c < 1200]] = True
    nb = KD(x).query(x, k=14, workers=-1)[1]
    crum = (na < .86) | (np.abs(d) > .08) | (rat < .30) | (rat > 3.2) | (
        np.linalg.norm(v[nb] - v[:, None], axis=2).max(1) > 1.1
    )  # crumpled, or two layers on each other: such a place tells nothing
    for _ in range(3):
        crum = grow(crum)
    mv_, mf, _, _ = marching_cubes(D_, 0., spacing=(g.h, )*3)
    mv_ = mv_ + g.lo
    mn = grad(mv_)
    d1, i1 = KD(x).query(mv_, workers=-1)
    gi = np.nonzero(~crum)[0]
    d2, i2 = KD(x[gi]).query(mv_, distance_upper_bound=.6, workers=-1)
    hit = np.isfinite(d2)
    i2 = np.where(hit, i2, 0)
    ok = hit & (d2 < 1.6*g.h) & ((nn[gi][i2]*mn).sum(1) > .35)
    vi_ = np.nonzero(~bad & (d > -.12) & (na > .15))[0]
    dk, ik = KD(x[vi_]).query(mv_, workers=-1)
    cov = (dk < .22) & ((nn[vi_][ik]*mn).sum(1) > .1)
    e0, e1 = np.vstack([mf[:, [0, 1]], mf[:, [1, 2]]]).T
    Og = v[gi[i2]]
    lk = ok[e0] & ok[e1] & (np.linalg.norm(Og[e0] - Og[e1], axis=1) < .7)
    _, co = sp.csgraph.connected_components(
        sp.coo_matrix((np.ones(int(lk.sum()), 'f4'), (e0[lk], e1[lk])),
                      (len(mv_), len(mv_))), directed=False)
    ok &= np.bincount(co, minlength=co.max() + 1)[co] >= 600
    S0 = np.where(cov, vi_[ik], gi[i2])
    ok |= cov  # beside a paw or the head the new skin takes after what lies on it
    me = np.vstack([mf[:, [0, 1]], mf[:, [1, 2]], mf[:, [2, 0]]])
    m = len(mv_)
    Am = sp.coo_matrix(
        (np.ones(len(me)*2, 'f4'), (np.r_[me[:, 0], me[:, 1]], np.r_[me[:, 1], me[:, 0]])),
        (m, m)).tocsr()
    Am.data[:] = 1
    Am = sp.diags((1/np.maximum(1, np.asarray(Am.sum(1)).ravel())).astype('f4'))@Am
    hid = np.ones(N, bool)
    hid[vi_] = False
    hid = (bad | hid)[i1] & ~cov
    wide = (d1 < 3.2) & (bad[i1] | hid)
    for _ in range(4):
        wide = wide | (Am@wide.astype('f4') > 1e-6)
    # the clay goes on under head and paws as a lining, a little deeper, so no gap can open where new skin meets old; not behind the face
    ph = HF.long(tohead((mv_ - AF[1, :, 3])@AF[1, :, :3]))  # places on the face are given on the long head of version one
    face = (hw[i1] > .5) & ((ph[:, 1] > 3.0) & (ph[:, 2] > -1.5) | (ph[:, 1] > 6.8))
    plant = wide & (bad[i1] | (d1 > .25) | hid)
    wide = wide & ~face
    use = wide | ((d1 < 1.2) & ~face)
    keep = wide.astype('f4')
    for _ in range(6):
        keep = np.maximum(wide, Am@keep)
    fk = mf[use[mf].all(1)]
    us = np.unique(fk)
    cs = np.zeros(m, 'f4')
    in_ = cov.copy()
    LAP = 5
    for _ in range(LAP + 4):
        in_ = in_ & (Am@in_.astype('f4') > .999)
        cs += in_
    ring = np.where(cov, cs + 1, 0)
    cs = sm(cs, LAP - 3., LAP + 3.).astype(
        'f4')  # how many rings (1.2 mm each) a place lies inside what the old skin covers
    sink = (.11*cs[us])[:, None]
    lap = np.where(hw[i1] < .5, LAP, 2.)
    own = np.where(plant, 1., np.where(wide, np.clip(1 - (ring-1)/lap, 0, 1), 0.))[us]
    re = np.full(m, -1)
    re[us] = np.arange(len(us))
    pv, pf, pn = mv_[us], re[fk], mn[us]
    k = ~ok[us]
    src = S0[us]
    src[k] = src[~k][KD(pv[~k]).query(pv[k], workers=-1)[1]]
    As = sp.csr_matrix(Am[us][:, us])
    As = sp.diags(1/np.maximum(np.asarray(As.sum(1)).ravel(), 1e-6)).tocsr()@As
    jb, lb, sure, Ja, Wa = whence(pv, pn, g, As)
    m_ = sure > .20
    print(
        'places that a bone or the spine answers for: %.0f %%; that had been given to another part: %.0f %%'
        % (100*m_.mean(), 100*(np.linalg.norm(v[src[m_]] - v[jb[m_]], axis=1) > 3.).mean()))
    src[m_] = jb[m_]
    k = k & ~m_
    lb = np.where(m_, lb, -1)
    Ak = As[k]

    def fill(val, soft=False):
        val = np.asarray(val, float)
        val = np.where(m_[:, None], np.einsum('nk,nkc->nc', Wa, val[Ja]),
                       val[src]) if soft else val[src]
        for _ in range(260):
            val[k] = Ak@val
        for _ in range(2):
            val = .5*val + .5*(As@val)
        return val

    q_ = pv[pf]
    pf = pf if (np.cross(q_[:, 1] - q_[:, 0], q_[:, 2] - q_[:, 0])*
                pn[pf].mean(1)).sum() > 0 else pf[:, ::-1]  # faces look outward
    x0 = fill(v)
    lift, _, _ = Hug(x0, pf, As)(pv, B0, margin=.18)
    pv = pv + lift*(1 - sink/.11) - pn*sink
    pv[:, 2] = np.maximum(pv[:, 2], .02)
    q_ = pv[pf]
    c = np.cross(q_[:, 1] - q_[:, 0], q_[:, 2] - q_[:, 0])
    area = np.linalg.norm(c, axis=1)/2
    pm = nrm(
        np.stack(
            [np.bincount(pf.ravel(), np.repeat(c[:, j], 3), len(pv))
             for j in range(3)], 1) + 1e-12)
    pm *= np.sign((pm*pn).sum(1).mean())
    pn = nrm(As@pm + pm)
    push = np.clip(.30 + d, 0, .5)
    for _ in range(3):
        push = np.where(bad, push, 0)
        push = A_@push
    area = area*own[pf].min(1)
    print(
        'new skin %.0f cm2 from %d points; unsure where %.0f %% of it came from; old skin replaced %.0f %%'
        % (area.sum(), len(pv), 100*k.mean(), 100*bad.mean()))
    return x - gn*np.where(bad, push, 0)[:, None], bad, dict(
        v=pv, f=pf, n=pn, x0=x0, fill=fill, area=area, bone=lb, src=src)

if __name__ == '__main__':
    hw = np.where(ids == IX['head'], w, 0).sum(1)
    st_ = sm(hw, .70, .85)[:, None]
    sv0 = deform(v, v, ids, w, U, 1).astype(float)
    sv0 = sv0*(1-st_) + (v@AF[1, :, :3].T + AF[1, :, 3])*st_
    g = posed_clay(.16 if QUICK else .12)
    print('clay', g.D.shape, round(time.time() - t0, 1), 's')
    w0 = 1 - sm(hw, .02, .45)
    for _ in range(20):
        w0 = A_@w0
    w0 = np.minimum(w0, 1 - sm(hw, .10, .60))
    w0 = np.maximum(
        w0, (1 - sm(tohead(v)[:, 1], -1.4, .5))*sm(hw, .05, .30)
    )  # behind the ears the skin of the head follows the clay, so the nape has no crease; the face stays stiff
    sv, deep, left = press(sv0.copy(), g, w0)
    print(
        'after pressing: 95 %% %.3f, most %.2f cm off' %
        (np.percentile(left, 95), left.max()), round(time.time() - t0, 1), 's')
    B = np.load('adult-bones.npz')
    sg = json.load(open('bone-seg.json'))
    vc = {i: B[f'T{i}|v'].mean(0) for i in range(1, 14)}
    BO = {}
    for nme, s in sg.items():
        P = B[nme + '|v'].astype(float)
        if s != 'body':
            BO[nme] = rigid(P, s)
            continue
        if nme.startswith('Rib'):
            u = np.full(len(P), float(iy(vc[int(nme[4:6])][1])))
            k = sm(-P[:, 2], -24, -14)
            u = u*(1-k) + par(P)*k
        elif nme.startswith('Pelvis'):
            u = np.full(len(P), float(IHP))
        elif nme.startswith(('Sternum', 'Cartilage', 'Clavicle')):
            u = par(P)
        else:
            u = np.full(len(P), par(P.mean(0)[None])[0])
        o = deform(P, P, np.zeros((len(P), 1), int), np.ones((len(P), 1)), u, 1)
        if not nme.startswith('Cartilage'):
            c0, c1 = P.mean(0), o.astype(float).mean(0)
            a, _, b = np.linalg.svd((P - c0).T@(o-c1))
            o = ((P-c0)@(b.T@np.diag([1, 1, np.sign(np.linalg.det(b.T@a.T))])@a.T).T +
                 c1).astype('f4')  # bones do not bend: only the turn and the shift
        BO[nme] = o
    from hug import Hug
    from see import seen
    small = ('Claw', 'Phalanx', 'Metat', 'Metac', 'Sesam')
    inner = np.vstack([
        o[::2] for k, o in BO.items() if sg[k] != 'head' and not k.startswith(small) and
        not (k[:2] == 'Cd' and int(k[2:4]) > 11)
    ])
    d, _, _ = Hug(v, f, A_)(sv, inner, margin=.18)
    sv = sv + d*w0[:, None]
    sv[:, 2] = np.maximum(sv[:, 2], .02)
    pr_ = sv.copy(
    )  # the old skin on the clay: still wanted for the light cat in the browser
    sv, bad, pa = renew(sv, g, hw, inner)
    sv = sv.astype('f4')
    pv, pf = pa['v'].astype('f4'), pa['f']
    left_f = f[~bad[f].all(1)]
    both = (np.vstack([sv, pv]), np.vstack([left_f, pf + N]))
    b = seen(*both, {
        k: o
        for k, o in BO.items() if sg[k] != 'head' and not k.startswith('Claw')
    })
    print('bone that shows, cm2: %.1f' % b[0], b[2], round(time.time() - t0, 1), 's')
    ear = {q: rigid(Z[f'ear{q}v'], 'head') for q in 'LR'}
    np.savez(NAME + '-skin.npz', v=both[0], f=both[1], n0=N, earLv=ear['L'], earRv=ear['R'],
             earLf=Z['earLf'], earRf=Z['earRf'], headM=AF[1],
             eye=np.array([rigid(np.asarray(p, float)[None], 'head')[0] for p in Z['eye']]),
             er=Z['er'])
    if QUICK:
        print('skin only', round(time.time() - t0, 1), 's')
        sys.exit()
    # ---- 4. the hair: each one keeps its angle to the skin and its direction along it
    S = np.load('strands.npz')
    H = S['Fur'].reshape(-1, 6, 3).astype(float)
    H = lids(S['Fur'], S['Fur'][::6], 1., 6).reshape(-1, 6, 3).astype(float) if SH else H
    r = H[:, 0]
    q = KD(v).query(r, workers=-1)[1]
    n0 = normal(v)
    n1 = normal(pr_)
    dr = H[:, 2] - r
    fl = np.stack([np.bincount(q, dr[:, k], N) for k in range(3)], 1)
    for _ in range(6):
        fl = fl + A_@fl
    fl = nrm(fl - n0*(fl*n0).sum(1)[:, None])
    E1 = v[f[:, 1]] - v[f[:, 0]]
    E2 = v[f[:, 2]] - v[f[:, 0]]
    D1 = pr_[f[:, 1]] - pr_[f[:, 0]]
    D2 = pr_[f[:, 2]] - pr_[f[:, 0]]
    tf = nrm(fl[f].sum(1))
    a11, a12, a22 = (E1*E1).sum(1), (E1*E2).sum(1), (E2*E2).sum(1)
    b1, b2 = (tf*E1).sum(1), (tf*E2).sum(1)
    det = np.maximum(a11*a22 - a12*a12, 1e-12)
    ca, cb = (b1*a22 - b2*a12)/det, (b2*a11 - b1*a12)/det
    tn = nrm(D1*ca[:, None] + D2*cb[:, None])
    f1 = np.stack([np.bincount(f.ravel(), np.repeat(tn[:, k], 3), N) for k in range(3)],
                  1)  # the lie of the hair, carried over by the skin itself
    for _ in range(14):
        f1 = nrm(f1 - n1*(f1*n1).sum(1)[:, None])
        f1 = f1 + A_@f1
    f1 = nrm(f1 - n1*(f1*n1).sum(1)[:, None])
    fr = lambda n_, t_: np.stack([t_, np.cross(n_, t_), n_], 2)
    R = np.einsum('nij,nkj->nik', fr(n1, f1), fr(n0, fl))
    push = (pr_ - v)
    r1 = r + push[q] + np.einsum('nij,nj->ni', R[q] - np.eye(3), r - v[q])
    X = (r1[:, None] + np.einsum('nij,npj->npi', R[q], H - r[:, None]))
    hd = hw[q] >= .85
    X[hd] = (H[hd]@AF[1, :, :3].T +
             AF[1, :, 3]) + (pr_[q[hd]] - (v[q[hd]]@AF[1, :, :3].T + AF[1, :, 3]))[:, None]
    lost = np.nonzero(bad[q] & ~hd)[0]
    X[lost] = X[lost][:, :1]  # the head keeps its hair as it is
    # everywhere else the hairs are planted anew: each spot of the new skin gets a hair that grew close to that place on the standing cat, of the same colour, laid the same way
    rg = np.random.default_rng(5)
    pt_ = np.load('skin-paint.npz')
    key = 3*pt_['P'].astype(float) + .5*pt_['shade'].astype(float)
    pf, pn = pa['f'], pa['n']
    t_ = v[f[bad[f].all(1)]]
    dens = len(lost)/(
        np.linalg.norm(np.cross(t_[:, 1] - t_[:, 0], t_[:, 2] - t_[:, 0]), axis=1)/2).sum()
    cnt = int(min(dens*pa['area'].sum(), len(lost)))
    i = rg.choice(len(pf), cnt, p=pa['area']/pa['area'].sum())
    s_, b_ = np.sqrt(rg.random(cnt)), rg.random(cnt)
    bc = np.c_[1 - s_, s_*(1-b_), s_*b_]
    on = lambda x: (x[pf[i]]*bc[..., None]).sum(1)
    pkey = pa['fill'](key[:, None], True)
    pfl = pa['fill'](f1)
    lb, sj = pa['bone'], pa['src']
    m_ = lb > 0
    pfl[m_] = np.einsum('nij,nj->ni', AF[lb[m_], :, :3], fl[sj[m_]])
    m_ = lb == 0
    pfl[m_] = np.einsum('nij,nj->ni', M[np.clip(U[sj[m_]], 0, n - 1).astype(int)],
                        fl[sj[m_]])  # the lie of the hair goes with the bone, too
    for _ in range(6):
        pfl = nrm(pfl - pn*(pfl*pn).sum(1)[:, None])
        e_ = np.vstack([pf[:, [0, 1]], pf[:, [1, 2]], pf[:, [2, 0]]])
        s2 = np.stack([np.bincount(e_[:, 0], pfl[e_[:, 1], j], len(pfl)) for j in range(3)],
                      1)
        pfl = pfl + .5*nrm(s2 + 1e-9)
    nn_ = nrm(on(pn))
    fw_ = on(pfl)
    fw_ = nrm(fw_ - nn_*(fw_*nn_).sum(1)[:, None])
    po = on(pa['v'])
    w4 = lambda a, b: np.c_[a, 1.2*b]
    A0, B0 = w4(on(pa['x0']), on(pkey)[:, 0]), w4(r[lost], key[q[lost]])
    slot = rg.permutation(lost)[:cnt]
    c_ = KD(B0).query(A0, k=24, workers=-1)[1]
    pick = lost[c_[np.arange(cnt), np.minimum((rg.random(cnt)**1.5*24).astype(int), 23)]]
    AT = {a: S['Fur|' + a].astype('f4') for a in ('pt', 'bk', 'rnd', 'rad')}
    at0 = {}
    for a in ('pt', 'bk'):
        s_ = np.bincount(q, AT[a], N)
        c0 = np.bincount(q, minlength=N).astype(float)
        for _ in range(8):
            s_, c0 = s_ + A_@s_, c0 + A_@c0
        at0[a] = s_/np.maximum(c0, 1e-9)
    far_ = np.linalg.norm(r[pick] - A0[:, :3], axis=1)
    print(
        'hairs planted anew %d of %d; how far from where they grew, cm: middle %.2f, 95 %% %.2f'
        % (cnt, len(lost), np.median(far_), np.percentile(far_, 95)),
        round(time.time() - t0, 1), 's')
    for a in range(0, cnt, 400000):
        s = slice(a, a + 400000)
        p_ = pick[s]
        Rn = np.einsum('nij,nkj->nik', fr(nn_[s], fw_[s]), fr(n0[q[p_]], fl[q[p_]]))
        X[slot[s]] = po[s][:, None] + np.einsum('nij,npj->npi', Rn, H[p_] - H[p_][:, :1])
    AN = {a: x.copy() for a, x in AT.items()}
    [AN[a].__setitem__(slot, AT[a][pick]) for a in ('rnd', 'rad')]
    [
        AN[a].__setitem__(
            slot,
            np.clip(
                on(pa['fill'](at0[a][:, None], True))[:, 0] + .7*
                (AT[a][pick] - at0[a][q[pick]]), lo_, 1).astype('f4'))
        for a, lo_ in (('pt', 0), ('bk', -1))
    ]
    # where head and neck meet, the coat of the head may not stand off like a collar: no hair rises above the clay more than it would lying flat
    hd_ = np.nonzero(hd)[0]
    hf = tohead(r[hd_])[:, 1]
    hd_ = hd_[(hf < 2.2)]
    cap = (.10 + .26*np.linspace(0, 1, 6))[None]
    kk = 1 - sm(tohead(r[hd_])[:, 1], -.6, 2.2)
    Y = X[hd_]
    for _ in range(5):
        P_ = Y.reshape(-1, 3)
        at = lambda p: map_coordinates(g.D, ((p - g.lo)/g.h).T, order=1, mode='nearest')
        d_ = at(P_).reshape(-1, 6)
        G_ = nrm(np.stack([at(P_ + e) - at(P_ - e) for e in np.eye(3)*g.h], 1)).reshape(
            -1, 6, 3)
        over = np.clip(d_ - cap, 0, None)*kk[:, None]
        over[:, 0] = 0
        Y = Y - G_*over[..., None]
    X[hd_] = Y
    print('hairs of the nape laid down, most cm', round(float(over.max()), 2), len(hd_))
    press_ = np.clip(.03 - X[:, :, 2], 0, None)
    X[:, :, 2] += press_
    H = X.reshape(-1, 3).astype('f4')
    out = dict(
        v=sv, **{
            'Fur|' + a: x
            for a, x in AN.items()
        }, pressed=pr_.astype('f4'), pv=pv, pf=pf.astype('i4'), pP=np.clip(
            pa['fill'](pt_['P'].astype(float)[:, None], True)[:, 0], 0,
            1).astype('f4'), pn=pn.astype('f4'), tucked=bad, Fur=H, Whiskers=rigid(
                S['Whiskers'], 'head'), headM=AF[1])
    for k in 'LR':
        out[f'ear{k}v'] = ear[k]
        out['Ear' + k] = rigid(S['Ear' + k], 'head')
    [out.__setitem__('b|' + k, o) for k, o in BO.items()]
    np.savez(NAME + '.npz', **out)
    print(NAME, 'done', round(time.time() - t0, 1), 's')
