"""coat.py: the short Siamese coat, hair by hair, combed over the skin; and the fibres of the flesh -> strands.npz"""
import numpy as np, os, time
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates
from sdf import normals
from layout import *
import muscles as MU, headform as HF
from eyeplace import bulge

R = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(7)
t0 = time.time()
st = lambda x, a, b: (lambda t: t*t*(3 - 2*t))(np.clip((x-a)/(b-a), 0, 1))
Z = np.load(R + '/skin.npz')
v, f = Z['v'].astype(float), Z['f']
N = normals(v, f)
tl, tu = spline(TAIL)
tail = np.c_[np.zeros(len(tl)), tl]
TT = cKDTree(tail)
tt = np.gradient(tail, axis=0)
tt /= np.linalg.norm(tt, axis=1)[:, None]

def taildist(p):
    d, i = TT.query(p, workers=6)
    return d, tu[i]/tu[-1], tt[i]

_lat = {}

def cloud(p, s, seed):
    """smooth random field, about -1..1, with s patches per cm"""
    if seed not in _lat:
        _lat[seed] = np.random.default_rng(seed).normal(size=(64, 64, 64)).astype('f4')
    return map_coordinates(_lat[seed], (p*s).T, order=1, mode='grid-wrap')

def bead(q, P):
    """distance from a chain of beads (x,f,u,r), counted in bead radii"""
    o = np.full(len(q), 99.)
    P = np.array(P, float)
    for a, b in zip(P, P[1:]):
        e = b[:3] - a[:3]
        t = np.clip((q - a[:3])@e/(e@e), 0, 1)
        o = np.minimum(
            o,
            np.linalg.norm(q - a[:3] - t[:, None]*e, axis=1)/(a[3] + t*(b[3] - a[3])))
    return o

egg = lambda q, c, r: np.linalg.norm((q - A(*c))/A(*r), axis=1)

def lidrim(q):
    """distance outside the edge of the eye opening, in head units. What stands well out in front of the ball, as the side of the nose does, is far from the edge"""
    o = np.full(len(q), 9.)
    for s in (1, -1):
        U, V, c, n = HF.onball(q - A(s*HF.EX, HF.EF, HF.EU), s)
        e = np.minimum(HF.edge(U, V, s), HF.tear(U, V) + .09)
        far = np.maximum(n - bulge(c) - .17, 0)
        o = np.minimum(
            o,
            np.where((c > 0) & (n < HF.ER + 1.6),
                     np.where(far > 0, np.hypot(np.maximum(e, 0), far*1.6), e), 9.))
        o = np.where((c > .05) & (n - bulge(c) < .022), 0.,
                     o)  # nothing grows on the inner side of a lid
    return o

FADE_S = [0, .5, 1, 1.5, 1.8, 2.1, 2.5, 3.0, 3.6]
FADE_Y = [
    -3.1, -2.5, -2.0, -1.6, -1.3, -1.0, -.7, -.4, 0, .35, .7, 1, 1.3, 1.6, 1.95, 2.5, 3.1
]
FADE_L = A(  # lightness (L* 0..100) of the coat of the face, by distance from the middle (across) and below the eyes (down), in half eye distances: measured on photographs of a real adult Thai cat, left and right averaged and smoothed
[90, 90, 90, 90, 89, 88, 86, 87, 88],
    [89, 88, 88, 85, 83, 80, 79, 83, 87],
    [78, 77, 74, 71, 69, 68, 69, 75, 84],
    [58, 57, 57, 62, 65, 65, 63, 67, 77],
    [29, 33, 47, 57, 62, 63, 59, 60, 70],
    [20, 25, 55, 67, 68, 64, 58, 55, 64],
    [15, 20, 43, 64, 65, 59, 53, 50, 61],
    [10, 14, 24, 43, 53, 51, 49, 48, 61],
    [9, 13, 18, 29, 28, 41, 50, 55, 66],
    [9, 13, 21, 19, 24, 38, 52, 61, 72],
    [9, 10, 17, 18, 27, 45, 60, 68, 76],
    [11, 11, 19, 21, 34, 52, 66, 73, 80],
    [11, 12, 31, 36, 43, 58, 71, 78, 83],
    [14, 20, 39, 46, 54, 66, 75, 81, 85],
    [32, 32, 47, 56, 63, 72, 79, 84, 86],
    [43, 49, 59, 68, 74, 79, 83, 86, 87],
    [62, 68, 74, 79, 82, 84, 86, 87, 88])
from palette import KIND, NAMES

def tone():
    """how light the coat is at every darkness, with the middle colours of the shader: the way back from a measured lightness to a darkness"""
    k = {
        n: np.array([((int(h[i:i + 2], 16)/255 + .055)/1.055)**2.4 for i in (1, 3, 5)])
        for n, h in zip(NAMES, KIND['seal'])
    }
    x = np.linspace(0, 1, 201)[:, None]
    r = lambda a, b: np.clip((x-a)/(b-a), 0, 1)
    c = k['body']*(1 - r(.04, .56)) + k['mid']*r(.04, .56)
    d = .85*k['point'] + .15*k['light']
    c = c*(1 - r(.42, .96)) + d*r(.42, .96)
    return x[:, 0], 116*np.cbrt(np.maximum(c@np.array([.2126, .7152, .0722]), .0089)) - 16

_x, _l = tone()
dark_of = lambda L: np.interp(L, _l[::-1], _x[::-1]
                              )  # the lightest is the cream of the body
PIC = np.array([78, 75, 71.5, 66, 61, 56.5, 48, 41, 35, 23.5, 14.5, 9])
PT = np.array(
    [0, .05, .15, .25, .35, .45, .55, .65, .75, .85, .95, 1.]
)  # what a darkness looks like in the finished picture (L*), measured on 65,000 places of a rendered face
FADE = np.interp(.93*FADE_L, PIC[::-1], PT[::-1])
from scipy.interpolate import RectBivariateSpline

_fade = RectBivariateSpline(FADE_Y, FADE_S, FADE, kx=2, ky=2, s=0)
_earT = {
    s:
    cKDTree((lambda e: e[0][e[2][:, 0] < .24])(HF.ear(
        s, turned=HF.TURN['L' if s > 0 else 'R'])))
    for s in (1, -1)
}  # the foot of each ear

def mask(p):
    """the dark face of a grown Thai cat: near black on nose, bridge, muzzle and under the eyes, a dark band up the forehead that is gone before the crown, a wide light patch between each eye and ear, brown cheeks that join the ear, and a dark spur at the foot of each ear"""
    k = np.nonzero((p[:, 1] < HEAD[1] + 2.45) & (p[:, 2] > HEAD[2] - 6.2))[0]
    out = np.zeros(len(p))
    q0 = tohead(p[k])
    q = np.c_[np.abs(q0[:, 0]), q0[:, 1:]]
    x, F, u = q.T
    o = HF.long(q)
    G = o[:, 1]
    ct, sn = np.cos(np.radians(18)), np.sin(np.radians(18))
    ang = np.arctan2(q0[:, 0], u - .6 + .25*(HF.EF + .05 - F))
    up = st(u, 1.7, 2.6)
    fan = np.cos(ang*23 + 1.4*cloud(q0, .6, 18)) + .7*np.cos(ang*51 + 2*cloud(q0, .9, 19))
    Y = ((F - HF.EF)*sn - (u - HF.EU)*ct)/HF.EX
    S = x/HF.EX + .17*np.maximum(HF.EF + .05 - F, 0)/HF.EX
    S = S + .05*cloud(q0, .45, 21)
    Y = Y + .17*fan*up*st(Y, -2.4, -1.2) + .06*cloud(q0, .45, 23)*up
    mid_ = 1 - st(S, .75, 1.7)
    Y = Y + .27*st(-Y, .4, 1.2)*mid_
    m = np.clip(_fade.ev(np.clip(Y, -3.1, 3.1), np.clip(S, 0, 3.6)), 0, 1)
    m = m + .16*mid_*st(m, .62, .95)
    m = m*(1 - st(u, -.8, -2.0)*(1 - st(G, 2.6, 6.0)))*st(
        G, -.6, 2.6)*(1 - st(u, -2.4, -3.2)*
                      (1 - st(G, 5.0, 6.2)))  # under the jaw it stops behind the chin
    spur = .64*st(
        bead(o, [(1.10, 3.80, 3.85, .36), (1.18, 4.25, 3.68, .34), (1.36, 4.75, 3.36, .28),
                 (1.52, 5.15, 3.02, .22),
                 (1.62, 5.5, 2.70, .16)]) + .22*cloud(q0, 1.2, 25), 2.5, .2)
    trace = .20*st(
        bead(o, [(2.30, 5.55, .90, .30), (2.95, 4.5, .75, .38), (3.45, 3.2, .50, .46),
                 (3.70, 2.0, .30, .56)]) + .22*cloud(q0, 1.2, 24), 3.2, .3)
    de = np.concatenate(
        [_earT[s].query(p[k][q0[:, 0]*s >= 0], workers=6)[0] for s in (1, -1)])
    dq = np.zeros(len(q))
    dq[np.concatenate([np.nonzero(q0[:, 0]*s >= 0)[0] for s in (1, -1)])] = de
    back = .84*st(dq + .16*cloud(q0, 1.2, 26) + .08*cloud(q0, 3., 27),
                  np.interp(x, [.8, 2.2, 3.4], [.62, 1.05, 1.30]), -.12)
    back = back*(1 - .72*st(G - (4.02 - .87*(x-.9)), .0, .75)*st(x, 1.0, 1.7))
    m = 1 - (1-m)*(1-spur)*(1-back)*(
        1-trace
    )  # the ear is black down to its foot: a pointed spur runs from its inner foot toward the brow, a dark haze lies round the rest of the foot
    lip = (.17 + .04*
           cloud(q0, 2.2, 28))*np.exp(-np.abs(x/(.95 + .10*cloud(q0, 1.6, 30)))**2.2)*st(
               u + .05*cloud(q0, 3., 29), -.95, -1.35)*st(u, -2.35, -1.45)*st(G, 6.2, 7.7)
    m = m*(1-lip)
    d = q0 - HF.TIP
    r = np.linalg.norm(d, axis=1)[:, None]
    d /= r + 1e-9
    m = m + 4*np.clip(m, 0, 1)*np.clip(1 - m, 0, 1)*(.018 + .030*st(m, .45, .8))*(
        cloud(d*(13 + .6*r), 1., 11) + cloud(d*(36 + 1.1*r), 1., 12))
    for s in (1, -1):  # a paler crescent under each eye, widest near the nose: it makes the eye look large and round
        U, V, c, n = HF.onball(q0 - A(s*HF.EX, HF.EF, HF.EU), s)
        e_ = np.hypot(np.maximum(HF.edge(U, V, s), 0), np.maximum(n - bulge(c) - .15, 0)*1.6)
        m = m*(1 - .42*(c > 0)*(n < HF.ER + 1.2)*st(e_ + .05*cloud(q0, 2.5, 31), .46, .10)*st(V, -.10, -.42)*st(U, .40, -.15))
    row = np.arctan2(u + 1.02, np.maximum(x - .30, .02))
    m = m + .10*np.cos(row*17 + 1.1*cloud(q0, 1.1, 32))*st(x, .75, 1.25)*st(x, 2.7, 1.7)*st(u, -.10, -.45)*st(u, -2.1, -1.5)*st(G, 6.0, 7.2)  # thin dark rows between the whiskers
    out[k] = np.clip(m, 0, 1.18)
    return out

from layout import J

def downleg(p):
    """how far down the hind leg a place lies: 0 hip, 1 knee, 2 heel, 3 ball of the foot; and how far it is from the bones"""
    t, dm = np.zeros(len(p)), np.full(len(p), 9.)
    for k, s in (('L', 1), ('R', -1)):
        m = np.nonzero((p[:, 0]*s >= 0) & (p[:, 1] > -2))[0]
        q = p[m]
        h, kn = J[k]['fem']
        hk, mt = J[k]['foot']
        P = [h, kn, hk, mt, mt + A(0, -2.7, -.55)]
        D, U = [], []
        for i in range(4):
            a, b = np.asarray(P[i], float), np.asarray(P[i + 1], float)
            u = np.clip((q-a)@(b-a)/((b-a)@(b-a)), 0, 1)
            D.append(np.linalg.norm(q - a - u[:, None]*(b-a), axis=1))
            U.append(i + u)
        D, U = np.array(D), np.array(U)
        d0 = D.min(0)
        w = np.exp(-(D - d0)/.8)
        T_ = (w*U).sum(0)/w.sum(0)
        a, b = np.asarray(P[1], float), np.asarray(P[2], float)
        u = np.clip((q-a)@(b-a)/((b-a)@(b-a)), 0, 1)
        re = (q - a - u[:, None]*(b-a))[:, 1]
        t[m] = T_ + .17*np.clip(re/1.9, -1, 1)*st(T_, .55, 1.0)*st(T_, 2.1, 1.7)
        dm[m] = d0  # the back edge of the shin darkens 2 cm higher up than its front
    return t, dm

def points(p):
    """how dark a hair is, 0 cream .. 1 darkest point colour: mask, two ears, four legs, tail (the ninth point is not modelled)"""
    z = p[:, 2] + 1.1*cloud(p, .45, 13) + .5*cloud(p, 1.3, 14)
    fore = p[:, 1] < -2
    dl, dd = downleg(p)
    inn = np.clip((2.6 - np.abs(p[:, 0]))/1.4, -1, 1)
    zf = z + 1.5*inn + 1.0*np.clip((p[:, 1] + 8.6)/2., -1, 1)
    leg = np.where(
        fore,
        np.interp(zf, [0, 2.5, 4, 7, 9.5, 11.5, 13.5, 15.5, 17.5, 19.5, 22.],
                  [.93, .92, .89, .83, .76, .67, .54, .37, .20, .08, 0])*
        st(p[:, 1], -4, -6.5),
        np.interp(dl + .10*cloud(p, .45, 13) + .05*cloud(p, 1.3, 14),
                  [.84, 1.0, 1.12, 1.24, 1.38, 1.60, 1.90, 2.12, 2.5, 3.0, 3.8],
                  [0, .08, .26, .48, .65, .73, .80, .86, .91, .93, .94])*st(dd, 4.8, 2.8))
    d, u, _ = taildist(p)
    ta = st(d, 4.6, 1.6)*st(u + .03*cloud(p, .8, 15), -.06, .17)*st(p[:, 1], 13.0, 17.5)
    cr = np.linalg.norm(
        (p - A(0, 16.0, 27.8))/A(1.05, 1.30, 1.0), axis=1) + .45*cloud(p, .8, 15)
    ru = .52*st(cr, 6.4, 1.0)*st(p[:, 2], 15.5, 23.)
    return np.maximum.reduce(
        [mask(p), leg, 1 - (1-ta)*
         (1-ru)]) + .25*st(d, 2.3, 1.6)*st(u + .05*cloud(p, .8, 15), .05, .30)*(
             p[:, 1] > 13)  # the dark of the tail begins on the croup

_TR = np.array([-16.5, -14.0, -11, -6, -1, 4, 8, 12, 15, 17.2, 18.8])
_TT = np.array([23.4, 26.0, 27.35, 27.65, 28.0, 28.5, 28.75, 28.7, 28.25, 27.65, 27.2])
_TB = np.array([20.8, 17.4, 15.2, 13.7, 13.4, 13.8, 14.6, 16.3, 18.9, 21.9, 24.3])

def toneb():
    k = {
        n: np.array([((int(h[i:i + 2], 16)/255 + .055)/1.055)**2.4 for i in (1, 3, 5)])
        for n, h in zip(NAMES, KIND['seal'])
    }
    x = np.linspace(0, 1, 201)[:, None]
    c = k['body'] + (k['back'] - k['body'])*x*(.72 + .28*(.55 + .40*x))
    return x[:, 0], 116*np.cbrt(c@np.array([.2126, .7152, .0722])) - 16

_xb, _lb = toneb()
shade_of = lambda L: np.interp(L, _lb[::-1], _xb[::-1])

def shade(p):
    """+1 dark brown .. 0 cream .. -1 white. The coat of the trunk by its lightness (L*), measured on a real adult Thai cat against white paper in the same photo: neck and shoulders 78 (the cream of the palette), thigh 67, flank 56, belly 52, saddle 42, rump 28"""
    x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]
    c1, c2 = cloud(p, .30, 16), cloud(p, .95, 17)
    y_ = y + 1.6*c1
    h = (z - np.interp(y, _TR, _TB))/(np.interp(y, _TR, _TT) -
                                      np.interp(y, _TR, _TB)) + .09*c1 + .04*c2
    cream = _lb[0]
    L = np.interp(h, [.05, .15, .25, .35, .45, .55, .65, .75, .85, .95],
                  [65, 62, 60, 58, 55, 50, 43, 34, 27, 23])
    R_ = np.interp(h, [.25, .45, .62, .80, .95], [64, 50, 33, 20, 17])
    L = L + (R_-L)*st(
        y_, 1.0, 10.5
    )  # set so that the finished picture shows the measured numbers: light from above lifts the back by up to 19 steps and leaves the belly as many darker
    thigh = st(np.sqrt(((x-4.2)/2.8)**2 + ((y-10.0)/5.5)**2 + ((z-18.0)/5.2)**2), 1.42, .42)
    L = L + (60-L)*.8*thigh
    root = st(y_, 12.5, 16.0)*st(z, 17.5, 22.5)*st(x, 4.6, 1.8)
    L = L + (24-L)*root
    s = st(y_ - 4.5*np.clip(.86 - h, 0, .6) + 1.1*c2, -13.0, -1.5)*st(h, 1.5, 1.12)
    L = cream + (L-cream)*s
    L = L + (2.2*c1 + 1.6*c2)*(.35 + .65*s)
    low = st(z, 14., 9.5)
    L = L + (60-L)*low*s
    b = shade_of(L)
    q = tohead(p)
    w = np.maximum(
        .30*st(y, -9.5, -13.5)*st(z, 28., 23.)*st(x, 3.8, 1.6),
        .30*st(q[:, 2], -.8, -2.0)*st(q[:, 1], -1.4, .4)*st(q[:, 1], 6.5, 4.5)*(z > 19))
    return np.clip(b*(1-w) - w, -1, 1)

def flow(p, n):
    q = tohead(p)
    d, u, ta = taildist(p)
    T = np.tile(A(0, 1, -.30), (len(p), 1))
    T[:, 2] -= .5*st(p[:, 2], 21, 16)
    w = st(p[:, 1], -9.5, -13.5)[:, None]
    T = T*(1-w) + w*A(0, .35, -1)
    l = st(p[:, 2], 17.5, 12.5)[:, None]
    T = T*(1-l) + l*A(0, .22, -1)
    toe = (st(p[:, 2], 3.0, 1.8))[:, None]
    T = T*(1-toe) + toe*A(0, -1, -.35)
    T[:, 0] += np.sign(p[:, 0])*.9*st(np.abs(p[:, 0]), .05, .7)*st(d, 4.6, 2.6)*st(
        p[:, 1], 15.0, 16.6)*st(p[:, 2], 18.5, 21.5)
    wt = (st(d, 2.6, 1.4)*(p[:, 1] > 15.5))[:, None]
    T = T*(1-wt) + wt*ta
    r = q - HF.TIP
    r /= np.linalg.norm(r, axis=1)[:, None] + 1e-9
    r[:, 2] -= .25*tuft(q)
    c, s = np.cos(PITCH), np.sin(PITCH)
    rb = np.c_[r[:, 0], -(r[:, 1]*c - r[:, 2]*s), r[:, 1]*s + r[:, 2]*c]
    wh = (st(q[:, 1], -.5, 2.0)*st(q[:, 2], -4, -2.2)*(p[:, 2] > 20))[:, None]
    T = T*(1-wh) + wh*rb
    T -= n*(T*n).sum(1)[:, None]
    return T/(np.linalg.norm(T, axis=1)[:, None] + 1e-9)

BUST = 'BUST' in os.environ

def tuft(q):
    """the band of longer pale hair in front of the ears"""
    a = HF.long(np.c_[np.abs(q[:, 0]), q[:, 1:]])
    return st(
        bead(a, [(1.45, 3.95, 3.30, .42), (2.40, 3.30, 2.35, .50),
                 (3.35, 2.55, 1.30, .50)]), 1.5, .4)

def smooth(f, x, n, it, norm=True):
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.vstack([e, e[:, ::-1]])
    W = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(x), )*2).tocsr()
    dg = np.asarray(W.sum(1)).ravel()[:, None]
    for _ in range(it):
        x = (W@x)/dg
        if norm:
            x -= n*(x*n).sum(1)[:, None]
            x /= np.linalg.norm(x, axis=1)[:, None] + 1e-9
    return x

def sample(v, f, cnt, w=None):
    a = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)/2
    ar = a.sum()
    a = a if w is None else a*w[f].mean(1)
    c = np.cumsum(a)
    i = np.searchsorted(c, rng.random(cnt)*c[-1]).clip(0, len(f) - 1)
    r1, r2 = np.sqrt(rng.random(cnt)), rng.random(cnt)
    return i, np.c_[1 - r1, r1*(1-r2), r1*r2], ar

TV = cKDTree(v)

def cling(S, p, n, c):
    """every point of a hair keeps the height above the skin that it would have on a flat place; c = how strongly it is drawn to the skin"""
    for k in range(1, S.shape[1]):
        j = TV.query(S[:, k], workers=8)[1]
        g = ((S[:, k] - v[j])*N[j]).sum(1)
        fl = np.maximum(((S[:, k] - p)*n).sum(1), .012*k)
        dz = fl - g
        S[:, k] += N[j]*(dz*np.where(dz < 0, c, 1.))[:, None]
    return S

def tufts(p, d, per=85):
    """a coat lies in locks: a slim patch of skin, about 2 mm across and 6 mm along the lie, sends its hairs to one tip. per hair: its lock, how far the lock turns out of the lie (one in five by 5 to 10 degrees), how light it is among the others, how long, and the hair in its middle"""
    m = len(p)
    g = rng.choice(m, m // per, replace=False)
    j = cKDTree(p[g]).query(p, k=9, workers=8)[1]
    best = np.full(m, 9e9)
    own = np.zeros(m, int)
    for k in range(9):
        e = p - p[g[j[:, k]]]
        al = (e*d).sum(1)
        q_ = (e*e).sum(1) - al*al*(1 - .34**2)
        w = q_ < best
        best = np.where(w, q_, best)
        own = np.where(w, j[:, k], own)
    c = len(g)
    t = np.where(
        rng.random(c) < .20,
        rng.choice([-1., 1.], c)*rng.uniform(5, 10, c),
        rng.normal(size=c)*2.5)
    return own, np.radians(t)[own], np.clip(rng.normal(size=c), -2, 2)[own], np.clip(
        rng.normal(size=c), -2, 2)[own], g

def strands(p, n, d, L, lift, curve, K=6, jit=.13, lock=None, wave=.0, cl=None, tf=None,
            pull=.0):
    m = len(p)
    d = d + rng.normal(size=(m, 3))*jit
    d -= n*(d*n).sum(1)[:, None]
    d /= np.linalg.norm(d, axis=1)[:, None] + 1e-9
    t = np.linspace(0, 1, K)[None, :, None]
    L = L[:, None, None]
    lift = (np.zeros((m, 1)) + lift)[:, :, None]
    S = p[:, None] + L*(d[:, None]*t*np.cos(lift) + n[:, None]*
                        (np.sin(lift)*t - curve*t*t) - n[:, None]*.02)
    if wave:
        S = S + np.cross(n, d)[:, None]*L*(rng.normal(size=(m, 1, 1))*wave*t*t)
    if lock is not None:  # ยายสาย's locks: hairs lean toward a guide hair, more at the tip; light, or a sleek coat turns to pebbles
        for share, force in ((70, .08), (26, .30), (9, .18)):
            g = rng.choice(m, m // share, replace=False)
            near = cKDTree(p[g]).query(p, workers=6)[1]
            S += (S[g[near]] - S)*(rng.uniform(.2, 1, len(g))[near]*force*lock)[:, None,
                                                                                None]*t**1.5
    if tf is not None:
        g = tf[4]
        S += (S[g[tf[0]]] - S)*(pull*rng.uniform(
            .55, 1.25, m))[:, None, None]*t**1.6  # the tips of a lock draw together
    return S if cl is None else cling(S, p, n, cl)

q = tohead(v)
qo = HF.long(np.c_[np.abs(q[:, 0]), q[:, 1:]])  # the same places on the long head
haw = np.zeros(len(v))
for s in (1, -1):
    U, V_, c, n = HF.onball(q - A(s*HF.EX, HF.EF, HF.EU), s)
    haw = np.maximum(
        haw, (c > 0)*(n < HF.ER + .30)*(n > HF.ER - .25)*st(HF.edge(U, V_, s), .03, -.04)*
        st(np.hypot(U - HF.BLUE[0], V_ - HF.BLUE[1]), HF.BLUE[2] - .02, HF.BLUE[2] + .02)*st(U, -.45, -.60))  # the third eyelid in the inner corner
D = smooth(f, flow(v, N), N, 14)
P = points(v)
o = lidrim(q)
up = v[:, 2] > 20
o = np.where(up, o, 9.)
face_ = up*st(q[:, 2], -3.6, -1.9)
hd = st(
    qo[:, 1], 2.0, 5.0
)*face_  # the face ends under the jaw: throat and chest carry the longer coat of the neck
nu = q[:, 2]
nx = np.abs(q[:, 0])
nw = np.interp(nu, [-.68, -.62, -.50, -.40, -.32, -.22, -.10, .02, .14, .30],
               [.0, .10, .15, .185, .25, .42, .59, .69, .73, .71])
nd = np.maximum(
    nx - nw,
    np.maximum(
        nu -
        np.interp(nx, [0, .15, .31, .48, .62, .74], [.50, .49, .45, .36, .23, .06]),
        -.68 - nu))
nd = np.maximum(nd, 6.98 - q[:, 1])
nl = np.where(up, st(nd, -.01, .09), 1.)
L = np.full(len(v), 1.12)
L += .22*st(v[:, 2], 20, 15.5)*(v[:, 2] > 13.5)
L += .10*st(v[:, 1], -6.5, -12.)*st(v[:, 2], 28, 22)*(
    v[:, 2] > 13.5
)  # one short sleek coat; it grows a little longer toward throat and belly, without a step
L += .22*st(v[:, 1], 13.0, 17.0)*st(v[:, 2], 10, 15)*st(v[:, 2], 26,
                                                        21)  # belly, chest, breeches
hw = st(q[:, 1], .2, 2.5)*st(v[:, 1], HEAD[1] + 1.65, HEAD[1] - .35)*face_
face = np.interp(qo[:, 1], [2, 4, 6, 7.5, 8.6, 9.2], [.74, .55, .38, .27, .19, .16])
face = face*(1 - (1 - st(np.abs(q[:, 0]), .45, 1.2))*st(q[:, 2], -1.0, -.35)*
             (1 - np.interp(qo[:, 1], [4, 6, 8], [1, .75, .65]))) + .10*st(
                 q[:, 2], -1.1, -1.6)*st(qo[:, 1], 6.5, 8.)
jowl = st(egg(qo, (3.0, 3.0, -1.5), (1.4, 2.4, 1.3)), 1.6, .4)
L = L*(1-hw) + hw*(face + .36*tuft(q) + .38*jowl)
lw = st(v[:, 2], 15, 9)
L = L*(1-lw) + lw*.52
L = np.where(v[:, 2] < 2.6, np.minimum(L, .34), L)
td, tuu, _ = taildist(v)
L = np.where((td < 1.9) & (v[:, 1] > 16), 1.02 - .66*st(tuu, .950, .997),
             L)  # short on the very end, or a pale wisp stands there against the light
cu_ = np.minimum(HF.cup(q, 1), HF.cup(q, -1))
in_ = st(cu_, .10, -.06)*up
P = np.maximum(P, .92*in_)
L = L*(1 - .80*in_)
L *= 1 - .42*st(
    bead(qo, [(1.10, 3.95, 3.70, .30),
                                            (1.25, 3.30, 3.72, .36),
                                            (1.38, 2.60, 3.45, .34)]), 1.5, .4
)*up  # round the inner foot of the ear the coat of the crown is short, so no tuft stands there
L *= 1 - .30*st(nx, 1.5, .9)*st(nu, 2.9, 3.4)*st(q[:, 1], .6, 1.4)*st(q[:, 1], 4.0, 3.2)*up  # the crown is sleek: from the front one sees one level line from ear to ear
lipf = st(nx, .35, .75)*st(nu - np.interp(nx, HF.MOUTH[:, 0], HF.MOUTH[:, 1]), .50, .06)*st(
    nu - np.interp(nx, HF.MOUTH[:, 0], HF.MOUTH[:, 1]), -.02, .05)*st(qo[:, 1], 6.0, 6.9)*up
L = L + .15*lipf  # the hair of the upper lip hangs over the ends of the mouth line
L *= nl*(.22 + .78*st(o, .08, .44))*st(o, .004, .036)
L = np.where(v[:, 2] < .18, 0, L)
np.savez_compressed(R + '/skin-paint.npz', P=P.astype('f4'), nose=(1 - nl).astype('f4'),
                    haw=haw.astype('f4'), rim=(1 - st(o, .004, .036)).astype('f4'),
                    shade=shade(v).astype('f4'))

def streak(p, d, seed, w, l):
    """noise drawn out along the lie of the hair: locks about 1/w cm wide and 2 l cm long; spread 1"""
    o = sum(cloud(p + d*t, w, seed) for t in np.linspace(-l, l, 9))
    return (o/o.std()).astype('f4')

def locks(p, d, h):
    return streak(p, d, 41, 3.2, .9)*(1-h) + streak(p, d, 42, 7., .35)*h

def ripple(p, n, d, h):
    """where the skin of neck and chest folds, a short coat opens in soft rows across the lie of the hair: how much, and the rows"""
    w = (.18 + .82*st(p[:, 1], -5., -9.5)*st(p[:, 2], 14., 18.5)*
         (1 - .85*st(n[:, 2], .05, .45)))*st(p[:, 2], 11., 15.)*(1-h)
    return w, np.clip(streak(p, np.cross(n, d), 47, 1.15, 1.0), -1.3, 2.)

def tipbend(p):
    """the last hairs of the tail bend inward and close to a round brush"""
    d, u, _ = taildist(p)
    return (st(u, .88, .985)*(d < 1.9)*(p[:, 1] > 16))[:, None, None]

def tailend(p, n):
    """on the round end of the tail the hairs stand along the tail, not flat to the skin: how much, 0..1"""
    d, u, ta = taildist(p)
    return st((n*ta).sum(1), .35, .85)*(d < 1.9)*(u > .9)

def shine(p, s, h=0.):
    """how light one hair is among its neighbours, 0..1: single hairs differ a little, whole locks differ more, as on a real sleek coat"""
    return np.clip(
        .5 + .18*rng.normal(size=len(p)) + (.045 + .075*h)*s + .045*cloud(p, .7, 32), 0, 1)

out = {}

def pack(nm, S, **k):
    out[nm] = S.reshape(-1, 3).astype('f4')
    [out.__setitem__(nm + '|' + a, b.astype('f4')) for a, b in k.items()]
    print(nm, len(S))

OUT, UNDER = 700, 620
dens = 1 + 1.6*hd
thin = 1 - .30*hd  # the face carries more and finer hairs
ta = lambda w: (np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]),
                               axis=1)/2*w[f].mean(1)).sum()
CNT = int(OUT*ta(dens))
i, b, ar = sample(v, f, CNT, dens)
mix = lambda x: (x[f[i]]*(b[..., None] if x.ndim > 1 else b)).sum(1)
p = mix(v)
n = mix(N)
n /= np.linalg.norm(n, axis=1)[:, None]
kd = rng.random(CNT)
gd, fly = kd < .20, kd > .955
l = mix(L)*np.where(fly, rng.uniform(1.12, 1.42, CNT),
                    np.where(gd, rng.uniform(.95, 1.16, CNT), rng.uniform(.70, 1.05, CNT)))
k = l > .05
p, n, l, d, h, tf, gd, fly = p[k], n[k], l[k], mix(D)[k], mix(hd)[k], mix(
    tuft(q)*up
)[k], gd[k], fly[
    k]  # one hair in five is a strong guard hair; a few fly free; print('area',round(ar),'cm2')
ru = st(p[:, 1], -7.5, -11.)*st(p[:, 2], 18.5, 22)*(1-h)*(1 - .6*st(n[:, 2], .05, .45))
br = (cloud(p, .8, 3)*.08 + cloud(p, .25, 4)*.06)*(1 + .9*ru)
d = d + np.cross(n, d)*(br*(1 - .4*h))[:, None]
pj = p + rng.normal(size=p.shape)*(.26 + .04*h)[:, None]
lk = locks(p, d, h)
rw, rp = ripple(p, n, d, h)
tf_ = tufts(p, d)
sl = (1-h)*st(l, .35, .8)
d = d + np.cross(n, d)*np.tan(tf_[1]*sl)[:, None]
d /= np.linalg.norm(d, axis=1)[:, None]
l = l*(1 + (.015 + .035*h + .02*ru)*lk + .05*rw*rp + .03*sl*tf_[3])
lift = np.radians(6.5 + 7.5*h) + rng.random(len(p))*(
    .13 + .07*h) - .08*tf + (.006 + .014*h + .022*ru)*lk + .085*rw*rp + fly*rng.uniform(
        .10, .20 + .26*h, len(p)) + .20*tf*st(tohead(p)[:, 2], 2.9, 1.2)
lift = lift + (1.35-lift)*tailend(p, n)
inside = lambda p: (lambda q: st(np.minimum(HF.cup(q, 1), HF.cup(q, -1)), .10, -.06)*
                    (p[:, 2] > 24))(tohead(p))
ptc = np.maximum(points(pj), .92*inside(p))
ptc = ptc + h*(.05 + .55*np.clip(ptc, 0, 1)*
               (1 - np.clip(ptc, 0, 1)))*rng.normal(size=len(p))
pack(
    'Fur',
    strands(p, n, d, l, lift[:, None], .13 + .46*tipbend(p), K=6,
            lock=(1 - .45*h)*np.where(fly, .25, 1.), wave=.10,
            cl=(.88 - .45*h)*np.where(fly, .35, 1.), tf=tf_,
            pull=.13*sl*np.where(fly, .2, 1.)), pt=np.clip(ptc, 0, 1.25), bk=shade(pj),
    rnd=np.clip(
        shine(p, lk, h) + .05*rw*rp + .04*sl*tf_[2] + gd*.18*rng.normal(size=len(p)), 0,
        1), rad=mix(thin)[k]*
    np.where(gd, rng.uniform(1.8, 2.5, len(p)), rng.uniform(.75, 1.15, len(p))))
n0 = len(p)
out['nouter'] = np.array(n0)
# the undercoat: shorter, finer, softer and paler, standing up more; it fills the coat between the outer hairs
CU = int(UNDER*ta(dens))
i, b, _ = sample(v, f, CU, dens)
p = mix(v)
n = mix(N)
n /= np.linalg.norm(n, axis=1)[:, None]
l = mix(L)*rng.uniform(.45, .68, CU)
k = l > .05
p, n, l, d, h = p[k], n[k], l[k], mix(D)[k], mix(hd)[k]
d = d + np.cross(n, d)*((cloud(p, .8, 3)*.08 + cloud(p, .25, 4)*.06)*(1 - .4*h))[:, None]
pj = p + rng.normal(size=p.shape)*(.26 - .12*h)[:, None]
rw, rp = ripple(p, n, d, h)
F2 = strands(p, n, d, l, (np.radians(17 + 9*h) + .085*rw*rp)[:, None] + rng.random(
    (len(p), 1))*.22, .10 + .46*tipbend(p), K=6, jit=.22, lock=1 - .45*h,
             cl=.88 - .45*h).reshape(-1, 3).astype('f4')
out['Fur'] = np.vstack([out['Fur'], F2])
for a, x in dict(pt=np.maximum(points(pj), .92*inside(p))*.94, bk=shade(pj)*.8, rnd=shine(
        p, locks(p, d, h), h), rad=.55*mix(thin)[k]).items():
    out['Fur|' + a] = np.r_[out['Fur|' + a], x.astype('f4')]
print('with undercoat', len(out['Fur|pt']), 'hairs', round(time.time() - t0, 1), 's')
for s in 'LR':
    ev, ef, ei = Z[f'ear{s}v'].astype(float), Z[f'ear{s}f'], Z[f'ear{s}i']
    en = normals(ev, ef)
    du = np.gradient(ev.reshape(2, HF.EARN, HF.EARM, 3), axis=1).reshape(-1, 3)
    du -= en*(du*en).sum(1)[:, None]
    du /= np.linalg.norm(du, axis=1)[:, None] + 1e-9
    c = 300000
    i, b, _ = sample(ev, ef, c)
    mix = lambda x: (x[ef[i]]*(b[..., None] if x.ndim > 1 else b)).sum(1)
    p, n, d, I = mix(ev), mix(en), mix(du), mix(ei)
    n /= np.linalg.norm(n, axis=1)[:, None]
    ins = I[:, 1] > .5
    T_, a_ = I[:, 0], I[:, 2]
    edge = np.abs(a_)
    furn = ins & (rng.random(c) < .22*st(T_, .62, .08)*st(a_, .0, -.6)*st(T_, .0, .05))
    keep = furn | (
        rng.random(c) < np.where(ins, .38 + .62*st(edge, .55, .92),
                                 .72 + .28*st(edge, .80, .95))
    )  # pale hairs sweep out from the inner edge; short fine down in the dusky hollow; a dense dark rim
    foot_ = st(T_, .32, .06)*st(
        -a_, .1, .6)  # at the inner foot of the ear the hair is short and lies flat
    l = np.where(ins, .40 + .10*st(edge, .6, .9) + .25*st(a_, .2, -.7),
                 (.30 + .14*st(T_, .20, .04))*(1 - .62*foot_))*rng.uniform(.7, 1.2, c)*(
                     1 - .70*st(T_, .60, .98))*(1 - .42*st(edge, .60, .96)*st(T_, .02, .20))
    l = np.where(furn, rng.uniform(.8, 2.0, c)*(1 - .62*T_/.62), l)
    side = np.cross(n, d)
    side *= np.sign((side*np.gradient(ev.reshape(2, HF.EARN, HF.EARM, 3), axis=2).reshape(
        -1, 3)[ef[i][:, 0]]).sum(1))[:, None]
    d = np.where(
        furn[:, None], .75*d + side*rng.uniform(.8, 1.7, (c, 1)),
        d + side*np.sign(a_)[:, None]*(np.where(ins, .45, .12)*st(edge, .80, .98))[:, None])
    k = keep
    # the long pale hairs do not follow the wall of the cup: they fan out across the opening, sideways and up
    sg = 1 if s == 'L' else -1
    eg = ev.reshape(2, HF.EARN, HF.EARM, 3)[0]
    nr = lambda x: x/np.linalg.norm(x)
    e_in = nr(eg[int(.80*HF.EARN), 0] - eg[int(.12*HF.EARN), 0])
    e_ch = nr(eg[int(.25*HF.EARN), -1] - eg[int(.25*HF.EARN), 0])
    e_op = nr(head(sg*.70, .70, .05) - head(0, 0, 0))
    mm = rng.uniform(.10, .74, (c, 1))
    fd = (1-mm)*e_ch + mm*e_in + rng.uniform(.04, .34, (c, 1))*e_op
    fd /= np.linalg.norm(fd, axis=1)[:, None]
    fn = A(0, -.25, 1) - fd*(fd@A(0, -.25, 1))[:, None]
    fn /= np.linalg.norm(fn, axis=1)[:, None]
    d = np.where(furn[:, None], fd, d)
    n = np.where(furn[:, None], fn, n)
    pack(
        'Ear' + s,
        strands(p[k], n[k], d[k], l[k], (
            np.where(furn[k], .10,
                     np.where(ins[k], .44 - .26*st(T_[k], .30, .70), .075 - .06*foot_[k])) +
            np.where(furn[k], 0, .26 - .22*foot_[k])*st(edge[k], .88, .985))[:, None], .10,
                wave=.14),
        pt=np.where(
            furn[k], np.clip(.58 + .35*T_[k] + .16*rng.normal(size=k.sum()), .12, 1.),
            np.where(
                ins[k],
                np.clip(
                    .66 + .34*np.maximum(st(edge[k], .62, .94), st(T_[k], .55, .86)) + .15*
                    (1 - .65*st(T_[k], .35, .75))*rng.normal(size=k.sum()), .3, 1.),
                1.)), bk=np.where(ins[k], .35, 0.), rnd=rng.random(k.sum()),
        rad=np.where(furn[k], 1.5, np.where(ins[k], 1.35, 1.15))*
        rng.uniform(.75, 1.3, k.sum()))
    ft_ = T_[k]
    out[f'Ear{s}|pt'] = (
        out[f'Ear{s}|pt']*np.where(furn[k], 1., 1 - .10*st(ft_, .12, .0))).astype(
            'f4')  # dark down to the foot, where the haze on the head takes over
# whiskers in four rows, thin brow hairs; each starts on the skin itself
W = []
WR = []
fr = np.nonzero(up & (q[:, 1] > 3.2))[0]
nf = lambda f_: float(HF.short(A(0, f_, 0))[1])  # a length along the long head, on this one

def onskin(x, u, f0=4.7):
    c = fr[(np.abs(q[fr, 0] - x) < .06) & (np.abs(q[fr, 2] - u) < .06) & (q[fr, 1] > f0)]
    return v[c[q[c, 1].argmax()]] if len(c) else head(x, 6.6, u)

def onside(s, f_, u, x0=.5):
    c = fr[(q[fr, 0]*s > x0) & (np.abs(q[fr, 1] - f_) < .05) & (np.abs(q[fr, 2] - u) < .05)]
    return v[c[(q[c, 0]*s).argmax()]] if len(c) else head(s*1.35, f_, u)

for s in (1, -1):
    for r, cn in enumerate((3, 4, 4, 3)):
        for c in range(cn):
            a = onside(s, nf(8.40 - .37*c - .07*(r%2)) + rng.normal()*.025,
                       -.30 - .185*r + .035*c + rng.normal()*.02)
            e = A(s*(1.0 + .12*rng.normal()), -.10 + .26*c + .10*rng.normal(),
                  .22 - .23*r + rng.normal()*.08)
            e /= np.linalg.norm(e)
            ln = rng.uniform(3.4, 5.4)*(.62 + .16*c)
            t = np.linspace(0, 1, 8)[:, None]
            W.append(a + e*ln*t + A(0, 1.0, -1.0)*t**2*ln*rng.uniform(.18, .38))
            WR.append(rng.uniform(.62, 1.0))
    for c in range(2):
        a = onskin(s*(1.28 + .22*c), 2.34 - .05*c, 3.4)
        e = A(s*(.42 + .10*c), -.30 + .2*rng.random(), .85)
        e /= np.linalg.norm(e)
        ln = rng.uniform(1.8, 3.0)
        t = np.linspace(0, 1, 8)[:, None]
        W.append(a + e*ln*t + A(s*.25, 1.0, -.25)*t*t*ln*rng.uniform(.35, .60))
        WR.append(.40)
pack('Whiskers', np.array(W))
out['Whiskers|rad'] = np.array(WR, 'f4')
if not BUST:
    Zm = np.load(R + '/meat.npz')
    v, f = Zm['v'].astype(float), Zm['f']
    N = normals(v, f)
    W_, G, D, S = MU.assign(v)
    G = smooth(f, G[:, None], N, 3, False)[:, 0]
    v2 = v + N*(-.24*(1 - np.clip(G/.24, 0, 1))**1.6 + .05*np.clip(G/.6, 0, 1))[:, None]
    N2 = normals(v2, f)
    D = D - N2*(D*N2).sum(1)[:, None]
    D /= np.linalg.norm(D, axis=1)[:, None] + 1e-9
    pale = np.array([n in MU.PALE for n in MU.NAMES], float)
    LEG = np.array([
        any(k in n for k in ('carpi', 'digitorum', 'Brachiorad', 'Pronators', 'Gastroc',
                             'Tibialis', 'Peroneus', 'Flexors')) for n in MU.NAMES
    ], float)
    ten = np.maximum(pale[W_], st(S, .72, .98)*LEG[W_]*.9)
    same = (W_[f[:, 0]] == W_[f[:, 1]]) & (W_[f[:, 1]] == W_[f[:, 2]])
    np.savez_compressed(R + '/flesh.npz', v=v2.astype('f4'), f=f, w=W_.astype('i4'),
                        g=G.astype('f4'), ten=ten.astype('f4'), d=D.astype('f4'))
    c = 420000
    i, b, _ = sample(v2, f[same], c)
    ff = f[same]
    mix = lambda x: (x[ff[i]]*(b[..., None] if x.ndim > 1 else b)).sum(1)
    p, n, d = mix(v2), mix(N2), mix(D)
    n /= np.linalg.norm(n, axis=1)[:, None]
    l = np.minimum(1.0, .25 + mix(G)*2.2)*rng.uniform(.7, 1.1, c)
    l *= 1 - .7*st(tohead(p)[:, 1], 2, 5)
    pack('Fibres', strands(p, n, d, l, .05, .0, jit=.03), pt=mix(ten),
         bk=W_[ff[i][:, 0]].astype(float), rnd=rng.random(c))
np.savez(R + '/strands.npz', **out)
print(round(time.time() - t0, 1), 's')
