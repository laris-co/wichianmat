"""headform.py: the head of the grown Siamese as soft clay, in head units (1 unit = HS cm; x left, f forward from the neck joint, u up).
A long wedge from the ears to the muzzle: brain case and cheekbones as one loft, muzzle as a second one, brow, nose, whisker pads, chin, lids round the eyeball."""
import numpy as np
from scipy.interpolate import PchipInterpolator as Pch
from sdf import *
from layout import *
from scipy.ndimage import map_coordinates
from eyeplace import EX, EF, EU, ER, AZ, SL, HALF, IN, EYE, GAZE, LID, BLUE, eyeframe, rims, tear, edge, onball, bulge, ray, sm as ease
#        f     top    bottom  half   at     e up  e low
SKULL = [(-1.7, .95, -1.55, 1.65, .05, 2.0, 2.0), (-.8, 2.15, -1.95, 2.42, .30, 2.05, 1.95),
         (.2, 3.18, -2.36, 3.16, .50, 2.1, 2.0), (1.2, 3.62, -2.76, 3.76, .56, 2.65, 2.2),
         (2.2, 3.74, -2.96, 4.00, .40, 2.85, 2.4),
         (3.1, 3.64, -2.94, 3.92, .20, 2.65, 2.45),
         (3.9, 3.35, -2.80, 3.56, 0., 2.20, 2.4),
         (4.7, 2.84, -2.58, 2.94, -.14, 1.80, 2.3),
         (5.4, 2.10, -2.30, 2.16, -.24, 1.2, 2.2), (6.1, 1.25, -1.78, 1.36, -.26, 1.1, 2.0),
         (6.7, .70, -1.20, .76, -.28, 1.6, 2.0), (7.1, .12, -.70, .30, -.28, 2.0, 2.0)]
MUZZLE = [
    (3.2, 2.80, -2.30, 3.30, -.30, 1.9, 2.2), (4.1, 2.62, -2.42, 3.00, -.38, 1.7, 2.3),
    (4.8, 2.24, -2.42, 2.64, -.46, 1.45, 2.4), (5.5, 1.68, -2.32, 2.18, -.54, 1.35, 2.4),
    (6.1, 1.16, -2.14, 1.76, -.60, 1.40, 2.4), (6.6, .80, -1.86, 1.36, -.64, 1.45, 2.3),
    (7.0, .46, -1.50, .98, -.66, 1.45, 2.2), (7.3, .12, -1.10, .58, -.62, 1.6, 2.0),
    (7.48, -.20, -.70, .20, -.48, 2.0, 2.0)
]  # short and broad: one cone that grows out of the cheeks, so that no groove runs round the mouth
MOUTH = np.array(
    [(0, -.88), (.10, -.92), (.25, -1.00), (.42, -1.10), (.64, -1.23), (.88, -1.35),
     (1.15, -1.45), (1.42, -1.52), (1.68, -1.56), (1.9, -1.58)]
)  # |x|, u of the line between the lips: from the middle it only falls to both sides, as in every photographed cat; a line that climbs again is a human smile

_NEW = [-1.7, 0, 1.55, 2.98, 4.68, 5.55, 6.60, 7.42, 7.80]
_OLD = [-1.7, 0, 1.62, 4.02, 5.95, 6.90, 8.20, 9.00, 9.35]
TIP = np.array([0, 7.74, .12])  # the point of the nose: the hair of the face lies away from it

def long(q):
    """the same place on the longer head of version one. Whiskers, hair lengths and the dark haze round the ears were measured there"""
    q = np.array(q, float)
    q[..., 1] = Pch(_NEW, _OLD, extrapolate=True)(q[..., 1])
    return q

def short(q):
    """the way back: a place of the long head, on this one"""
    q = np.array(q, float)
    q[..., 1] = Pch(_OLD, _NEW, extrapolate=True)(q[..., 1])
    return q

def loft(g, P, k, b=None):
    """solid with superellipse sections along f, turned into a true distance by its own slope"""
    P = np.array(P, float)
    f0, f1 = P[0, 0], P[-1, 0]
    ff = np.linspace(f0, f1, 1200)
    tb = np.stack([Pch(P[:, 0], P[:, i])(ff) for i in range(1, 7)]).astype('f4')
    lo = np.full(3, 99.)
    hi = -lo
    for x in (-1, 1):
        for f in (f0 - 1, f1 + 1):
            for u in (-1, 1):
                c = head(x*(P[:, 3].max() + 1), f, (P[:, 1].max() + 1) if u > 0 else
                         (P[:, 2].min() - 1))
                lo = np.minimum(lo, c)
                hi = np.maximum(hi, c)
    b = g.box(lo, hi)
    q = tohead(g.pts(b))
    t_ = np.clip((q[..., 1] - f0)/(f1-f0)*1199, 0, 1198.99).astype('f4')
    i = t_.astype('i4')
    t_ -= i
    top, bot, w, m, eu, el = [c[i]*(1-t_) + c[i + 1]*t_ for c in tb]
    x = np.abs(q[..., 0])
    du = q[..., 2] - m
    up = du > 0
    r = np.where(up, top - m, m - bot)
    ar = np.abs(du)/r
    bl = np.clip((ar-.12)/.55, 0, 1)
    bl = bl*bl*(3 - 2*bl)
    e = 2 + (np.where(up, eu, el) - 2)*bl
    F = ((x/w)**e + ar**e + 1e-9)**(1/e) - 1
    G = np.gradient(F, g.h)
    n = np.sqrt(sum(c*c for c in G))
    d = F/np.maximum(n, .30/(np.minimum(w, np.minimum(top - m, m - bot))*HS))
    end = np.maximum(f0 - q[..., 1], q[..., 1] - f1)*HS
    g.add(b, np.where(end > 0, np.hypot(np.maximum(d, 0), end), d).astype('f4'), k)

c_, s_ = np.cos(PITCH), np.sin(PITCH)
Rh = np.array([[1, 0, 0], [0, -c_, s_], [0, s_, c_]])

def turn(yaw=0., roll=0., pitch=0.):
    """axes of a tilted ellipsoid: yaw about up, roll about forward, pitch about x (degrees)"""
    y, r, p = np.radians([yaw, roll, pitch])
    Y = np.array([[np.cos(y), np.sin(y), 0], [-np.sin(y), np.cos(y), 0], [0, 0, 1]])
    O = np.array([[np.cos(r), 0, np.sin(r)], [0, 1, 0], [-np.sin(r), 0, np.cos(r)]])
    X = np.array([[1, 0, 0], [0, np.cos(p), np.sin(p)], [0, -np.sin(p), np.cos(p)]])
    return X@O@Y

def base(g, sig=.15):
    """soften the joins of the big forms: a small blur of the distance field, faded out toward the neck"""
    from scipy.ndimage import gaussian_filter as gf
    b = g.box((-5.6, HEAD[1] - 13., HEAD[2] - 9.9), (5.6, HEAD[1] + 2.95, HEAD[2] + 6.2))
    d = g.D[b]
    w = np.clip((tohead(g.pts(b))[..., 1] + .4)/1.2, 0, 1).astype('f4')
    g.D[b] = d*(1-w) + w*gf(np.clip(d, -2.5, 2.5), sig/g.h, mode='nearest')

NC, NN_, ND = np.array([0, 7.42, .14]), np.array([0, .985,
                                                  -.173]), np.array([0, .173, .985])
NW = (
    .50, .33, .42
)  # nose: middle, the way its flat front faces, the way up along it; half width, half depth, half height

def nosebox(g):
    """the end of the nose: a small rounded block with a flat front that faces forward and a little down, wider below than above. A ball there makes a toy bear"""
    b = g.box(head(*NC) - 1.3, head(*NC) + 1.3)
    r = tohead(g.pts(b)) - NC
    n, t = r@NN_, r@ND
    w = NW[0]*(1 - .16*np.clip(t/NW[2], -1, 1))
    F = ((np.abs(r[..., 0])/w)**3.0 + (np.abs(n)/NW[1])**2.8 +
         (np.abs(t)/NW[2])**2.6 + 1e-9)**(1/2.8) - 1
    G = np.gradient(F, g.h)
    g.add(b, (F/np.maximum(np.sqrt(sum(c*c for c in G)), 1.2)).astype('f4'), ((.10 + .16*ease((t+.10)/.35))*HS).astype('f4'))  # above it grows out of the bridge without a ring round it, below it stays crisp

def temple(g, sig=.34):
    """between brow, ear and cheek the head is one soft slope: the edge where the flat place in front of the ear meets the round cheek is rubbed away, or it reads as the rim of a hood"""
    from scipy.ndimage import gaussian_filter as gf
    P = np.array([(.95, 3.95, 3.45), (1.80, 3.65, 2.90), (2.62, 3.20, 2.20),
                  (3.20, 2.70, 1.35), (3.45, 2.40, .35)])
    for s in (1, -1):
        c = np.array(
            [head(s*x, f, u) for x in (-.2, 5.0) for f in (.3, 5.5) for u in (-1.3, 5.0)])
        b = g.box(c.min(0), c.max(0))
        q = tohead(g.pts(b)).astype('f4')
        if q.size == 0:
            continue
        q = q*np.array([s, 1, 1], 'f4')
        d = np.full(q.shape[:3], 9., 'f4')
        for a, e in zip(P, P[1:]):
            v = (e - a).astype('f4')
            r = q - a.astype('f4')
            t = np.clip(r@v/(v@v), 0, 1)
            d = np.minimum(d, np.linalg.norm(r - t[..., None]*v, axis=-1))
        w = 1 - ease((d-.35)/1.05)
        D = g.D[b]
        g.D[b] = D*(1-w) + w*gf(np.clip(D, -2.5, 2.5), sig/g.h, mode='nearest')

def evenout(g, sig=.24):
    """a soft hand over the whole face: grooves round the muzzle and ledges round the lids go; the edges of the lids and the nose stay sharp"""
    from scipy.ndimage import gaussian_filter as gf
    m, r_ = head(0, 4.7, .5), np.array([5.2, 4.9, 5.6])
    b = g.box(m - r_, m + r_)
    P = g.pts(b)
    if not P.size:
        return
    q = tohead(P).astype('f4')
    w = ease((q[..., 1] - 2.4)/1.4)*ease((r_ - np.abs(P - m)).min(-1)/.9)
    for s in (1, -1):
        U, Vv, c, n = onball(q - np.array([s*EX, EF, EU], 'f4'), s)
        d = np.maximum(edge(U, Vv, s), 0) + 4*ease((.25-c)/.5)
        w = w*ease((np.hypot(d, np.maximum(n - bulge(c) - .20, 0)*1.3) - .20)/.50)
    r = (q-NC)/np.array([.74, .60, .52], 'f4')
    w = w*ease((np.sqrt((r*r).sum(-1)) - .90)/.40)
    D = g.D[b]
    g.D[b] = (D*(1-w) + w*gf(np.clip(D, -2.5, 2.5), sig*HS/g.h, mode='nearest')).astype('f4')

def add_head(g, fine=True, hole=True):
    E = lambda x, f, u, r, k, R=None, **q: g.ell(head(x, f, u),
                                                 np.array(r)*HS, k*HS, R=Rh
                                                 if R is None else R@Rh, **q)
    C = lambda P, k, **q: g.chain([(*head(*p[:3]), p[3]*HS) for p in P], k*HS, **q)
    loft(g, SKULL, .9*HS)
    loft(g, MUZZLE, .75*HS)
    for d_ in (0, 1, -1):
        C(
            [(d_*.03, 4.1, 2.56, .80), (d_*.07, 4.9, 2.18, .68), (d_*.12, 5.55, 1.52, .50),
             (d_*.17, 5.95, 1.10, .42), (d_*.23, 6.35, .84, .38), (d_*.31, 6.85, .60, .32),
             (d_*.37, 7.20, .40, .26)], .45 if not d_ else .12
        )  # bridge of the nose: broad and short, a little hollow between the eyes, then almost straight to the tip
    for s in (1, -1):
        C([(s*.7, 4.10, 2.94, .35), (s*1.55, 3.92, 2.82, .37), (s*2.28, 3.52, 2.52, .35),
           (s*2.85, 3.15, 2.13, .31)],
          .8)  # the brow runs up into the forehead without a groove
        C([(s*1.90, 5.10, -.22, .50), (s*2.48, 4.52, -.04, .56), (s*2.98, 3.6, .22, .58),
           (s*3.18, 2.6, .42, .56), (s*3.10, 1.7, .72, .50)], 1.1)  # cheekbone
        C([(s*.80, 5.02, 2.06, .36), (s*1.50, 4.70, 2.16, .36), (s*2.18, 4.06, 1.98, .34)],
          1.0)  # brow
        C([(s*1.45, 4.30, 2.10, .40), (s*2.02, 3.96, 1.88, .44), (s*2.38, 3.80, 1.36, .48),
           (s*2.52, 3.82, .74, .46)],
          .9)  # the bony rim behind the eye: temple and lid meet on it
        E(s*2.42, 2.6, -1.25, (1.05, 1.55, 1.25), 1.3)  # masseter: full cheeks down to the jaw
    base(g)
    earseat(g)
    temple(g)
    for s in (1, -1):
        C([(s*.34, 6.62, -1.52, .37), (s*.68, 6.15, -1.52, .38), (s*.95, 5.55, -1.46, .40)],
          .40)  # lower lip: narrower than the upper one, which hangs over it
        E(s*.56, 6.42, -.74, (.60, .84, .50), .85, R=turn(yaw=-24*s))  # whisker pad
        E(s*.53, 7.32, .02, (.18, .30, .20), .12)  # wing of the nose
    nosebox(g)
    E(0, 6.60, -1.54, (.62, .58, .46), .62)  # nose leather, chin
    b = g.box(head(0, 4.9, 1) - 4.2, head(0, 4.9, 1) + 4.2)
    q = tohead(g.pts(b)).astype('f4')
    for s in (1, -1):
        C([(s*1.08, 5.78, .98, .15), (s*1.16, 6.05, .76, .13), (s*1.24, 6.32, .54, .09),
           (s*1.30, 6.60, .34, .04)], .30,
          cut=True)  # the soft trough beside the nose where the inner corner runs out
        r = q - np.array([s*EX, EF, EU], 'f4')
        U, Vv, c, n = onball(r, s)
        y = n - bulge(c)
        W = c*n
        lid = (y - .115 + 1.1*ease((.05-W)/.60))*HS
        g.add(b, lid.astype('f4'),
              (.62 - .34*ease((-U - .45)/.50)
               ).astype('f4'))  # the lids lie on the ball and fade out behind its rim
        # toward the opening the skin comes down in one soft slope until it hugs the ball as a thin edge
        d = edge(U, Vv, s)
        X = s*q[..., 0]
        e = np.maximum(
            np.maximum(ease(d/.52), .04), 1 - ease((X - .47 + .02*ease(
                (Vv-.15)/.5))/(.22 + .40*ease((Vv-.15)/.5))))
        k = (c > .02) & (e < .999) & (n > .45*ER) & (y < 1.2)
        yk, ek = y[k], e[k]
        lo_, hi_ = yk.copy(), np.full(
            yk.shape, 1.2,
            'f4')  # only skin close to the ball is pulled down; the side of the nose stays
        mul = lambda m: ek + (1-ek)*ease((m-.30)/.90)
        for _ in range(18):
            m = (lo_+hi_)/2
            up_ = LID + (m-LID)*mul(m) < yk
            lo_ = np.where(up_, m, lo_)
            hi_ = np.where(up_, hi_, m)
        y0 = np.where(yk < LID, np.maximum(LID + (yk-LID)/ek, -1.2), lo_)
        sc = np.where(yk < LID, ek, mul(y0))
        p = np.array([s*EX, EF, EU]) + r[k]/n[k][:, None]*(n[k] - yk + y0)[:, None]
        w = (head(*p.T) - g.lo)/g.h
        D = map_coordinates(g.D, w.T, order=1, mode='nearest')*sc
        o = g.D[b]
        o[k] = D
        g.D[b] = o
        if fine:
            if hole:
                g.cut(
                    b,
                    np.where(
                        c > .12,
                        np.maximum(np.maximum(d*.85 - .42*ease(
                            (-.035 - y)/.05), y - .34), .64 - X)*HS, 9.).astype('f4'), .045
                )  # the opening: only through the lid, not on through the nose. Behind the lid it is wider: through the clear dome the iris is seen to go on under the lids
            g.D[b] += (.012*np.exp(-(np.maximum(tear(U, Vv), 0)/.05)**2)*(c > 0)*
                       (y < .35)).astype('f4')
            if hole:
                haw = np.maximum(np.maximum(y - .034, BLUE[2] - np.hypot(U - BLUE[0], Vv - BLUE[1])),
                                 np.maximum(U + .50, d - .30))
                g.D[b] = np.minimum(g.D[b], np.where(
                    (c > .12) & (n > .55*ER), haw*HS, 9.
                )).astype(
                    'f4'
                )  # the edge of the third eyelid fills the inner corner: a small pocket, 1.2 mm wide
    evenout(g)
    if fine:
        x, F, u = np.abs(q[..., 0]), q[..., 1], q[..., 2]
        D = g.D[b]
        sm = lambda t: (lambda t: t*t*(3 - 2*t))(np.clip(t, 0, 1))
        um = Pch(*MOUTH.T)(np.clip(x, 0, 1.9)).astype('f4')
        fr = sm((F-5.35)/.65)*(x < 1.9)
        end = 1 - sm((x-.95)/.50)
        D += (.075*np.exp(-((u-um)/.040)**2)*fr*end + .035*sm((um-u)/.10)*sm(
            (u+1.90)/.45)*fr*end).astype(
                'f4')  # line between the lips; the lower lip lies a little further back
        D += (.085*np.exp(-(x/.038)**2)*sm((u-um)/.06)*sm((.02-u)/.12)*(F > 6.7)).astype(
            'f4')  # line from nose to lip
        D += (.030*np.exp(-(x/.045)**2)*sm((.22-u)/.30)*sm((u+.40)/.12)*(F > 7.1)).astype(
            'f4')  # the shallow groove down the middle of the leather
        D -= (.045*sm((.21-x)/.07)*sm((u+.60)/.14)*sm((-.10 - u)/.10)*(F > 6.85)).astype(
            'f4')  # the leather runs down as a narrow column, half way to the mouth
        P = np.array([(.19, -.125, .048), (.29, -.095, .112), (.40, -.050, .100),
                      (.52, .010, .062), (.63, .085, .024)])
        d2 = np.full(x.shape, 9., 'f4')
        for p0, p1 in zip(P, P[1:]):
            e = p1[:2] - p0[:2]
            t = np.clip(((x - p0[0])*e[0] + (u - p0[1])*e[1])/(e@e), 0, 1)
            d2 = np.minimum(
                d2,
                np.hypot(x - p0[0] - t*e[0], u - p0[1] - t*e[1]) - (p0[2] + t*
                                                                    (p1[2] - p0[2])))
        g.D[b] = D
        g.cut(b, (np.maximum(d2, 7.18 - F)*HS).astype('f4'), .04)  # nostrils

NECK = [(0, -10.2, 21.9, 4.55), (0, -11.7, 23.3, 4.45), (0, -12.7, 25.0, 4.22),
        (0, -13.2, 26.8, 3.92), (0, -13.5, 28.6, 3.35)]
NFLAT = 1.0  # as deep as a third of the shoulder height
NAPE = [
    (0, -12.4, 28.9, 2.30), (0, -10.7, 27.3, 2.30), (0, -8.4, 26.0, 1.95)
]  # the muscles of the nape: the line from the ears to the shoulders falls gently, as on real cats
SIDES = [
    (.95, -12.4, 24.4, 3.15), (1.35, -13.2, 26.2, 2.85), (1.62, -13.8, 27.8, 2.55),
    (1.80, -14.6, 29.2, 2.15)
]  # loose skin and fur; a neck held high is a little slimmer than the head, and behind the skull the line falls at once

def neck(g, soft):
    g.chain(NECK, soft, sub=26, flat=(A(1, 0, 0), NFLAT))
    g.chain(NAPE, 1.7, flat=(A(1, 0, 0), 1.05))
    for s in (1, -1):
        g.chain([(s*x, y, z, r) for x, y, z, r in SIDES], 1.5, sub=14)

TURN = dict(
    L=3., R=-3.
)  # the ears of a calm cat open half to the front, half to the side, never both the same way; from the side one looks into the open ear
EAR_IN, EAR_OUT, EAR_TIP, PIT = np.array([.88, 2.56, 3.96]), np.array([
    3.92, 1.55, .36
]), np.array([4.52, 1.80, 5.85]), np.array(
    [2.41, 1.71, 1.52]
)  # inner foot, outer foot, tip, floor of the hollow. In eight real side views the outer foot lies 9 mm nearer to the eye than ours did

def earframe(t):
    """the ear at the heights t (0 foot .. 1 tip): foot middle, axis, length, axis as a vector, the way across, the way it opens, middle line, width inward and outward, depth"""
    Mb, Lb = EAR_IN, EAR_OUT
    B0 = (Mb+Lb)/2
    ax = EAR_TIP - B0
    AXL = np.linalg.norm(ax)
    w0 = np.linalg.norm(Lb - Mb)/2
    ch = (Lb-Mb)/(2*w0)
    sm = lambda x: (lambda t: t*t*(3 - 2*t))(np.clip(x, 0, 1))
    un = ax/np.linalg.norm(ax)
    pr = np.array([.72, -.69, 0])
    pr -= un*(pr@un)
    pr /= np.linalg.norm(pr)
    k_ = (sm(t/.95)*.55)[:, None]
    cd = ch*(1-k_) + pr*k_
    cd /= np.linalg.norm(cd, axis=1)[:, None]
    W = Pch([0, .2, .4, .6, .8, .9, 1], [1, .835, .675, .525, .365, .280, .21])(t)
    tip_ = (1-t)*AXL
    W = 1/((1/W)**6 + (1/np.maximum(np.sqrt(2*.50*tip_)*(1 + (tip_/1.0)**2)/
                                    (w0*.98), 1e-4))**6)**(1/6)
    wm, wl = w0*.98*W, w0*(1.03*W + .07*np.exp(-((t-.30)/.13)**2) - .06*np.exp(-(
        (t-.15)/.045)**2))
    mid = B0 + np.outer(t, ax) + np.outer(np.sin(np.pi*t)*.10, pr)
    nb = np.cross(cd, un)
    nb /= np.linalg.norm(nb, axis=1)[:, None]
    nb *= np.sign(nb[:, 1:2])
    mid = mid + nb*(.18*np.sin(np.pi*t) - .10*t**3)[:,
                                                    None]  # nb = the way the opening faces
    return B0, un, AXL, ax, cd, nb, mid, wm, wl, np.interp(
        t, [0, .12, .3, .55, .8, .94, 1], [1.44, 1.47, 1.34, .96, .47, .18, .03])

_te = np.linspace(0, 1, 120)
_ef = earframe(_te)

def cup(q, s, wall=.12):
    """how deep a place lies in the hollow of the ear, in head units: below 0 inside. There is no skull in there"""
    B0, un, AXL, ax, cd, nb, mid, wm, wl, dep = _ef
    p = q*np.array([s, 1, 1])
    t = ((p-B0)@un)/AXL
    tc = np.clip(t, 0, 1)
    g = lambda y: np.interp(tc, _te, y)
    g3 = lambda y: np.stack([g(y[:, i]) for i in range(3)], -1)
    r = p - g3(mid) - (t - tc)[..., None]*ax
    side = (r*g3(cd)).sum(-1)
    back = -(r*g3(nb)).sum(-1)
    h = np.where(side < 0, g(wm), g(wl))
    side = side + .28*ease((.30-t)/.30)*ease(
        (np.clip(side/np.maximum(h, 1e-3), -1, 1) - .10)/.80)
    a = np.clip(side/np.maximum(h, 1e-3), -1, 1)
    low = np.clip((back+.05)/.95, 0, 1)
    low = -.01 - .12*low*low*(3 - 2*low)*(1 - a*a)
    return np.maximum.reduce([
        back - (1 - np.abs(a)**2.4)**.70*g(dep)*(1 + .12*a) + wall,
        np.abs(side) - h + .10 + .24*ease(
            (.42-t)/.30) + np.where(side < 0, .60*ease((.36-t)/.26), 0), (low-t)*AXL,
        .20 - back
    ])

SEAT = np.array([.6992, -.0654, .7123])
SEAT = SEAT/np.linalg.norm(
    SEAT
)  # the slope in front of the ear: from the line between the feet of the ear down to the brow
ROOT = [(1.31, 2.30, 3.30, .12), (1.34, 1.92, 3.27, .19), (1.47, 1.60, 3.10, .23),
        (1.61, 1.38, 2.85, .23), (1.95, 1.08, 2.53, .28), (2.34, .82, 2.13, .36),
        (2.75, .64, 1.77, .43), (3.18, .66, 1.35, .47), (3.44, .81, .99, .44),
        (3.58, 1.12, .75, .38), (3.62, 1.40, .65, .30)]

HELIX = [(.50, 2.44, 3.62, .05), (.82, 2.47, 3.66, .10), (1.08, 2.47, 3.73, .13), (1.32, 2.44, 3.80, .08)]  # a low ridge on the crown takes up the inner edge of the ear, so the edge grows out of the head and has no foot of its own

def earseat(g):
    """real cats carry the ear on the front corner of the head: a flat slope runs from the brow up to the foot of the ear, and behind that line one looks into the whole ear. A round skull in front of the ears makes a ball with ears stuck on"""
    from scipy.ndimage import gaussian_filter as gf
    for s in (1, -1):
        c = np.array(
            [head(s*x, f, u) for x in (.05, 5.2) for f in (-1.7, 6.9) for u in (-1.5, 6.4)])
        b = g.box(c.min(0), c.max(0))
        q = tohead(g.pts(b)).astype('f4')
        if q.size == 0:
            continue
        p = q*np.array([s, 1, 1], 'f4')
        d = (p-EAR_IN)@SEAT - 2.6*ease((1.1 - p[..., 1])/3.0) - 2.2*ease(
            (.75 - p[..., 0])/.9) - 2.4*ease((p[..., 1] - 3.65)/2.0)
        g.cut(b, (-(d - .05)*HS).astype('f4'), .85*HS)
        g.chain([(*head(s*x, f, u), r*HS) for x, f, u, r in ROOT], .90*HS)
        g.chain([(*head(s*x, f, u), r*HS) for x, f, u, r in HELIX], .50*HS)
        g.cut(b, (cup(q, s, .055)*HS).astype('f4'), .08*HS)
        w = 1 - ease((np.linalg.norm(p - np.array([1.36, 2.36, 3.66], 'f4'), axis=-1) - .28)/.50)
        D = g.D[b]
        g.D[b] = (D*(1-w) + w*gf(np.clip(D, -2.5, 2.5), .20*HS/g.h, mode='nearest')).astype('f4')  # no thorn where the ridge ends

def ear(s, n=80, m=56, turned=0.):
    """a cup with a wide base, a full outer edge and a round tip: outer shell and hollow inside, with the ridges and the little pocket of a real ear; per vertex: height t, inside 0/1, side a (-1 inner edge .. 1 outer edge)"""
    sm = lambda x: (lambda t: t*t*(3 - 2*t))(np.clip(x, 0, 1))
    t = np.linspace(0, 1, n)
    t = 1 - (1 - t)**1.8
    B0, un, AXL, ax, cd, nb, mid, wm, wl, dep = earframe(t)
    V = []
    Q = []
    I = []
    a = np.linspace(-1, 1, m)
    G = lambda x, c, w: np.exp(-((x-c)/w)**2)
    for inn in (0, 1):
        for i in range(n):
            h = np.where(a < 0, wm[i], wl[i])
            prof = (1 - np.abs(a)**2.4)**.70
            p = mid[i] + np.outer(a*h, cd[i]) - np.outer(prof*dep[i]*(1 + .12*a), nb[i])
            if inn:
                T = t[i]
                rh = np.minimum(np.minimum((1 - np.abs(a))*h, (1-T)*AXL)/.17, 1)
                e = np.maximum(np.sqrt(1 - (1 - rh)**2), .06)
                rid = .20*G(a, -.62 + 2.6*T, .13)*sm((.42-T)/.16)*sm(
                    (T-.02)/.08) + .24*G(a, .60 - .4*T, .13)*sm(
                        (.27-T)/.10) + .13*G(a, -.30 + 1.2*T, .08)*sm(
                            (.34-T)/.14) + .045*np.cos(a*9 + T*4)*np.exp(-(T/.55)**2)*(
                                1 - a*a) - .10*G(a, .80, .07)*G(
                                    T, .20, .06
                                )  # ridges at the foot of the ear, pocket at the outer edge
                p = p + np.outer(.12*e + rid*np.clip((1 - np.abs(a))*5, 0, 1), nb[i])
            g = (sm((.13 - t[i])/.13)*np.ones(m) if inn else .50*sm(
                (.07 - t[i])/.07)*np.where(a < 0, 1, .6))[:, None]
            p = p + (PIT-p)*g + (np.outer((PIT-p)@nb[i], nb[i])*(g - g*g) if inn else 0)
            p = p + np.outer(sm((.30 - t[i])/.30)*sm((-a - .25)/.75), [
                .08, -.03, -.20
            ]) + np.outer(sm((.30 - t[i])/.30)*sm((a-.15)/.85), [
                -.30, .06, -.04
            ]) + np.outer(
                np.exp(-((t[i] - .10)/.055)**2)
                *
                sm((-a - .15)/
                   .70), [-.03, .02, -.11]
            ) + np.outer(np.exp(-((t[i] - .20)/.07)**2)*sm((-a - .15)/.70), [
                .02, .02, -.09
            ])  # the inner edge leaves the crown without a knee. The foot of the ear draws in and grows out of the head; its inner edge runs out onto the crown
            V.append(p)
            I += [(t[i], inn, k) for k in a]
        o = inn*n*m
        for i in range(n - 1):
            for k in range(m - 1):
                q = (o + i*m + k, o + i*m + k + 1, o + (i+1)*m + k + 1, o + (i+1)*m + k)
                Q.append(q if inn else q[::-1])
    N = n*m
    for i in range(n - 1):
        for k in (0, m - 1):
            q = (i*m + k, (i+1)*m + k, N + (i+1)*m + k, N + i*m + k)
            Q.append(q if k else q[::-1])
    for k in range(m - 1):
        i = (n-1)*m + k
        Q.append((i, i + 1, N + i + 1, N + i))
    V = np.vstack(V)
    T_ = np.repeat(np.tile(t, 2), m)[:, None]
    if turned:  # a small turn round the ear's own axis, none at the base
        g = np.radians(turned)*np.clip(T_/.35, 0, 1)
        r = V - B0
        V = B0 + r*np.cos(g) + np.cross(un, r)*np.sin(g) + un*(r@un)[:,
                                                                     None]*(1 - np.cos(g))
    V[:, 0] *= s
    Q = np.array(Q)
    F = np.vstack([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])
    F = F if s < 0 else F[:, ::-1]
    return head(*V.T).astype('f4'), F, np.array(I, 'f4')

EARN, EARM = 80, 56
if __name__ == '__main__':
    import sys, time
    t0 = time.time()
    h = float(sys.argv[1]) if len(sys.argv) > 1 else .08
    g = Clay((-5.4, -27.5, 19.5), (5.4, -9, 36.0), h)
    neck(g, 1.4)
    add_head(g)
    v, f = g.mesh()
    v = taubin(v, f, 3)
    V = [v]
    F = [f]
    n = len(v)
    for s in (1, -1):
        ev, ef, _ = ear(s, turned=TURN['L' if s > 0 else 'R'])
        V.append(ev)
        F.append(ef + n)
        n += len(ev)
    np.savez('out/head.npz', v=np.vstack(V)*.1, f=np.vstack(F), eye=np.array(EYE)*.1,
             er=ER*HS*.1)
    print(n, 'points', round(time.time() - t0, 1), 's')
    from scipy.spatial import cKDTree as KD
    q = tohead(v)
    m = lambda a: np.round(a*HS, 2)
    k = np.abs(q[:, 1] - 3.5) < .1
    print('cheek width cm', m(2*np.abs(q[k & (q[:, 2] > -2.3), 0]).max()), 'eye opening cm',
          m(HALF + IN), 'x', m(.457 + .502), 'muzzle',
          m(2*np.abs(q[(np.abs(q[:, 1] - 8.2) < .1), 0]).max()))
    import skull as SK
    vn = normals(v, f)
    T = KD(v)
    for nm, (p, _) in SK.build().items():
        d, i = T.query(p[::3])
        o = ((p[::3] - v[i])*vn[i]).sum(1)* -1
        sg = o if (np.median(o) > 0) else -o
        bad = sg < .05
        pb = tohead(p[::3][bad])
        print(nm, 'outside or closer than 0.5 mm: %.1f %%' % (100*bad.mean()),
              'deepest out %.2f cm' % (-sg.min()),
              ('around x,f,u', np.round(np.median(np.abs(pb), 0), 1)) if bad.any() else '')
