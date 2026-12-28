"""run.py: an easy gallop for the grown cat, same interface as gait.py (numpy only, also runs inside Blender).
Two flights in every stride, stretched (frame 10) and gathered (frame 23), as in Muybridge's plate 720; the paws of a pair land a moment apart;
the back bends and straightens, the tail swings against it. 26 frames a stride: true speed at 60 a second, half speed at 30."""
import numpy as np
from layout import J, TAIL, HEAD, spline
import gait as W
from gait import SEG, IX, yz, R, ang, sm, ik2

PERIOD, STANCE, STRIDE = 26, 6, 100.  # 1 m in 0.43 s = 2.3 m/s
LAND = {'hL': 0, 'hR': 2.5, 'fL': 11.5, 'fR': 14.5}
AX = 24.
_y = np.linspace(-34, 46, 801)
TL, _ = spline(TAIL)
TS = np.r_[0, np.cumsum(np.linalg.norm(np.diff(TL, axis=0), axis=1))]
TU = np.linspace(0, 1, len(TL))

def e_(f):
    return np.cos(2*np.pi*(f-10)/PERIOD)

def trunk(f):
    e = e_(f)
    pel, ch = np.radians(-8 + 15*e), np.radians(5 - 9*e)
    th = ch + (pel-ch)*sm((_y+9)/19)
    dy = _y[1] - _y[0]
    Y = np.r_[0, np.cumsum((np.cos(th[1:]) + np.cos(th[:-1]))/2*dy)]
    Zz = np.r_[0, np.cumsum((np.sin(th[1:]) + np.sin(th[:-1]))/2*dy)]
    k = np.argmin(abs(_y))
    return th, Y - Y[k], Zz - Zz[k] + AX - .6 + 1.5*np.cos(4*np.pi*(f-10)/PERIOD), pel

def affine(y, z, u, f):
    """-> cos, sin, ty, tz of the bent trunk and tail at rest points y,z (u = place along the tail, 0 = trunk)"""
    th, Y, Zz, pel = trunk(f)
    a = np.interp(y, _y, th)
    c, s = np.cos(a), np.sin(a)
    py = np.interp(y, _y, Y)
    pz = np.interp(y, _y, Zz)
    ty = py - s*(z-AX) - (c*y - s*z)
    tz = pz + c*(z-AX) - (s*y + c*z)
    u = np.broadcast_to(u, np.shape(y))
    m = np.asarray(u) > 0
    if np.any(m):
        # the tail streams back: it bends down from its lifted rest curve and lags behind the back
        ph = 2*np.pi*(f-10)/PERIOD
        q = pel*(1 - sm(TU/.5)) + np.radians(-34)*sm(TU/.45) + np.radians(13)*np.sin(
            np.pi*TU*.9)*np.cos(ph - .9 - 2.2*TU)
        d = np.gradient(TL, axis=0)
        nd = np.c_[np.cos(q)*d[:, 0] - np.sin(q)*d[:, 1],
                   np.sin(q)*d[:, 0] + np.cos(q)*d[:, 1]]
        b = TL[0]
        a0 = np.interp(b[0], _y, th)
        B = np.array([
            np.interp(b[0], _y, Y) - np.sin(a0)*(b[1] - AX),
            np.interp(b[0], _y, Zz) + np.cos(a0)*(b[1] - AX)
        ])
        C = B + np.r_[[[0, 0]], np.cumsum((nd[1:] + nd[:-1])/2, axis=0)]
        um = u[m]
        a = np.interp(um, TU, q)
        cc, ss = np.cos(a), np.sin(a)
        r0, r1 = np.interp(um, TU, TL[:, 0]), np.interp(um, TU, TL[:, 1])
        c = np.array(c)
        s = np.array(s)
        ty = np.array(ty)
        tz = np.array(tz)
        c[m] = cc
        s[m] = ss
        ty[m] = np.interp(um, TU, C[:, 0]) - (cc*r0 - ss*r1)
        tz[m] = np.interp(um, TU, C[:, 1]) - (ss*r0 + cc*r1)
    return c, s, ty, tz

def at(p, f):
    c, s, ty, tz = [float(x) for x in affine(np.array(p[0]), np.array(p[1]), 0., f)]
    return np.array([c*p[0] - s*p[1] + ty, s*p[0] + c*p[1] + tz]), np.arctan2(s, c)

def pose(f):
    T = np.zeros((len(SEG), 5))
    T[:, 0] = 1
    jo = {}
    short = 0.

    def put(n, h0, h1, a):
        r = R(a)
        t = h1 - r@h0
        T[IX[n]] = (r[0, 0], r[1, 0], t[0], t[1], 0)

    h = yz(HEAD)
    h1, a = at(h, f)
    put('head', h, h1 + [-.25, -.45 + .25*e_(f)],
        .25*a + np.radians(3))  # the head stays level
    for s in 'LR':
        for q in 'fh':
            hind = q == 'h'
            ph = (f - LAND[q + s]) % PERIOD
            g = (ph-STANCE)/(PERIOD-STANCE)
            j = J[s]
            v = STRIDE/PERIOD
            ex = v*STANCE/2
            a0, b0 = map(yz, j['fem' if hind else 'hum'])
            c0 = yz(j['tib' if hind else 'rad'][1])
            m0, e0 = map(yz, j['toesh' if hind else 'toesf'])
            home = 11.5 if hind else -10.5
            toe = 0.
            if ph <= STANCE:
                dy = v*(ph - STANCE/2)
                up = 0.
                roll = np.radians(-4 if hind else -8)*(
                    1 - sm(ph/STANCE/.4)) + np.radians(42 if hind else 38)*sm(
                        (ph/STANCE - .35)/.65)
            else:
                k = 34. if hind else 14.  # a longer front reach pushes the upper arm out through the chest
                dy = (2*g**3 - 3*g*g +
                      1)*ex + (g**3 - 2*g*g + g)*k + (-2*g**3 + 3*g*g)* -ex + (g**3 - g*g)*k
                b = np.sin(np.pi*g)**2
                up = (6.5 if hind else 7.0)*np.sin(np.pi*g)**1.15
                roll = np.radians(42 if hind else 38)*(1 - sm(g/.9)) + np.radians(
                    -4 if hind else -8)*sm(g) + np.radians(38 if hind else 78)*b
                toe = np.radians(32)*b
            m1 = np.array([home + dy, m0[1] + up])
            c1 = m1 + R(roll)@(c0-m0)
            if hind:
                a1, _ = at(a0, f)
            else:
                top, sh = map(yz, j['scap'])
                piv = top + .3*(sh-top)
                p1, pa = at(piv, f)
                r = pa + np.radians(10)*np.clip(dy/12, -1, 1)
                p1 = p1 + [.05*dy, 0]
                a1 = p1 + R(r)@(sh-piv)
                put('scap' + s, piv, p1, r)
            l1, l2 = np.linalg.norm(b0 - a0), np.linalg.norm(c0 - b0)
            b1, c2, ov = ik2(a1, c1, l1, l2, -1 if hind else 1)
            if ph <= STANCE:
                short = max(short, ov)
            m1 = m1 + c2 - c1
            c1 = c2  # in the air a leg may be shorter than its path: the paw follows the leg
            n1, n2, n3 = ('fem', 'tib', 'foot') if hind else ('hum', 'rad', 'hand')
            put(n1 + s, a0, a1, ang(b1 - a1) - ang(b0 - a0))
            put(n2 + s, b0, b1, ang(c1 - b1) - ang(c0 - b0))
            put(n3 + s, c0, c1, roll)
            put(('toesh' if hind else 'toesf') + s, m0, m1, toe)
            jo[q + s] = (a1, b1, c1, m1, m1 + R(toe)@(e0-m0), ph <= STANCE)
    return T, jo, short

def move(P, root, ids, w, u, f, per=1):
    T, _, _ = pose(f)
    M = np.zeros((len(root), 5), 'f4')
    for k in range(ids.shape[1]):
        M += (T[ids[:, k]]*(ids[:, k] != 0)[:, None]).astype('f4')*w[:, k:k + 1]
    wb = (w*(ids == 0)).sum(1)
    c, s, ty, tz = affine(root[:, 1].astype(float), root[:, 2].astype(float), u, f)
    for i, x in enumerate((c, s, ty, tz)):
        M[:, i] += wb*x
    n = np.hypot(M[:, 0], M[:, 1])
    y0, z0 = root[:, 1], root[:, 2]
    ny = M[:, 0]*y0 - M[:, 1]*z0 + M[:, 2]
    nz = M[:, 1]*y0 + M[:, 0]*z0 + M[:, 3]
    c, s = M[:, 0]/n, M[:, 1]/n
    Q = P.reshape(len(root), per, 3)
    y = Q[:, :, 1] - y0[:, None]
    z = Q[:, :, 2] - z0[:, None]
    o = np.empty_like(Q)
    o[:, :, 0] = Q[:, :, 0] + M[:, 4:5]
    o[:, :, 1] = ny[:, None] + c[:, None]*y - s[:, None]*z
    o[:, :, 2] = nz[:, None] + s[:, None]*y + c[:, None]*z
    return o.reshape(-1, 3)
