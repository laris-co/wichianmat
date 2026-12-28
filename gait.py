"""gait.py: a slow four-beat walk for the grown cat (numpy only, also runs inside Blender).
Order after ยายสาย's kitten, speed after measured cats (PMC3701551). Landing left hind, left fore, right hind, right fore."""
import numpy as np
from layout import J, TAIL, SPINE, HEAD

PERIOD, STANCE, STRIDE = 26, 15, 40.  # 40 cm and 0.87 s at 30 frames a second = 0.46 m/s; walkway cats: 45-49 cm, 0.76-0.84 s, hind paw down 54-55 %
LAND = {'hL': 0, 'fL': 6.5, 'hR': 13, 'fR': 19.5}
SEG = ['body', 'head'] + [
    p + s for s in 'LR'
    for p in ('scap', 'hum', 'rad', 'hand', 'toesf', 'fem', 'tib', 'foot', 'toesh')
]
IX = {n: i for i, n in enumerate(SEG)}
yz = lambda p: np.array(p[1:], float)
R = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
ang = lambda v: np.arctan2(v[1], v[0])
sm = lambda x: (lambda t: t*t*(3 - 2*t))(np.clip(x, 0, 1))

def sway(y, u, f):
    """the trunk: sideways and up-down shift at length y; u = 0..1 along the tail"""
    t = 2*np.pi*f/PERIOD
    k = np.clip((y+20)/36, 0, 1)
    dx = .45*np.sin(t + .8 - 1.6*(1-k))
    dz = -.45 + .22*np.cos(2*t + .5 + 2.2*(1-k))
    return dx*(1 - .2*u) + 2.6*u**1.6*np.sin(t - .65 - 2.4*u), dz*(1 - 0*u)

def ik2(a, c, l1, l2, sg):
    d = c - a
    D = np.linalg.norm(d)
    over = max(0, D - (l1+l2)*.995)
    D = min(D, (l1+l2)*.995)
    u = d/np.linalg.norm(d)
    h = (l1*l1 - l2*l2 + D*D)/(2*D)
    r = np.sqrt(max(0, l1*l1 - h*h))
    n = np.array([-u[1], u[0]])
    if n[0]*sg < 0:
        n = -n
    return a + u*h + n*r, a + u*D, over

def pose(f):
    """-> T (segments x 5: cos, sin, ty, tz, tx) mapping rest to frame f; joints; how far any leg fell short"""
    T = np.zeros((len(SEG), 5))
    T[:, 0] = 1
    jo = {}
    short = 0.

    def put(n, h0, h1, a, tx=0.):
        r = R(a)
        t = h1 - r@h0
        T[IX[n]] = (r[0, 0], r[1, 0], t[0], t[1], tx)

    t = 2*np.pi*f/PERIOD
    h = yz(HEAD)
    dx, dz = sway(h[0], 0., f)
    put('head', h, h + [0, -.3 + .65*np.cos(2*t + .6)],
        np.radians(1.5)*np.cos(2*t + .2), dx)
    for s in 'LR':
        for q in 'fh':
            hind = q == 'h'
            ph = (f - LAND[q + s]) % PERIOD
            g = (ph-STANCE)/(PERIOD-STANCE)
            j = J[s]
            a0, b0 = map(yz, j['fem' if hind else 'hum'])
            c0 = yz(j['tib' if hind else 'rad'][1])
            m0, e0 = map(yz, j['toesh' if hind else 'toesf'])
            home = (13.1 + 2.0 if hind else -12.0)
            dy = STRIDE*(ph - STANCE/2)/PERIOD
            up = 0.
            if ph <= STANCE:
                roll = np.radians(-6 if hind else -10)*(
                    1 - sm(ph/STANCE/.4)) + np.radians(34 if hind else 42)*sm(
                        (ph/STANCE - .45)/.55)
                toe = 0.
            else:
                dy -= STRIDE*sm(g) if 0 else STRIDE*g*g*(3 - 2*g)
                up = (2.6 if hind else 3.0)*np.sin(np.pi*g)**2*(1.25 - .5*g)
                if hind:
                    roll = np.radians(34)*(1 - sm(
                        g/.95)) + np.radians(-6)*sm(g) + np.radians(16)*np.sin(np.pi*g)**2
                else:
                    roll = np.radians(42)*(1 - sm(
                        (g-.1)/.85)) + np.radians(-10)*sm(g) + np.radians(48)*np.sin(
                            np.pi*min(1, g*1.12))**2
                toe = np.radians(38)*np.sin(np.pi*g)**2*(1 - .45*g)
            zrest = min(m0[1], 1.25 if hind else 1.3)
            m1 = np.array([home + dy, m0[1] + up])
            c1 = m1 + R(roll)@(c0-m0)
            put(('toesh' if hind else 'toesf') + s, m0, m1, toe)
            dxb, dzb = sway(a0[0], 0., f)
            if hind:
                a1 = a0 + [0, dzb]
            else:
                top, sh = map(yz, j['scap'])
                piv = top + .3*(sh-top)
                lift = .45*(sm(ph/STANCE*4) - sm((ph/STANCE - .75)/.4))
                w = np.clip(dy/11.6, -1, 1)
                r = np.radians(-9 if 0 else 11)*w
                piv1 = piv + [.10*dy, dzb + lift]
                a1 = piv1 + R(r)@(sh-piv)
                put('scap' + s, piv, piv1, r, dxb*.8)
            l1, l2 = np.linalg.norm(b0 - a0), np.linalg.norm(c0 - b0)
            b1, c2, ov = ik2(a1, c1, l1, l2, -1 if hind else 1)
            short = max(short, ov)
            if ov > 0:
                b1, c2, _ = ik2(a1, c1, l1, l2, -1 if hind else 1)
            n1, n2, n3 = ('fem', 'tib', 'foot') if hind else ('hum', 'rad', 'hand')
            put(n1 + s, a0, a1, ang(b1 - a1) - ang(b0 - a0), dxb*.8)
            put(n2 + s, b0, b1, ang(c1 - b1) - ang(c0 - b0), dxb*.35)
            put(n3 + s, c0, c1, roll)
            jo[q + s] = (a1, b1, c1, m1, m1 + R(toe)@(e0-m0), ph <= STANCE)
    return T, jo, short

def move(P, root, ids, w, u, f, per=1):
    """P points (per per root); ids,w (roots x 4)"""
    T, _, _ = pose(f)
    M = np.zeros((len(root), 5), 'f4')
    for k in range(ids.shape[1]):
        M += T[ids[:, k]].astype('f4')*w[:, k:k + 1]
    wb = (w*(ids == 0)).sum(1)
    dx, dz = sway(root[:, 1], u, f)
    M[:, 4] += wb*dx
    M[:, 3] += wb*dz
    # blended rotations are brought back to length one, so joints do not thin out
    n = np.hypot(M[:, 0], M[:, 1])
    c, s = M[:, 0]/n, M[:, 1]/n
    y0 = root[:, 1]
    z0 = root[:, 2]
    ny = M[:, 0]*y0 - M[:, 1]*z0 + M[:, 2]
    nz = M[:, 1]*y0 + M[:, 0]*z0 + M[:, 3]
    Q = P.reshape(len(root), per, 3)
    y = Q[:, :, 1] - y0[:, None]
    z = Q[:, :, 2] - z0[:, None]
    o = np.empty_like(Q)
    o[:, :, 0] = Q[:, :, 0] + M[:, 4:5]
    o[:, :, 1] = ny[:, None] + c[:, None]*y - s[:, None]*z
    o[:, :, 2] = nz[:, None] + s[:, None]*y + c[:, None]*z
    return o.reshape(-1, 3)
