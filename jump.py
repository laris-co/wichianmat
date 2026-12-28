"""jump.py: a jump on the spot for the grown cat, same interface as run.py (numpy only). 52 frames at 30 a second.
Crouch, push with the hind legs, 12 frames of free flight under real gravity (981 cm/s2 = 1.09 cm a frame a frame), front paws land first, legs give, back to standing.
Rules from ยายสาย's kitten: paws stay visible, no crease at the hip on landing, first and last frame are exactly the standing cat."""
import importlib.util, os
import numpy as np
from layout import J, HEAD
from gait import SEG, IX, yz, R, ang, sm, ik2

_s = importlib.util.spec_from_file_location(
    'run_for_jump', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'run.py'))
K = importlib.util.module_from_spec(_s)
_s.loader.exec_module(K)
PERIOD = 52
G = 981/900.
OFF, ON = 19., 31.
V = G*(ON-OFF)/2
UP, LOW, GIVE = 2.5, -6.5, -5.5
T1 = OFF - 2*(UP-LOW)/V
T2 = ON + 2*(UP-GIVE)/V  # start of the push, end of the landing
AIR = {
    'fL': (T1 + .6, ON),
    'fR': (T1 + .9, ON + .6),
    'hL': (OFF, ON + 2.2),
    'hR': (OFF + .3, ON + 2.7)
}

def height(f):
    if f < T1:
        return LOW*sm((f-3)/(T1-4.5))
    if f < OFF:
        return LOW + (f - T1)**2*V/(2*(OFF-T1))
    if f < ON:
        t = f - OFF
        return UP + V*t - G*t*t/2
    if f < T2:
        t = T2 - f
        return GIVE + t*t*V/(2*(T2-ON))
    return GIVE*(1 - sm((f-T2)/(48-T2)))

def key(f, ks):
    x, y = zip(*ks)
    i = int(np.clip(np.searchsorted(x, f) - 1, 0, len(x) - 2))
    return y[i] + (y[i + 1] - y[i])*sm((f - x[i])/(x[i + 1] - x[i]))

PITCH = [(0, 0), (3, 0), (14, 5), (19, -24), (25, -4), (31, 13), (35, 7), (47, 0),
         (52, 0)]  # degrees, minus = nose up
BEND = [(0, 0), (3, 0), (14, -7), (19, 8), (24, -6), (31, 5), (35, -6), (47, 0),
        (52, 0)]  # pelvis against chest
TAILK = [(0, 0), (3, 0), (15, .5), (21, 1), (31, .8), (47, 0), (52, 0)]

def trunk(f):
    p, b = np.radians(key(f, PITCH)), np.radians(key(f, BEND))
    pel, ch = p + b, p - .6*b
    y = K._y
    th = ch + (pel-ch)*sm((y+9)/19)
    dy = y[1] - y[0]
    Y = np.r_[0, np.cumsum((np.cos(th[1:]) + np.cos(th[:-1]))/2*dy)]
    Z = np.r_[0, np.cumsum((np.sin(th[1:]) + np.sin(th[:-1]))/2*dy)]
    k = np.argmin(abs(y))
    return th, Y - Y[k], Z - Z[k] + K.AX + height(f), pel

K.trunk = trunk
_aff = K.affine

def affine(y, z, u, f):
    f = f % PERIOD
    u = np.broadcast_to(u, np.shape(y))
    a = _aff(y, z, np.zeros_like(u, dtype=float), f)
    m = np.asarray(u) > 0
    if not np.any(m):
        return a
    # the tail starts from its standing curve and bends down and back only while the cat is in the air
    th, _, _, pel = trunk(f)
    TU, TL = K.TU, K.TL
    w = key(f, TAILK)
    q = pel*(1 - sm(TU/.5)) + w*(np.radians(-30)*sm(TU/.45) +
                                 np.radians(12)*np.sin(np.pi*TU*.9)*np.sin((f-15)/5 - 2*TU))
    d = np.gradient(TL, axis=0)
    nd = np.c_[np.cos(q)*d[:, 0] - np.sin(q)*d[:, 1], np.sin(q)*d[:, 0] + np.cos(q)*d[:, 1]]
    B, _ = K.at(TL[0], f)
    C = B + np.r_[[[0, 0]], np.cumsum((nd[1:] + nd[:-1])/2, axis=0)]
    c, s, ty, tz = [np.array(x) for x in a]
    um = u[m]
    g = np.interp(um, TU, q)
    cc, ss = np.cos(g), np.sin(g)
    r0, r1 = np.interp(um, TU, TL[:, 0]), np.interp(um, TU, TL[:, 1])
    c[m] = cc
    s[m] = ss
    ty[m] = np.interp(um, TU, C[:, 0]) - (cc*r0 - ss*r1)
    tz[m] = np.interp(um, TU, C[:, 1]) - (ss*r0 + cc*r1)
    return c, s, ty, tz

def pose(f):
    f = f % PERIOD
    T = np.zeros((len(SEG), 5))
    T[:, 0] = 1
    jo = {}
    short = 0.

    def put(n, h0, h1, a):
        r = R(a)
        t = h1 - r@h0
        T[IX[n]] = (r[0, 0], r[1, 0], t[0], t[1], 0)

    h = yz(HEAD)
    h1, a = K.at(h, f)
    put('head', h, h1, .35*a)
    for s in 'LR':
        for q in 'fh':
            hind = q == 'h'
            t0, t1 = AIR[q + s]
            j = J[s]
            a0, b0 = map(yz, j['fem' if hind else 'hum'])
            c0 = yz(j['tib' if hind else 'rad'][1])
            m0, e0 = map(yz, j['toesh' if hind else 'toesf'])
            air = t0 < f < t1
            toe = 0.
            m1 = m0.copy()
            if hind:
                a1, _ = K.at(a0, f)
            else:
                top, sh = map(yz, j['scap'])
                piv = top + .3*(sh-top)
                p1, pa = K.at(piv, f)
                a1 = p1 + R(pa)@(sh-piv)
                put('scap' + s, piv, p1, pa)
            peak = 62 if hind else 30
            if f <= t0:
                roll = np.radians(peak)*sm((f - (t0-3.4))/3.4)
            elif f >= t1:
                roll = 0.
            else:
                # in the air the paw hangs from hip or shoulder, folded in the middle of the flight, reaching for the floor at its end
                g = (f-t0)/(t1-t0)
                b = np.sin(np.pi*g)**.8
                rest = m0 - a0
                hang = a1 + rest*(1 - (.30 if hind else .34)*b) + np.array(
                    [(-5. if hind else -1.5)*b, 0])
                w = sm(g/.35)*sm((1-g)/.25)
                m1 = m0*(1-w) + hang*w
                m1[1] = max(m1[1], m0[1])
                roll = np.radians(peak)*(
                    1 - sm(g/.8)) + np.radians(20 if hind else 55)*np.sin(np.pi*g)**2
                toe = np.radians(26)*np.sin(np.pi*g)**2
            c1 = m1 + R(roll)@(c0-m0)
            l1, l2 = np.linalg.norm(b0 - a0), np.linalg.norm(c0 - b0)
            b1, c2, ov = ik2(a1, c1, l1, l2, -1 if hind else 1)
            if not air:
                short = max(short, ov)
            m1 = m1 + c2 - c1
            c1 = c2
            n1, n2, n3 = ('fem', 'tib', 'foot') if hind else ('hum', 'rad', 'hand')
            put(n1 + s, a0, a1, ang(b1 - a1) - ang(b0 - a0))
            put(n2 + s, b0, b1, ang(c1 - b1) - ang(c0 - b0))
            put(n3 + s, c0, c1, roll)
            put(('toesh' if hind else 'toesf') + s, m0, m1, toe)
            jo[q + s] = (a1, b1, c1, m1, m1 + R(toe)@(e0-m0), not air)
    return T, jo, short

def move(P, root, ids, w, u, f, per=1):
    return K.move(P, root, ids, w, u, f, per)

K.pose, K.affine = pose, affine
if __name__ == '__main__':
    T0 = np.zeros((len(SEG), 5))
    T0[:, 0] = 1
    print('push', round(T1, 1), '-', OFF, 'flight to', ON, 'give until', round(T2, 1),
          '| rise in flight, cm', round(V*V/2/G, 1))
    print('first frame against standing',
          np.abs(pose(0)[0] - T0).max().round(4), 'last',
          np.abs(pose(51.99)[0] - T0).max().round(4))
    r = [(f, round(pose(f)[2], 2)) for f in range(52)]
    print('planted legs too short, cm', [x for x in r if x[1] > .05])
    Z = np.load('skin.npz')
    W = np.load('weights.npz')
    v = Z['v'][::5]
    print('lowest skin, cm', [(f,
                               round(
                                   float(
                                       move(v, v, W['body|i'][::5], W['body|w'][::5],
                                            W['body|u'][::5], f)[:, 2].min()), 1))
                              for f in range(0, 52, 4)])
