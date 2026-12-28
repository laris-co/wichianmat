"""muscles.py: names every spot of the flesh by the nearest muscle, each laid from its origin to its insertion after Reighard & Jennings 1901, fig. 68 and 90"""
import numpy as np
from layout import *

def table(s):
    j = J['L' if s > 0 else 'R']
    a, sh = j['scap']
    el = j['hum'][1]
    wr = j['rad'][1]
    mc = j['hand'][1]
    hp, kn = j['fem']
    hk = j['tib'][1]
    mt = j['foot'][1]
    X = lambda x, y, z: A(s*x, y, z + (rise(y) if z > 10 else 0))
    H = lambda x, f, u: head(s*x, f, u)
    m = lambda p, q, t: p*(1-t) + q*t
    return [
        ('Temporalis', 1.25, [[H(1.3, 2.2, 3.2),
                               H(2.2, 3.9, 1.7),
                               H(2.3, 4.4, .8)]]),
        ('Masseter', 1.1, [[H(2.8, 4.9, .1), H(2.2, 3.6, -1.1)]]),
        ('Levator labii', .8, [[H(.7, 6.9, 1.0), H(1.1, 7.9, -.1)]]),
        ('Orbicularis oculi', .75, [[H(1.6, 6.1, 2.0),
                                     H(2.4, 5.2, 1.3),
                                     H(1.9, 6.2, .3)]]),
        ('Digastric', .8, [[H(1.7, 2.4, -.9), H(1.0, 6.6, -1.6)]]),
        ('Sternomastoid', .9, [[
            H(2.3, 1.5, .6),
            X(2.9, -15.4, 25.2),
            X(1.6, -16.4, 22.6),
            X(.8, -16.2, 19.8)
        ]]),
        ('Clavotrapezius', 1.25,
         [[H(.8, .4, 3.0), X(3.2, -14.6, 25.2),
           X(3.0, -15.6, 22.6)],
          [X(.6, -11.2, 29.2), X(3.4, -13.4, 25.0),
           X(3.2, -14.8, 22.6)]]),
        ('Clavobrachialis', 1.0, [[
            X(3.1, -15.6, 22.2), sh + X(.5, -1.6, -2.6), el + X(0, -1.0, 1.6)
        ]]),
        ('Acromiotrapezius', 1.2, [[X(.4, -10.6, 28.6),
                                    X(3.1, -12.6, 24)],
                                   [X(.4, -9.2, 28.1), X(3.1, -11.8, 24)]]),
        ('Levator scapulae ventralis', .7, [[X(2.8, -14.2, 27.0), sh + X(.9, 0, 2.3)]]),
        ('Spinotrapezius', 1.1, [[X(.4, -7.6, 28), X(2.9, -10.4, 25.8)],
                                 [X(.4, -3.6, 28), X(3.0, -9.6, 25.2)]]),
        ('Spinodeltoid', .8, [[X(3.2, -11, 24.8), sh + X(1.3, 1.6, -1.9)]]),
        ('Acromiodeltoid', .7, [[sh + X(1.3, .2, 1.5), sh + X(1.2, .9, -2.2)]]),
        ('Triceps, long head', 1.15, [[
            X(3.2, -9.4, 23.6), el + X(.5, 1.5, 2.6), el + X(0, 1.0, .5)
        ]]),
        ('Triceps, lateral head', 1.0, [[
            sh + X(1.3, 1.9, -2.2), el + X(1.1, .5, 1.8), el + X(.6, .7, .6)
        ]]),
        ('Latissimus dorsi', 1.4,
         [[X(.6, 2.2, 28), X(4, -4.2, 23), sh + X(1.1, 4.2, -2.6)],
          [X(1.2, 6, 27.6), X(4.2, -1.5, 22.6), sh + X(1.1, 4.6, -3.4)],
          [X(1.2, -3, 27.6), sh + X(1.2, 4.6, -1.4)]]),
        ('Pectoralis', 1.3, [[X(.4, -16.8, 21), sh + X(-.4, -1.2, -4)],
                             [X(.5, -14.2, 16.8), el + X(-1, -.6, 2.6)],
                             [X(.5, -9.6, 14.4), el + X(-1, .4, 2.2)]]),
        ('Xiphihumeralis', 1.0, [[X(1.4, -2.5, 14.0),
                                  X(3.4, -7.6, 16.4)]]),
        ('External oblique', 1.6, [[X(4.4, -5.2, 20), X(2.2, .4, 14.9)],
                                   [X(4.5, -1.4, 22), X(2.2, 5.4, 16.4)],
                                   [X(4.3, 2.6, 23.6), X(2.4, 9.4, 17.9)],
                                   [X(4, 6.2, 25), X(3, 10.6, 20)]]),
        ('Rectus abdominis', .9, [[X(.6, -5, 13.5),
                                   X(.8, 3, 15.2),
                                   X(.8, 11.5, 17.8)]]),
        ('Lumbodorsal fascia', 1.3, [[X(.6, 1, 28),
                                      X(1.0, 7, 28.2),
                                      X(1.0, 12.8, 28)]]),
        ('Gluteus medius', 1.2, [[X(1.8, 9.6, 28), hp + X(1.6, -.8, 2)]]),
        ('Gluteus maximus', .9, [[X(1.2, 14.4, 27.4), hp + X(1.9, 1.2, .8)]]),
        ('Caudofemoralis', .8, [[X(1.2, 16.6, 26.2), hp + X(2.0, 2.2, -1.6)]]),
        ('Tensor fasciae latae', 1.0, [[X(3, 10, 25.4),
                                        m(hp, kn, .3) + X(1.7, -1.8, 0)]]),
        ('Sartorius', .8,
         [[X(2.6, 9.0, 24.8),
           m(hp, kn, .5) + X(.7, -2.4, 0), kn + X(.2, -1.2, 1.4)]]),
        ('Vastus lateralis', 1.1, [[m(hp, kn, .3) + X(2, -.8, 0), kn + X(.9, -.6, 1)]]),
        ('Biceps femoris', 1.35, [[
            X(2, 17.2, 23.4),
            m(hp, kn, .6) + X(1.8, 1.6, 0), kn + X(1.1, .5, -.2)
        ], [
            X(1.9, 17.4, 22.8),
            m(hp, kn, .8) + X(1.5, 3.0, 0),
            m(kn, hk, .3) + X(1, .2, .4)
        ]]),
        ('Semitendinosus', .85, [[
            X(1.4, 18, 22.8),
            m(hp, kn, .6) + X(.8, 4.4, 0),
            m(kn, hk, .3) + X(.2, 1.3, .6)
        ]]),
        ('Gracilis', 1.4, [[
            X(.4, 15, 20.6),
            m(hp, kn, .6) + X(-1.2, 1.4, 0), kn + X(-1, .9, -1)
        ]]), ('Gastrocnemius', .85, [[kn + X(.5, 1.5, -.2),
                                      m(kn, hk, .5) + X(.3, 1.1, .8)]]),
        ('Achilles tendon', .5, [[m(kn, hk, .68) + X(0, .7, .9), hk + X(0, .8, .8)]]),
        ('Tibialis anterior', .7, [[
            kn + X(.4, -.9, -1.2),
            m(kn, hk, .55) + X(.3, -.8, -.7), hk + X(0, -.5, -.5)
        ]]), ('Peroneus', .5, [[kn + X(1.1, .2, -1), hk + X(.7, 0, .1)]]),
        ('Flexors of the toes', .7, [[kn + X(-1, .6, -1), hk + X(-.6, .2, .2)]]),
        ('Brachioradialis', .5, [[el + X(.4, -1.1, 1.6), wr + X(-.1, -.7, .6)]]),
        ('Extensor carpi radialis', .6, [[el + X(1, -.8, .6), wr + X(.4, -.6, .2)]]),
        ('Extensor digitorum', .55, [[el + X(1.2, 0, .3), wr + X(.7, -.1, 0)]]),
        ('Extensor carpi ulnaris', .55, [[el + X(.9, .8, 0), wr + X(.6, .5, 0)]]),
        ('Flexor carpi ulnaris', .6, [[el + X(0, 1.2, -.2), wr + X(0, .8, .3)]]),
        ('Pronators and flexors', .7, [[el + X(-1, .1, -.2), wr + X(-.7, 0, .2)]]),
        ('Tendons of the forefoot', .8, [[wr + X(.2, -.5, -.3), mc + X(0, -1, .2)],
                                         [wr + X(-.3, .5, -.3), mc + X(0, .4, -.2)]]),
        ('Tendons of the hind foot', .8, [[hk + X(.1, -.5, -.8), mt + X(0, -1, .2)],
                                          [hk + X(0, .6, -.8), mt + X(0, .4, -.2)]]),
        ('Muscles of the tail', .9, [[A(s*.7, y, z) for y, z in TAIL]])
    ]

PALE = {
    'Lumbodorsal fascia', 'Achilles tendon', 'Tendons of the forefoot',
    'Tendons of the hind foot'
}
_table = table

def dense(L, n=5):
    if len(L) < 2:
        return L

    def rs(P, k=5):
        P = np.array(P, float)
        a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        u = np.linspace(0, a[-1], k)
        return np.stack([np.interp(u, a, P[:, i]) for i in range(3)], 1)

    Q = [rs(P) for P in L]
    return [a*(1-t) + b*t for a, b in zip(Q, Q[1:]) for t in np.linspace(0, 1, n)]

def table(s):
    return [(n, w*(.82 if len(L) > 1 else 1), dense(L)) for n, w, L in _table(s)]

NAMES = [t[0] for t in table(1)]

def assign(v, chunk=40000):
    """per point: muscle number, share between best and next (0 = border), fibre direction, place along the muscle 0..1"""
    n = len(v)
    W = np.zeros(n, int)
    G = np.zeros(n, 'f4')
    D = np.zeros((n, 3), 'f4')
    S = np.zeros(n, 'f4')
    for s in (1, -1):
        tb = table(s)
        idx = np.nonzero((v[:, 0] >= 0) == (s > 0))[0]
        for c in range(0, len(idx), chunk):
            i = idx[c:c + chunk]
            p = v[i]
            best = np.full((len(tb), len(i)), 99.)
            dr = np.zeros((len(tb), len(i), 3))
            al = np.zeros((len(tb), len(i)))
            for k, (nm, w, L) in enumerate(tb):
                acc = np.zeros((len(i), 3))
                ws = np.zeros(len(i))
                aa = np.zeros(len(i))
                for P in L:
                    P = np.array(P, float)
                    sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
                    for q, (a, b) in enumerate(zip(P, P[1:])):
                        e = b - a
                        l = np.linalg.norm(e)
                        t = np.clip((p-a)@e/l**2, 0, 1)
                        d = np.linalg.norm(p - a - t[:, None]*e, axis=1)/w
                        wt = np.exp(-3*d*d) + 1e-9
                        acc += wt[:, None]*e/l
                        aa += wt*(sl[q] + t*l)/sl[-1]
                        ws += wt
                        best[k] = np.minimum(best[k], d)
                dr[k] = acc/ws[:, None]
                al[k] = aa/ws
            o = np.argsort(best, 0)[:2]
            r = np.arange(len(i))
            W[i] = o[0]
            G[i] = (best[o[1], r] - best[o[0], r])
            D[i] = dr[o[0], r]
            S[i] = al[o[0], r]
    return W, G, D, S
