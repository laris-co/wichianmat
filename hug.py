"""hug.py: where a bone comes through the skin, lift the skin softly over it"""
import numpy as np
from scipy.spatial import cKDTree as KD

sm = lambda x, a, b: (lambda t: t*t*(3 - 2*t))(np.clip((x-a)/(b-a), 0, 1))

class Hug:
    def __init__(s, rest, f, A):
        s.f, s.A, s.k = f, A, sm(rest[:, 2], 3.5, 6.)

    def nor(s, m):
        t = m[s.f]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        v = np.stack(
            [np.bincount(s.f.ravel(), np.repeat(n[:, k], 3), len(m)) for k in range(3)], 1)
        return v/(np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)

    def sd(s, m, P, n):
        d, j = KD(m).query(P)
        return ((P - m[j])*n[j]).sum(1), j

    def __call__(s, m, P, margin=.10, it=9):
        m0 = m = np.asarray(m, float)
        first = None
        best = (1e9, m, 0.)
        for r in range(it):
            n = s.nor(m)
            for _ in range(12):
                n = s.A@n
            n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
            e, j = s.sd(m, P, n)
            e = np.where(s.k[j] > .5, e, -1)
            sc = (np.clip(e, 0, 9)**2).sum()
            first = e.max() if first is None else first
            if sc < best[0]:
                best = (sc, m, e.max())
            t = np.zeros(len(m))
            np.maximum.at(t, j, np.clip(e + margin, 0, 2.5))
            h = t.copy()
            for _ in range(45):
                h = np.maximum(h*.965, s.A@h)
            for _ in range(25):
                h = s.A@h
            m = m + n*(h*s.k)[:, None]
        return best[1] - m0, float(first), float(best[2])
