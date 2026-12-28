"""see.py: can a bone be seen through the skin? Looks from ten directions; returns seen area in cm2 (largest view), how far the bone stands in front of the skin, and which bones."""
import numpy as np
from scipy.ndimage import maximum_filter as MF

DIR = [(np.sin(np.radians(a))*np.cos(np.radians(e)),
        -np.cos(np.radians(a))*np.cos(np.radians(e)), np.sin(np.radians(e)))
       for a, e in ((0, 5), (45, 8), (90, 5), (135, 8), (180, 5), (225, 8), (270, 5),
                    (315, 8), (90, 70), (90, -60))]

def seen(m, f, bones, h=.12, over=.3):
    t = m[f]
    S = np.vstack([m, t.mean(1), t[:, 0]*.5 + t[:, 1]*.5])
    names = list(bones)
    P = np.vstack([bones[n] for n in names])
    who = np.repeat(np.arange(len(names)), [len(bones[n]) for n in names])
    best = (0., 0., {})
    lo = np.minimum(S.min(0), P.min(0))
    for d in DIR:
        d = np.array(d)
        r = np.cross([0, 0, 1.], d)
        r /= np.linalg.norm(r)
        u = np.cross(d, r)
        g = lambda X: np.c_[X@r, X@u]
        a, b = g(S), g(P)
        o = np.minimum(a.min(0), b.min(0)) - 1
        a = ((a-o)/h).astype(int)
        b = ((b-o)/h).astype(int)
        n = np.maximum(a.max(0), b.max(0)) + 3
        Z = np.full(n[0]*n[1], -99.)
        np.maximum.at(Z, a[:, 0]*n[1] + a[:, 1], S@d)
        Z = MF(Z.reshape(n), 3)
        ex = np.minimum(P@d - Z[b[:, 0], b[:, 1]], 5.)
        k = ex > over
        if k.any():
            area = len(np.unique(b[k, 0]*n[1] + b[k, 1]))*h*h
            if area > best[0]:
                w = {
                    names[i]: round(float(ex[k & (who == i)].max()), 2)
                    for i in np.unique(who[k])
                }
                best = (area, float(
                    ex.max()), dict(sorted(w.items(), key=lambda x: -x[1])[:5]))
    return best
