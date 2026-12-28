"""sdf.py: soft shapes on a grid: ellipsoids, chains of round or oval beads, soft joins and soft cuts"""
import numpy as np
from skimage.measure import marching_cubes

class Clay:
    def __init__(s, lo, hi, h, to=None):
        s.h = h
        s.lo = np.array(lo, 'f4')
        s.n = np.ceil((np.array(hi) - lo)/h).astype(int) + 1
        s.D = np.full(s.n, 9., 'f4')
        s.ax = [(s.lo[i] + np.arange(s.n[i])*h).astype('f4') for i in range(3)]

    def box(s, lo, hi):
        i = np.clip(np.floor((np.array(lo) - s.lo)/s.h).astype(int), 0, s.n)
        j = np.clip(np.ceil((np.array(hi) - s.lo)/s.h).astype(int) + 1, 0, s.n)
        return tuple(slice(a, b) for a, b in zip(i, j))

    def pts(s, b):
        return np.stack(np.meshgrid(*[a[q] for a, q in zip(s.ax, b)], indexing='ij'), -1)

    def add(s, b, d, k):
        a = s.D[b]
        h = np.clip(.5 + .5*(a-d)/k, 0, 1)
        s.D[b] = a*(1-h) + d*h - k*h*(1-h)

    def cut(s, b, d, k):
        a = s.D[b]
        d = -d
        h = np.clip(.5 - .5*(a-d)/k, 0, 1)
        s.D[b] = a*(1-h) + d*h + k*h*(1-h)

    def ell(s, c, r, k=.3, R=None, cut=False, pad=1.6):
        c = np.array(c, 'f4')
        r = np.array(r if np.ndim(r) else (r, )*3, 'f4')
        m = r.max() + k + pad if R is not None else r + k + pad
        b = s.box(c - m, c + m)
        p = s.pts(b) - c
        if p.size == 0:
            return
        if R is not None:
            p = p@np.array(R, 'f4').T
        q = np.linalg.norm(p/r, axis=-1)
        g = np.linalg.norm(p/(r*r), axis=-1)
        d = q*(q-1)/np.maximum(g, 1e-6)
        d = np.where(q < .05, -r.min(), d)
        (s.cut if cut else s.add)(b, d, k)

    def chain(s, P, k=.3, sub=12, flat=None, cut=False, inner=None):
        """beads P=(x,y,z,r) smoothed; flat=(axis vector, factor) squeezes across that axis"""
        P = np.array(P, float)
        Q = np.vstack([2*P[0] - P[1], P, 2*P[-1] - P[-2]])
        Q[0, 3], Q[-1, 3] = P[0, 3], P[-1, 3]
        o = []
        for a, b, c, d in zip(Q, Q[1:], Q[2:], Q[3:]):
            t = np.linspace(0, 1, sub, endpoint=False)[:, None]
            o.append(
                .5*(2*b + (c-a)*t + (2*a - 5*b + 4*c - d)*t**2 + (3*b - a - 3*c + d)*t**3))
        o = np.vstack(o + [P[-1:]])
        m = o[:, 3].max() + k + 1.2
        b = s.box(o[:, :3].min(0) - m, o[:, :3].max(0) + m)
        p = s.pts(b).astype('f4')
        D = np.full(p.shape[:3], 99., 'f4')
        if p.size == 0:
            return
        fl = None if flat is None else (np.array(flat[0], 'f4')/np.linalg.norm(flat[0]),
                                        flat[1])
        for a, e in zip(o, o[1:]):
            A, E = a[:3].astype('f4'), e[:3].astype('f4')
            v = E - A
            q = p - A
            t = np.clip(q@v/max(v@v, 1e-9), 0, 1)
            w = q - t[..., None]*v
            if fl:
                x = w@fl[0]
                w = w + np.multiply.outer(x*(1/fl[1] - 1), fl[0]).astype('f4')
            d = np.linalg.norm(w, axis=-1) - (a[3] + t*(e[3] - a[3]))
            D = np.minimum(D, d)
        if inner:
            pass
        (s.cut if cut else s.add)(b, D, k)

    def mesh(s, level=0.):
        v, f, _, _ = marching_cubes(s.D, level)
        return v*s.h + s.lo, f

def taubin(v, f, n=8, a=.5, b=-.53):
    from scipy.sparse import coo_matrix
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.vstack([e, e[:, ::-1]])
    W = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(v), )*2).tocsr()
    W.data[:] = 1
    d = np.maximum(np.asarray(W.sum(1)).ravel(), 1)
    for i in range(n):
        for q in (a, b):
            v = v + q*((W@v)/d[:, None] - v)
    return v

def normals(v, f):
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    o = np.zeros_like(v)
    for i in range(3):
        np.add.at(o, f[:, i], n)
    return o/np.maximum(np.linalg.norm(o, axis=1), 1e-12)[:, None]
