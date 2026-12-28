"""comb.py: when a joint bends, the skin turns a little more or less than a single hair that is only carried along with its root; on the stretched side the hair then dips under the skin and the place looks bare.
Here every hair is turned by what is missing, so it keeps its angle to the skin. numpy only, also runs inside Blender. The head stays as it is (stiff; the lids look after their own hairs)."""
import numpy as np

def normals(V, f):
    V = np.asarray(V, 'f4')
    a = V[f[:, 0]]
    n = np.cross(V[f[:, 1]] - a, V[f[:, 2]] - a)
    N = np.stack([np.bincount(f.ravel(), np.repeat(n[:, k], 3), len(V)) for k in range(3)],
                 1)
    return (N/(np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)).astype('f4')

def comb(P, carried, skin, per=6, most=1.2):
    """P: hairs already moved; carried: their old skin normals, moved along; skin: the normals of the moved skin at their roots"""
    c = (carried*skin).sum(1)
    ax = np.cross(carried, skin)
    s = np.linalg.norm(ax, axis=1)
    g = np.minimum(np.arctan2(s, c), most).astype('f4')
    k = (ax/np.maximum(s, 1e-7)[:, None])[:, None].astype('f4')
    H = np.asarray(P, 'f4').reshape(-1, per, 3)
    r = H[:, :1]
    D = H - r
    co, si = np.cos(g)[:, None, None], np.sin(g)[:, None, None]
    return (r + D*co + np.cross(k, D)*si + k*(D*k).sum(2, keepdims=True)*(1-co)).reshape(
        -1, 3)

class Comb:
    """c=Comb(G,skin points, faces, W) once; c(H,f,V) for every picture: H the hairs at rest, V the moved skin"""
    def __init__(s, G, v, f, W, name='Fur'):
        s.G, s.f = G, f
        s.r, s.i, s.w, s.u, s.q = [W[f'{name}|{c}'] for c in 'riwuq']
        n = normals(v, f)[s.q]
        s.E = np.stack([s.r, s.r + n], 1).reshape(-1, 3).astype('f4')
        s.free = np.where(s.i == G.IX['head'], s.w, 0).sum(1) < .5

    def __call__(s, H, x, V):
        P = s.G.move(H, s.r, s.i, s.w, s.u, x, 6)
        E = s.G.move(s.E, s.r, s.i, s.w, s.u, x, 2).reshape(-1, 2, 3)
        c = (E[:, 1] - E[:, 0]).astype('f4')
        c /= np.linalg.norm(c, axis=1, keepdims=True) + 1e-9
        n = normals(V, s.f)[s.q]
        P = np.asarray(P, 'f4').reshape(-1, 6, 3).copy()
        k = s.free
        P[k] = comb(P[k], c[k], n[k]).reshape(-1, 6, 3)
        return P.reshape(-1, 3)
