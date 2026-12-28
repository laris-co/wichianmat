"""blink_check.py: looks straight at one eye and marks where a lid covers it (#) and where the eye itself shows (.); open, half and shut"""
import numpy as np, blink as b
from eyeplace import EX, EF, EU, ER, onball, bulge
from layout import head

Z = np.load('skin.npz')
v, f = Z['v'], Z['f']
q = np.array(head(EX, EF, EU), float)
w = b._B[1]/np.linalg.norm(b._B[1])
az = np.radians(20)
w = w*np.cos(az) + np.array([1., 0, 0])*np.sin(az)
x = np.cross([0, 0, 1.], w)
x /= np.linalg.norm(x)
u = np.cross(w, x)
tot = []
for k in (0, .5, .8, 1.):
    o = b.lids(v, v, k)
    T = o[f]
    t = T[np.linalg.norm(T.mean(1) - q, axis=1) < 2.4]
    e1 = t[:, 1] - t[:, 0]
    e2 = t[:, 2] - t[:, 0]
    h = np.cross(-w, e2)
    a = (e1*h).sum(1)
    a[abs(a) < 1e-12] = 1e-12
    L = []
    seen = 0
    for j in np.linspace(1., -1., 21):
        l = ''
        for i in np.linspace(-1.2, 1.2, 41):
            p = q + x*i + u*j + w*4
            s = p - t[:, 0]
            U = (s*h).sum(1)/a
            c = np.cross(s, e1)
            V = (c@ -w)/a
            D = (c*e2).sum(1)/a
            ok = (U >= 0) & (V >= 0) & (U + V <= 1)
            r = (p - w*np.linspace(1., 5., 400)[:, None] - q)@b._Bi
            _, _, cc, n = onball(r, 1)
            eye = np.nonzero(n < bulge(cc))[0]
            de = np.linspace(1., 5., 400)[eye[0]] if len(eye) else 9.
            hit = ok.any() and D[ok].min() < de + .004
            l += '#' if hit else ('.' if de < 9 else ' ')
            seen += (not hit) and de < 9
        L.append(l)
    print('shut', k, 'eye showing at', seen, 'of', 21*41, 'points')
    print('\n'.join(L[2:18]))
