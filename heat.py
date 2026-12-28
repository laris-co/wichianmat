"""heat.py: how warm is the skin of a cat, place by place?  A small heat model on the same clay as the body -> heat.npz (degrees C per skin point)
Warm blood heats the flesh, the fur keeps the heat in, the air takes it away.  In every little cube of flesh:  k * curvature of T + blood * (Ta - T) = 0,  and at the skin  heat out = H * (T - air).
Blood that runs out into a leg, the tail or an ear gives warmth to the vein beside it on the way, so it arrives cooler.
The Siamese pigment enzyme works only where the skin is cool; so this map, and not a painted mask, tells where a kitten begins to darken."""
import numpy as np, os, sys, time
import scipy.sparse as sp
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates
from layout import *
import body as BD, headform as HF

R = os.path.dirname(os.path.abspath(__file__))
st = lambda x, a, b: (lambda t: t*t*(3 - 2*t))(np.clip((x-a)/(b-a), 0, 1))
AIR = float(os.environ.get('AIR', 25))   # room temperature
CORE = 38.6                              # inside a healthy cat
K = .50                                  # W per m and degree: flesh
KFUR = .045                              # W per m and degree: fur with the air in it
WET = 34.                                # W per m2 and degree: what a wet nose loses by drying, set so that the nose comes out as measured on healthy cats (24 to 27 C)
HAIR = 9.0                               # W per m2 and degree: from the outside of the fur to the room (moving air and heat rays)

def seg(p, a, b):
    e = b - a
    t = np.clip((p-a)@e/(e@e), 0, 1)
    return np.linalg.norm(p - a - t[:, None]*e, axis=1), t

def limb(p):
    """how far out along a leg, the tail or the muzzle a place lies: 0 on the trunk .. 1 at the end; and which"""
    o = np.zeros(len(p))
    for s, q in (('L', 1), ('R', -1)):
        j = J[s]
        for P, L0 in (([j['hum'][1], j['rad'][1], j['hand'][1], j['toesf'][1]], 0), ([j['fem'][1], j['tib'][1], j['foot'][1], j['toesh'][1]], 0)):
            P = [np.asarray(x, float) for x in P]
            l = np.r_[0, np.cumsum([np.linalg.norm(b-a) for a, b in zip(P, P[1:])])]
            D, U = zip(*[(lambda r: (r[0], (l[i] + r[1]*(l[i + 1] - l[i]))/l[-1]))(seg(p, P[i], P[i + 1])) for i in range(3)])
            D, U = np.array(D), np.array(U)
            i = D.argmin(0)
            d, u = D[i, np.arange(len(p))], U[i, np.arange(len(p))]
            o = np.maximum(o, u*(d < 3.2)*(p[:, 0]*q > 0)*(p[:, 2] < 14))
    c, u = spline(TAIL, 160)
    d, i = cKDTree(np.c_[np.zeros(len(c)), c]).query(p)
    o = np.maximum(o, (u[i]/u[-1])*(d < 2.6)*(p[:, 1] > 14.8))
    q = tohead(p)
    o = np.maximum(o, .75*st(HF.long(q)[:, 1], 6.3, 9.2)*(p[:, 2] > 20))
    return o

def fur(p):
    """thickness of the coat in metres (hair lies slanted, so about .45 of its length)"""
    q = tohead(p)
    L = np.full(len(p), 1.6)
    L -= 1.15*st(p[:, 2], 13, 5)*(p[:, 1] < 20)                                  # legs and paws
    hd = st(q[:, 1], .5, 3.0)*(p[:, 2] > 22)*(p[:, 1] < -10)
    L = L*(1-hd) + hd*(.75 - .60*st(HF.long(q)[:, 1], 5.0, 9.0))                 # face: short, on the muzzle very short
    L = np.where(p[:, 1] > 16.5, np.minimum(L, 1.1), L)
    nose = np.linalg.norm((q - HF.NC)/np.array([.60, .45, .55]), axis=1) < 1.1
    return np.where(nose, 0., .45*np.maximum(L, .15))/100, nose

def solve(h=.30, air=AIR, drop=float(os.environ.get('DROP', 5.0)), verbose=True):
    g = BD.grid(h)
    BD.common(g)
    HF.add_head(g, fine=False)
    IN = g.D < 0
    ix = -np.ones(IN.shape, int)
    ix[IN] = np.arange(IN.sum())
    P = g.pts(tuple(slice(None) for _ in range(3)))[IN].astype(float)
    n = len(P)
    lim = limb(P)
    depth = -g.D[IN]
    Ta = CORE - drop*lim**1.1                                                    # arterial blood arrives cooler far out
    wc = 9000*np.exp(-3.2*lim)*np.where(depth > 1.0, 1.6, .55)                   # W per m3 and degree: rich blood flow inside, little in skin and in the far ends
    dx = h/100
    diag = wc*dx**3
    rhs = wc*dx**3*Ta
    rows, cols, vals = [], [], []
    fu, nose = fur(P)
    H_ = 1/(1/HAIR + fu/KFUR) + WET*nose                                          # the wet nose loses more by drying
    for ax in range(3):
        for sg in (1, -1):
            nb = np.roll(ix, -sg, ax)[IN]
            i = np.arange(n)
            k = nb >= 0
            c = K*dx
            diag[k] += c
            rows.append(i[k]); cols.append(nb[k]); vals.append(np.full(k.sum(), -c))
            o = ~k
            ho = H_[o]*dx*dx*.72                                                 # a staircase of cubes has about 1.4 times the true surface
            ho = 1/(1/ho + dx/2/(K*dx*dx))
            diag[o] += ho
            rhs[o] += ho*air
    M = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)) + sp.diags(diag)
    x, info = cg(M, rhs, x0=Ta, rtol=1e-6, maxiter=4000, M=sp.diags(1/diag))
    if verbose:
        print('cubes', n, 'cg', info, 'flesh %.1f .. %.1f C' % (x.min(), x.max()))
    return P, x, H_, dx

def ears(t, air=AIR):
    """an ear is a thin leaf that loses heat on both sides: warm at the foot, cool at the tip. t: height 0 .. 1"""
    n = 200
    z = np.linspace(0, 1, n)
    L, th = .058, np.interp(z, [0, 1], [.0032, .0012])
    H2 = 2/(1/HAIR + .0009/KFUR)
    wc = 5200*np.exp(-1.2*z)
    Ta = CORE - 1.6 - 1.5*z
    dz = L/(n-1)
    a = K*th/dz**2
    A_ = np.diag(2*a + H2 + wc*th) - np.diag(a[1:], -1) - np.diag(a[:-1], 1)
    b = H2*air + wc*th*Ta
    A_[0] = 0; A_[0, 0] = 1; b[0] = 36.6
    A_[-1, -2] = -2*a[-1]
    return np.interp(t, z, np.linalg.solve(A_, b))

if __name__ == '__main__':
    t0 = time.time()
    P, x, H_, dx = solve()
    Z = np.load(R + '/skin.npz')
    v = Z['v'].astype(float)
    d, i = cKDTree(P).query(v, k=6)
    w = 1/(d + .02)
    T = (x[i]*w).sum(1)/w.sum(1)                                                 # temperature of the outer layer of cubes
    fu, nose = fur(v)
    h_ = 1/(1/HAIR + fu/KFUR) + WET*nose
    T = (T*K/(.0015) + h_*AIR)/(K/.0015 + h_)                                    # and of the very surface above them
    o = dict(T=T.astype('f4'))
    for s in 'LR':
        o['ear' + s] = ears(Z[f'ear{s}i'][:, 0]).astype('f4')
    np.savez_compressed(R + '/heat.npz', **o)
    q = tohead(v)
    pl = dict(back=(np.abs(v[:, 0]) < 1) & (v[:, 2] > 27) & (np.abs(v[:, 1]) < 8), belly=(v[:, 2] < 14.5) & (np.abs(v[:, 1]) < 6) & (np.abs(v[:, 0]) < 2) & (v[:, 2] > 12), cheek=(np.abs(q[:, 0]) > 2.6) & (np.abs(q[:, 1] - 3) < .5) & (np.abs(q[:, 2]) < .8), forehead=(np.abs(q[:, 0]) < .8) & (np.abs(q[:, 1] - 3.9) < .4) & (q[:, 2] > 2.4), under_eye=(np.abs(np.abs(q[:, 0]) - 1.5) < .3) & (np.abs(q[:, 1] - 5.5) < .4) & (np.abs(q[:, 2]) < .4), bridge=(np.abs(q[:, 0]) < .3) & (np.abs(q[:, 1] - 6.2) < .3) & (q[:, 2] > .8), nose=nose, elbow=(v[:, 2] > 10) & (v[:, 2] < 12) & (v[:, 1] < -7), wrist=(v[:, 2] > 3.5) & (v[:, 2] < 5) & (v[:, 1] < -5), forepaw=(v[:, 2] < 1.5) & (v[:, 1] < -5), heel=(v[:, 2] > 6) & (v[:, 2] < 7.5) & (v[:, 1] > 13), hindpaw=(v[:, 2] < 1.5) & (v[:, 1] > 5), tail_root=(v[:, 1] > 17) & (v[:, 1] < 19) & (v[:, 2] > 24), tail_tip=(v[:, 2] > 41))
    for n, k in pl.items():
        print('%-10s %5d  %5.1f C' % (n, k.sum(), T[k].mean() if k.any() else np.nan))
    print('ear foot, middle, tip', ears(np.array([.1, .5, .97])).round(1), 'C |', round(time.time() - t0, 1), 's')
