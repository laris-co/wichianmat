"""breed.py: the two kinds of Siamese from one cat (after ยายสาย's notes on the two types). thai = old Thai type, show = modern CFA type. warp(P, kind) moves any points: skin, hair, bones."""
import numpy as np
from layout import *

sm = lambda x, a, b: (lambda t: t*t*(3 - 2*t))(np.clip((x-a)/(b-a), 0, 1))
#        muzzle, cheek, vault, dip, ear, ear out, trunk, legs, tail, neck
KIND = dict(
    show=dict(muz=.20, cheek=-.13, vault=-.10, dip=.10, ear=1.20, out=.22, trunk=-.13,
              leg=.055, tail=-.22, neck=-.12, long=.03, wide=.55), thai=dict(
                  muz=-.13, cheek=.10, vault=.09, dip=-.20, ear=.84, out=-.05, trunk=.10,
                  leg=-.07, tail=.12, neck=.10, long=-.03, wide=0.))
_Z = np.load(__file__.rsplit('/', 1)[0] + '/skin.npz')
EYE = _Z['eye']
ER = float(_Z['er'])
TL, _ = spline(TAIL, 160)

def core(P, k):
    P = np.asarray(P, float)
    h = tohead(P)
    w = sm(h[:, 1], -1.2, 1.6)*sm(P[:, 2], 24.5, 27.5)
    x, f, u = h.T
    f2 = f + k['muz']*np.maximum(0, f - 3.6)*sm(f, 3.6, 5.5)
    x2 = x*(1 + k['cheek']*(1 - .35*sm(f, 5.5, 8.5)))
    u2 = u + k['vault']*np.maximum(0, u - .6)*(1 - sm(f, 3.5, 6.5))
    u2 = u2 + k['dip']*np.exp(-((f-5.6)/1.0)**2)*sm(u, .6, 1.6)
    H = head(x2, f2, u2)
    y, z = P[:, 1], P[:, 2]
    ts = 1 + k['trunk']*(1-w)
    nk = sm(-y, 14.5, 17.5)*sm(z, 23.5, 26)
    ts = ts + (k['neck'] - k['trunk'])*nk*(1-w)
    leg = sm(16 - z, 0, 5)
    xc = np.sign(P[:, 0])*2.5*sm(np.abs(P[:, 0]), .5, 2.)
    X = np.where(
        True,
        P[:, 0]*ts*(1-leg) + (xc*(1 + k['trunk']) + (P[:, 0] - xc)*(1 + k['trunk']*.6))*leg,
        0)
    out = np.c_[X, y, z]
    on = (y > 15.5)
    if on.any():
        q = P[on][:, 1:]
        d = ((q[:, None] - TL[None])**2).sum(2)
        i = d.argmin(1)
        a = sm(i/159., .06, .2)*(np.sqrt(d.min(1)) < 2.8)
        c = TL[i]
        s = 1 + k['tail']*a
        out[on, 1:] = c + (q-c)*s[:, None]
        out[on, 0] = P[on, 0]*(ts[on]*(1-a) + s*a)
    return out*(1 - w[:, None]) + H*w[:, None]

def place(P, k):
    """legs longer or shorter, trunk a touch longer: the last step, for everything"""
    o = P.copy()
    z = P[:, 2]
    o[:, 2] = z + k['leg']*np.clip(z, 0, 17)
    o[:, 1] = P[:, 1]*(1 + k['long']*sm(np.abs(P[:, 1]), 0, 1)*0 + k['long']*.6)
    return o

def warp(P, kind, per=1):
    k = KIND[kind]
    P = np.asarray(P, float)
    root = np.repeat(P[::per], per, 0) if per > 1 else P
    o = np.empty_like(P)
    for i in range(0, len(P), 300000):
        o[i:i + 300000] = core(P[i:i + 300000], k)
    ec = core(EYE, k)  # round the eye everything moves as one, so lids still fit the ball
    for e, c in zip(EYE, ec):
        d = np.linalg.norm(root - e, axis=1)
        a = (1 - sm(d, ER*1.35, ER*2.6))[:, None]
        o = o*(1-a) + (P + (c-e))*a
    return place(o, k)

def eyes(kind):
    k = KIND[kind]
    return place(core(EYE, k), k)

def ear(P, s, kind):
    """ears keep their form: larger or smaller about the middle of the base, a little further out"""
    k = KIND[kind]
    v = _Z[f'ear{s}v'].astype(float)
    h = tohead(v)
    b = v[h[:, 2] < np.quantile(h[:, 2], .12)].mean(0)
    q = 1 if s == 'L' else -1
    c = core(b[None], k)[0]
    a = -q*k['out']
    R = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
    R = R if q > 0 else R
    return place((np.asarray(P, float) - b)*k['ear']@R.T + c +
                 np.array([q*k['wide'], 0, -.35*k['wide']]), k)
