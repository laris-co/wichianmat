"""blink.py: closes the eyelids (numpy only). lids(P,root,k,per): moves skin (per=1) or hair points; k 0 = open, 1 = closed.
A place on a lid is a length along the ball (eyeplace.onball), so the skin slides over the ball and never folds. The upper lid does most of the way, the lower one comes up to meet it, and both ride over the clear dome of the eye."""
import numpy as np
from layout import head
from eyeplace import EX, EF, EU, ER, HALF, IN, EYE, onball, ray, bulge, rims, sm

UM, UH = (HALF-IN)/2, (HALF+IN)/2
TOP, LOW = .95, .75  # how far above and below the opening the skin gives way
_o = np.array(head(0, 0, 0), float)
_B = np.stack([np.array(head(*e), float) - _o for e in np.eye(3)])
_Bi = np.linalg.inv(_B)  # rows: head axes in body space, length HS

def lids(P, root, k, per=1):
    if k <= 0:
        return P
    P = np.array(P, 'f4')
    out = P.reshape(len(root), per, 3)
    for s in (1, -1):
        c0 = np.array(head(s*EX, EF, EU), float)
        near = np.nonzero(((root - c0)**2).sum(1) < 2.7**2)[0]
        r = (root[near] - c0)@_Bi
        U, V, c, n = onball(r, s)
        y = n - bulge(c)
        u = UM + (U-UM)*.90
        hi, lo = rims(u, s)
        el = np.sqrt(np.clip(1 - ((u-UM)/UH)**2, 0, 1))
        vc = .60*lo + .40*hi
        up = V > vc
        rim = np.where(up, hi, lo)
        end = np.where(up, hi + TOP, lo - LOW)
        t = np.clip((V-rim)/(end-rim), 0, 1)
        meet = vc + np.where(up, -.035, .035)*el**.5
        go = meet + (end-meet)*t
        w = (1 - sm((y-.45)/.65))*(np.abs(u - UM) < UH)*(c > -.2)*(t < 1)*(n > .55*ER)
        V1 = V + (go-V)*k*w
        c1 = np.cos(np.hypot(U, V1)/ER)
        n1 = n + (bulge(c1) - bulge(c))*w*sm((y+.12)/.12)
        g = np.nonzero(np.abs(V1 - V) > 1e-5)[0]
        A0 = r[g]/n[g, None]
        A1 = ray(U[g], V1[g], s)
        i = near[g]
        q = (out[i] - root[i][:, None])@_Bi
        c_ = (A0*A1).sum(1)[:, None, None]
        x = np.cross(A0, A1)[:, None]
        q = q*c_ + np.cross(np.broadcast_to(x, q.shape),
                            q) + x*(x*q).sum(2, keepdims=True)/(1+c_)
        out[i] = (((A1*n1[g][:, None])[:, None] + q)@_B + c0).astype('f4')
    return out.reshape(-1, 3)
