"""layout.py: joints of a grown Siamese in centimetres. X its left, -Y the way it looks, Z up. Bone lengths near those of a real cat."""
import numpy as np

A = lambda *p: np.array(p, float)

def rise(y):
    """the hindquarters stand higher, so the knee opens to about 120 degrees as in measured cats"""
    t = np.clip((np.asarray(y, float) + 5)/16, 0, 1)
    return 2.1*t*t*(3 - 2*t)

HUM, RAD, FEM, TIB = 9.6, 9.3, 10.4, 11.1

def ik(a, c, l1, l2, fwd):
    """middle joint between a and c; fwd=-1 bends toward -Y (knee), +1 toward +Y (elbow)"""
    d = c - a
    D = np.linalg.norm(d)
    D2 = min(D, l1 + l2 - .05)
    u = d/D
    h = (l1*l1 - l2*l2 + D2*D2)/(2*D2)
    r = np.sqrt(max(0, l1*l1 - h*h))
    b = A(0, fwd, 0)
    b -= u*b.dot(u)
    b /= np.linalg.norm(b)
    return a + u*h + b*r

def legs(s, fore, hind):
    J = {}
    sh = A(s*2.65, -13.7 + fore*.10, 20.95)
    wr = A(s*2.25, -11.9 + fore, 4.55)
    el = ik(sh, wr, HUM, RAD, 1)
    el[0] = s*2.85
    J['scap'] = (A(s*1.70, -10.3, 27.1), sh)
    J['hum'] = (sh, el)
    J['rad'] = (el, wr)
    mc = wr + A(s*.05, -.75, -3.25)
    J['hand'] = (wr, mc)
    J['toesf'] = (mc, mc + A(0, -2.5, -.55))
    hp = A(s*2.35, 13.1, 22.5 + rise(13.1))
    hk = A(s*2.75, 16.6 + hind, 6.6)
    kn = ik(hp, hk, FEM, TIB, -1)
    kn[0] = s*3.75
    mt = hk + A(s*.05, -1.0, -5.3)
    J['fem'] = (hp, kn)
    J['tib'] = (kn, hk)
    J['foot'] = (hk, mt)
    J['toesh'] = (mt, mt + A(0, -2.7, -.55))
    return J

J = {
    'L': legs(1, 4.05, -1.2),
    'R': legs(-1, 3.05, 1.5)
}  # forearms 5 and 9 degrees from upright, as in standing cats in photographs (0 to 9): the paws stand right under the shoulder blades
SPINE = np.array([(-14.55, 29.95), (-14.45, 28.3), (-14.22, 26.6), (-13.82, 25.0),
                  (-12.95, 23.7), (-11.45, 23.35), (-9.1, 24.05), (-6, 24.95), (0, 25.45),
                  (6, 25.52), (11, 25.42), (14.8, 24.2)])
SPINE[:, 1] += rise(SPINE[:, 0])
TAILS = np.array(
    [0, 3.6, 7.2, 11., 15., 19., 22.6, 24.8, 26.1, 27.]
)  # places along the tail in cm: closer together at the end, where it narrows to a soft round brush

def _tail():
    """27 cm; the tail runs on level behind the croup, then lifts in one single curve, the tip leaning a little toward the head, as on photographed Thai cats standing at ease"""
    s = np.linspace(0, 27, 541)
    a = np.interp(s, [0, 4, 9, 14, 19, 27], [-5, -1, 15, 48, 80, 113])
    a = np.radians(
        np.convolve(np.pad(a, 60, mode='edge'),
                    np.hanning(121)/np.hanning(121).sum(), 'valid'))
    P = np.c_[14.8 + np.r_[0, np.cumsum(np.cos(a[:-1]))]*s[1],
              24.2 + rise(14.8) + np.r_[0, np.cumsum(np.sin(a[:-1]))]*s[1]]
    return P[np.round(TAILS*20).astype(int)]

TAIL = _tail()

def spline(P, n=400):
    Q = np.vstack([2*P[0] - P[1], P, 2*P[-1] - P[-2]])
    o = []
    for a, b, c, d in zip(Q, Q[1:], Q[2:], Q[3:]):
        t = np.linspace(0, 1, 60, endpoint=False)[:, None]
        o.append(.5*(2*b + (c-a)*t + (2*a - 5*b + 4*c - d)*t**2 + (3*b - a - 3*c + d)*t**3))
    o = np.vstack(o + [P[-1:]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(o, axis=0), axis=1))]
    u = np.linspace(0, s[-1], n)
    return np.c_[np.interp(u, s, o[:, 0]), np.interp(u, s, o[:, 1])], u

HEAD = A(
    0, -14.35, 30.35
)  # where skull meets neck. The neck bones of a cat stand nearly upright (X-ray film, Exp Brain Res 61:549), so the neck one sees is short: from the ear to the withers .26 to .36 of the shoulder height; crown 1.24 times as high as the shoulder
PITCH = np.radians(
    -19
)  # a calm cat carries its head 17 degrees nose down (Neuroscience 2016, sitting; 10 to 30 when walking); from the front the nose then lies .7 pupil distances below the eyes, as in 15 photographed Thai cats
NECKLINE = (np.array([-12.0, 23.2]), np.array([
    -14.2, 29.7
]))  # y,z: a turn of the head starts at the first point and is complete at the second

def turnshare(y, z):
    """how far the skin of the neck follows a turn of the head: not at all below the line from withers to breast, fully above the line from nape to throat; all of the head is stiff"""
    t = np.clip((-.855*y + .518*z - 20.0)/7.0, 0, 1)
    return t*t*t*(t*(6*t - 15) + 10)

HS = 1.18  # at this scale the eyeball is 2.1 cm (measured 2.0), the skull 10.8 cm long (male Siamese 10.8, Rev Bras Med Vet 38) and 6.1 to 6.3 cm across the cheekbones (6.1 to 6.6)

def head(x, f, u):
    """head coordinates (x left, f forward from the neck joint, u up) -> body coordinates, nose a little down"""
    x, f, u = np.broadcast_arrays(np.asarray(x, float), np.asarray(f, float),
                                  np.asarray(u, float))
    c, s = np.cos(PITCH), np.sin(PITCH)
    x, f, u = x*HS, f*HS, u*HS
    return np.stack([x, HEAD[1] - (f*c - u*s), HEAD[2] + f*s + u*c], -1)

def tohead(P):
    c, s = np.cos(PITCH), np.sin(PITCH)
    y = -(P[..., 1] - HEAD[1])
    z = P[..., 2] - HEAD[2]
    return np.stack([P[..., 0], y*c + z*s, -y*s + z*c], -1)/HS

PIVOT = 14.3  # the head turns to the side round the upright neck, which stands at y = -14.3
