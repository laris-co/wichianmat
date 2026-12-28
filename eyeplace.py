"""eyeplace.py: where the eyes sit, how they open and where they look; in head units (numpy only, so Blender can read it too).
A place on the lids is given on the ball itself: U toward the outer corner, V up, both as lengths along the ball. So lid skin can slide on the ball and never fold."""
import numpy as np
from layout import head

EX, EF, EU, ER = 1.40, 5.95, 1.21, .88  # eyeball centre and radius
AZ, SL = np.radians(27.1), np.radians(
    9.4
)  # the lids face 27 degrees outward; with the nose 19 degrees down the opening then rises 18 degrees to the outer corner when seen from the front (Thai cats in photographs: 18.6 when calm, 25.6 wide awake)
HALF, IN = 0.980, 1.024  # opening: how far the outer and the inner corner lie from the middle, along the ball. The blue ends before the inner corner, there one sees 2 mm of moist skin
LID = .055  # thickness of the lid at its edge
EYE = [head(s*EX, EF, EU) for s in (1, -1)]
GAZE = (
    22., .25
)  # each eye points 22 degrees outward: in a grown cat the pupil stands far outside the line of sight, so this cat looks straight ahead
sm = lambda x: (lambda t: t*t*(3 - 2*t))(np.clip(x, 0, 1))

def eyeframe(s):
    """axes of one eye in head units: a = toward the outer corner, up, w = out of the eye"""
    w = np.array([np.sin(AZ)*s, np.cos(AZ), 0.191])
    w /= np.linalg.norm(w)
    ux = np.array([np.cos(AZ), -np.sin(AZ)*s, 0])*s
    v = np.cross(ux, w)*s
    v *= np.sign(v[2])
    a = ux*np.cos(SL) + v*np.sin(SL)
    up = v*np.cos(SL) - ux*np.sin(SL)
    ww = np.cross(a, up)
    ww *= np.sign(ww@w)
    return a, up, ww

def onball(r, s):
    """r = points seen from the middle of the ball: U, V, part along the axis (cosine), distance"""
    a, up, ww = eyeframe(s)
    n = np.linalg.norm(r, axis=-1)
    m = np.maximum(n, 1e-9)
    x, y, c = r@a/m, r@up/m, r@ww/m
    h = np.hypot(x, y)
    k = ER*np.arctan2(h, c)/np.maximum(h, 1e-9)
    return x*k, y*k, c, n

def ray(U, V, s):
    """the other way round: the direction out of the ball that belongs to U, V"""
    a, up, ww = eyeframe(s)
    h = np.hypot(U, V)
    t = h/ER
    k = np.sin(t)/np.maximum(h, 1e-9)
    return (U*k)[..., None]*a + (V*k)[..., None]*up + np.cos(t)[..., None]*ww

def bulge(c):
    """how far out the eye reaches at the cosine c from its axis: the ball, or the clear dome in front of it"""
    h, R = .20*ER, .90*ER
    return np.maximum(ER, h*c + np.sqrt(np.maximum(R*R - h*h*(1 - c*c), 0)))

def rims(U, s=1):
    """heights of the upper and the lower lid edge at U (-IN inner corner .. HALF outer corner). Seen from the front the upper lid rises in a round arch from the nose, is highest just outside the pupil and falls again toward the ear: a line that stays high to the ear looks stern. The inner corner runs out low, toward the nose. Its right eye (s<0) opens a touch less: no face is a mirror"""
    hi, lo = _UP(U), _DOWN(U)
    return (hi if s > 0 else lo + .965*(hi-lo)), lo

def _smooth(x, y):
    """a smooth curve through the points (cubic pieces with slopes that never overshoot), numpy only"""
    x, y = np.array(x, float), np.array(y, float)
    h = np.diff(x)
    d = np.diff(y)/h
    m = np.zeros(len(x))
    m[1:-1] = np.where(
        d[:-1]*d[1:] > 0,
        (h[:-1] + h[1:])*3/((2*h[1:] + h[:-1])/np.where(d[:-1] == 0, 1, d[:-1]) +
                            (h[1:] + 2*h[:-1])/np.where(d[1:] == 0, 1, d[1:])), 0)
    m[0], m[-1] = d[0], d[-1]

    def f(t):
        t = np.clip(t, x[0], x[-1])
        i = np.clip(np.searchsorted(x, t, side='right') - 1, 0, len(h) - 1)
        u = (t - x[i])/h[i]
        return (1 + 2*u)*(1 - u)**2*y[i] + u*(1 - u)**2*h[i]*m[i] + u*u*(
            3 - 2*u)*y[i + 1] + u*u*(u-1)*h[i]*m[i + 1]

    return f

_UP = _smooth([
    -1.024, -0.906, -0.801, -0.706, -0.585, -0.397, -0.229, -0.074, 0.076, 0.232, 0.399,
    0.543, 0.98
], [
    -0.289, -0.091, 0.082, 0.203, 0.327, 0.405, 0.429, 0.415, 0.376, 0.314, 0.212, 0.1,
    -0.132
])
_DOWN = _smooth(
    [
        -1.024, -0.941, -0.841, -0.738, -0.578, -0.428, -0.275, -0.118, 0.05, 0.241, 0.384,
        0.542, 0.98
    ], [
        -0.289, -0.316, -0.317, -0.329, -0.378, -0.437, -0.469, -0.472, -0.446, -0.382,
        -0.298, -0.198, -0.132
    ]
)  # lid lines of a wide-awake Thai cat, measured from the front in mm from the middle of the pupil (SOURCES.md) and laid onto the ball: upper lid 1.4 3.0 4.0 4.5 4.7 4.5 3.9 at -6 -4 -2 0 2 4 6, lower lid -6.2 -6.7 -7.2 -7.2 -6.8 -5.9 -4.3; the inner corner lies low at -8.3 -5.7
_tab = {}

def edge(U, V, s=1):
    """distance from the edge of the opening along the ball, below 0 inside it"""
    if s not in _tab:
        g = np.linspace(-2, 2, 321, dtype='f4')
        u = (HALF-IN)/2 + (HALF+IN)/2*np.sin(np.linspace(-np.pi/2, np.pi/2, 281))
        hi, lo = rims(u, s)
        P = np.r_[np.c_[u, hi], np.c_[u, lo]].astype('f4')
        D = np.empty((321, 321), 'f4')
        for i, x in enumerate(g):
            D[i] = np.sqrt(((x - P[:, 0])**2)[None] + (g[:, None] - P[:, 1])**2).min(1)
        H, L = rims(g, s)
        D[(g[:, None] > -IN) & (g[:, None] < HALF) & (g[None] < H[:, None]) &
          (g[None] > L[:, None])] *= -1
        _tab[s] = D
    D = _tab[s]
    x = np.clip((np.asarray(U) + 2)*80, 0, 319.999)
    y = np.clip((np.asarray(V) + 2)*80, 0, 319.999)
    i, j = x.astype(int), y.astype(int)
    x = x - i
    y = y - j
    return D[i, j]*(1-x)*(1-y) + D[i + 1, j]*x*(1-y) + D[i, j + 1]*(1-x)*y + D[i + 1,
                                                                               j + 1]*x*y

def tear(U, V):
    """distance (head units) from the dark line that runs from the inner corner down toward the nose; below 0 = on it"""
    a = np.array([-IN + .06, -.30])
    b = np.array([-IN - .16, -.52])
    d = b - a
    t = np.clip(((U - a[0])*d[0] + (V - a[1])*d[1])/(d@d), 0, 1)
    return np.hypot(U - a[0] - t*d[0], V - a[1] - t*d[1]) - (.070 - .055*t)
