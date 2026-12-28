"""eyeplace.py: where the eyes sit, how they open and where they look; in head units (numpy only, so Blender can read it too).
A place on the lids is given on the ball itself: U toward the outer corner, V up, both as lengths along the ball. So lid skin can slide on the ball and never fold."""
import numpy as np
from layout import head

EX, EF, EU, ER = 1.54, 4.68, 1.30, .92  # eyeball centre and radius: 14 mm further back and 1.5 mm further out than in version one
AZ, SL = np.radians(30.), np.radians(
    10.
)  # the lids face 27 degrees outward; with the nose 19 degrees down the opening then rises 18 degrees to the outer corner when seen from the front (Thai cats in photographs: 18.6 when calm, 25.6 wide awake)
HALF, IN = .66, 1.15  # opening: how far the outer and the inner corner lie from the middle, along the ball. The blue ends before the inner corner, there one sees 2 mm of moist skin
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

# lid lines: the edge of the blue marked in nine eyes on photographs from five directions, laid back on the ball through the camera of each picture, and one common curve through all of them.
# The opening is a round shape with a point toward the ear, 18.5 mm wide along the ball and 14.9 high; version one ran 5 mm further toward the ear and looked stern
_UP = _smooth([-1.15, -1.07, -1.0, -.93, -.86, -.75, -.6, -.42, -.23, -.05, .13, .28, .42, .54, .61, .66],
              [-.46, -.20, -.02, .16, .31, .435, .53, .625, .685, .675, .615, .53, .415, .27, .15, .02])
_DOWN = _smooth([-1.15, -1.02, -.88, -.74, -.55, -.35, -.15, .04, .22, .40, .55, .66],
                [-.46, -.50, -.545, -.565, -.575, -.54, -.50, -.44, -.345, -.24, -.115, .02])
BLUE = (-.17, .02, .755)  # the inner edge of the blue is a piece of this circle (U, V, radius): beyond it lies the moist third eyelid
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
    a = np.array([-IN + .05, -.44])
    b = np.array([-IN - .20, -.78])
    d = b - a
    t = np.clip(((U - a[0])*d[0] + (V - a[1])*d[1])/(d@d), 0, 1)
    return np.hypot(U - a[0] - t*d[0], V - a[1] - t*d[1]) - (.070 - .055*t)
