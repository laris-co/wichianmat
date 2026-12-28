"""body.py: skin of the grown Siamese around the bones -> skin.npz (body, ears, eye places), all in centimetres. The head is in headform.py; its fine parts are laid on a finer mesh."""
import numpy as np, os, time
from scipy.interpolate import PchipInterpolator as I
from scipy.ndimage import map_coordinates
from sdf import *
from layout import *
import headform as HF
from headform import EYE, ER, ear
from scipy.ndimage import gaussian_filter

R = os.path.dirname(os.path.abspath(__file__))
t0 = time.time()
H = .11
sm = lambda x: (lambda t: t*t*(3 - 2*t))(np.clip(x, 0, 1))
# trunk: y, top, bottom, half width
T = np.array([(-15.3, 23.4, 20.9, 1.7), (-14.5, 24.8, 19.3, 2.65),
              (-13.1, 26.6, 17.6, 3.35), (-10.6, 27.75, 15.4, 3.95), (-6, 28.0, 13.7, 4.35),
              (-1, 28.1, 13.4, 4.50), (4, 28.6, 13.8, 4.50), (8, 28.85, 14.6, 4.62),
              (12, 28.7, 16.3, 4.52), (15, 28.25, 18.9, 3.55), (17.2, 27.65, 21.9, 2.35),
              (18.8, 27.2, 24.3, 1.15)])

def hollows(d, h, sig=1.6):
    """skin and fat fill the hollows between the muscles; what stands out stays as it is"""
    k = max(1, int(round(.15/h)))
    s = gaussian_filter(np.clip(d[::k, ::k, ::k], -3, 3), sig/(h*k), mode='nearest',
                        truncate=3)
    o = np.empty_like(d)
    yz = np.meshgrid(np.arange(d.shape[1])/k, np.arange(d.shape[2])/k, indexing='ij')
    for i in range(d.shape[0]):
        o[i] = map_coordinates(s, [np.full(yz[0].shape, i/k), *yz], order=1, mode='nearest')
    return np.minimum(d, o)

def soften(g, sig=.78):
    """skin and coat hide the seams between the big muscles: blur the clay of the trunk, fading out down the legs and before the tail"""
    b = g.box((-6.6, -32, 9.), (6.6, 20., 40))
    d = g.D[b]
    if d.size:
        w = (sm((g.ax[2][b[2]] - 10.2)/5.6)[None, None, :]*(1 - sm(
            (g.ax[1][b[1]] - 14.5)/3.5))[None, :, None]).astype('f4')
        d = d*(1-w) + w*gaussian_filter(np.clip(d, -3, 3), sig/g.h, mode='nearest',
                                        truncate=3)
        g.D[b] = d*(1-w) + w*hollows(d, g.h)

def paw(g, m, s, k, at=None):
    """one paw: a pad, four toes, a sole. at: the turn and shift of a posed paw"""
    p = (lambda q: q) if at is None else (
        lambda q: at[:, :3]@np.asarray(q, float) + at[:, 3])
    R_ = None if at is None else at[:, :3].T
    g.ell(p(m + A(0, -.75, -.35)), (1.00*k, 1.38*k, .92*k), .38, R=R_)
    for i, (x, y) in enumerate(((-.74, -1.38), (-.27, -1.90), (.27, -1.93), (.76, -1.48))):
        g.chain([(*p(m + A(x*k*.8, y + .95, .10)), .54),
                 (*p(m + A(x*k, y + .1, -.12)), .59),
                 (*p(m + A(x*k*1.02, y - .42, -.51)), .52)], .15)
    g.ell(p(m + A(0, -.5, -.95)), (.75, .65, .35), .2, R=R_)

TAILR = (
    1.90, 1.48, 1.28, 1.18, 1.11, 1.05, .98, .89, .74, .46
)  # a grown cat's tail: nearly even, over the last 4 cm it narrows to a soft round end

def axial(g):
    """trunk, front of the chest, neck and tail: all that hangs on the spine"""
    b = g.box((-6.6, -21.5, 10), (6.6, 21, 33))
    p = g.pts(b)
    y = p[..., 1]
    if p.size:
        yy = g.ax[1][b[1]]
        c = np.clip(yy, T[0, 0], T[-1, 0])
        top, bot, w = [I(T[:, 0], T[:, i])(c)[None, :, None] for i in (1, 2, 3)]
        zc, rz = (top+bot)/2, (top-bot)/2
        low = np.clip((zc - p[..., 2])/rz, 0, 1)
        w = w*(1 - .26*sm(
            (-3. - y)/6.)*low)  # the rib cage of a cat narrows toward the breastbone
        e = 2.2
        q = ((np.abs(p[..., 0])/w)**e + (np.abs(p[..., 2] - zc)/rz)**e)**(1/e)
        d = (q-1)*np.minimum(w, rz)*.96
        o = np.maximum(np.maximum(T[0, 0] - y, y - T[-1, 0]), 0)
        g.D[b] = np.minimum(
            g.D[b],
            np.where(o > 0, np.hypot(np.maximum(d, 0), o),
                     np.maximum(d, np.maximum(T[0, 0] - y, y - T[-1, 0])))).astype('f4')
    g.ell((0, -11.9, 20.6), (3.0, 3.05, 3.8), 2.6)
    [g.ell((s*1.95, 10.5, 28.02), (1.25, 3.1, .70), 1.7) for s in (1, -1)]
    [g.ell((s*2.75, 5.6, 25.0), (1.25, 4.8, 2.3), 1.7)
     for s in (1, -1)]  # front of the chest: it runs slanting back to the forelegs
    HF.neck(g, 2.0)
    g.chain([(0, *a, r) for a, r in zip(TAIL, TAILR)], 1.7)

LEG = 1.08  # with this the legs measure like those of ten photographed cats

def limbs(g, at=None, haunch=1., shin=1., hold=0.):
    """legs. at: {segment: 3x4 map} of a pose, none for standing. haunch, shin: how much the flesh spreads where a sitting cat rests on it; hold: softer joins between thigh, shin and belly. The muscles on top of the thigh and behind it begin on the hip bone, so their upper ends stay with it"""
    go = lambda seg, p: p if at is None else at[seg](np.asarray(p, float)) if callable(at[
        seg]) else at[seg][:, :3]@np.asarray(p, float) + at[seg][:, 3]
    for s, k in ((1, 'L'), (-1, 'R')):
        j = J[k]
        X = A(s, 0, 0)
        a, b_ = j['scap']
        e = j['hum'][1]
        w = j['rad'][1]
        m = j['hand'][1]
        ax = lambda seg: X if at is None else at[seg + k][:, :3]@X

        def ch(B, soft, flat=None, to=None, f=1.):
            g.chain([(*go(q if q in ('body', 'pelvis') else q + k, A(*p)), r*f)
                     for q, p, r in B], soft, flat=None if flat is None else (ax(to), flat))

        ch([('scap', a + A(s*.75, .9, -1.5), 1.35),
            ('scap', a*.5 + b_*.5 + A(s*.65, .4, 0), 1.95),
            ('scap', b_ + A(s*.35, .3, 0), 1.85)], 2.4, .70, 'scap')  # shoulder blade
        ch([('scap', b_ + A(s*.2, .4, -.2), 1.90),
            ('hum', b_*.55 + e*.45 + A(s*.1, .5, 0), 1.75),
            ('hum', e + A(0, .10, .1), 1.30)], 1.4, .80, 'hum')  # upper arm
        ch([('scap', b_*.6 + a*.4 + A(s*.4, 2.3, -1.0), 1.7),
            ('hum', b_*.4 + e*.6 + A(s*.1, 1.9, .4), 1.50),
            ('rad', e + A(0, .80, .45), .72)], 1.9, .75,
           'hum')  # triceps, point of the elbow
        ch([('rad', e + A(0, -.12, 0), 1.66), ('rad', e*.76 + w*.24 + A(0, .04, 0), 1.58),
            ('rad', e*.42 + w*.58 + A(0, .05, 0), 1.34), ('rad', e*.12 + w*.88, 1.12),
            ('rad', w, 1.14), ('hand', w*.4 + m*.6, 1.12),
            ('hand', m + A(0, -.1, .1), 1.12)], .55, .84, 'rad', LEG*1.10)
        g.ell(go('hand' + k, w + A(0, .78, -.15)), (.28, .22, .30), .35)
        g.ell(go('hand' + k, w + A(-s*.78, -.22, -1.12)), (.25, .42, .46), .30)
        g.ell(go('hand' + k, w + A(-s*.86, .34, -.20)), (.22, .46, .42),
              .32)  # pad behind the wrist, dew claw
        paw(g, m, s, 1.35, None if at is None else at['toesf' + k])
        h, kn = j['fem']
        hk = j['tib'][1]
        mt = j['foot'][1]
        ch([('pelvis', h + A(s*.22, -1.9, 1.9), 2.15), ('fem', h + A(s*.55, -.5, -.6), 3.0),
            ('fem', h*.5 + kn*.5 + A(s*.2, .5, .2), 2.75),
            ('fem', kn + A(0, .75, .3), 1.62)], 1.9, .60*haunch, 'fem', haunch)  # thigh
        ch([('pelvis', h + A(s*.32, 2.9, -.1), 2.10),
            ('fem', h*.55 + kn*.45 + A(s*.25, 3.15, -.4), 2.35),
            ('tib', kn*.80 + hk*.20 + A(s*.12, 2.95, .25), 1.95),
            ('tib', kn*.55 + hk*.45 + A(s*.05, 2.15, .45), 1.45),
            ('tib', kn*.32 + hk*.68 + A(0, 1.30, .60), .92)], 1.5 + hold, .68*haunch, 'fem',
           haunch)  # back of the thigh: it runs down the shin and ends in the heel tendon
        ch(
            [('pelvis', h + A(-s*.70, 2.7, -1.3), 1.62),
             ('fem', h*.55 + kn*.45 + A(-s*.95, 2.7, -.7), 1.70),
             ('tib', kn*.80 + hk*.20 + A(-s*.45, 1.9, .1), 1.15)], 1.7 + hold, .85, 'fem',
            haunch
        )  # inner thigh: from behind, rump and thighs are one round mass, with no hollow under the tail
        ch([('body', (s*2.5, 3.6, 20.4), 1.5), ('body', (s*3.0, 6.2, 19.6), 1.8),
            ('fem', kn*.62 + h*.38 + A(-s*.35, -1.0, -.3), 1.75),
            ('fem', kn + A(-s*.2, .05, 1.0), 1.25)], 2.4, .42,
           'fem')  # fold of skin from flank to knee
        ch([('tib', kn + A(0, .05, -.1), 1.46),
            ('tib', kn*.72 + hk*.28 + A(0, .65, .1), 1.66),
            ('tib', kn*.42 + hk*.58 + A(0, .50, .05), 1.46),
            ('tib', kn*.12 + hk*.88 + A(0, .14, .05), 1.14),
            ('tib', hk + A(0, -.02, .1), 1.05)], .7 + hold, .80*shin, 'tib',
           shin*LEG)  # shin with the calf
        ch([('tib', kn*.40 + hk*.60 + A(0, .62, .75), .40),
            ('tib', hk + A(0, .60, .50), .50)], .55)  # heel tendon
        g.ell(go('foot' + k, hk + A(0, -.55, .75)), (.72, .75, 1.05), .9)
        g.ell(go('foot' + k, mt + A(-s*1.0, .33, 1.36)), (.27, .44, .78), .34)
        ch([('foot', hk + A(0, .1, .1), 1.04), ('foot', hk*.5 + mt*.5, 1.03),
            ('foot', mt + A(0, -.1, .15), 1.04)], .4, .82, 'foot', LEG*1.05)
        paw(g, mt, s, 1.25, None if at is None else at['toesh' + k])

TONE = float(os.environ.get('TONE', '1.45'))

def relief():
    """what shows through a short coat, side by side for both flanks: (name, 'out' on the outermost skin | 'in' on the inner side of a leg | 'at' just there, points (bone it rides on, place), width, height; below 0 a hollow) in cm, on the standing cat"""
    o = []
    for s, k in ((1, 'L'), (-1, 'R')):
        j = J[k]
        a, b = j['scap']
        e = j['hum'][1]
        w = j['rad'][1]
        h, kn = j['fem']
        hk = j['tib'][1]
        m = lambda p, q, t: p*(1-t) + q*t
        P = lambda *q: [(g + k if g not in ('body', 'pelvis') else g, np.asarray(p, float))
                        for g, p in q]
        F = lambda n, how, sg, am, *q: o.append((n + k, how, s, P(*q), sg, am))
        F('spine of the shoulder blade', 'out', .75, .16, ('scap', a + A(0, .4, -1.3)),
          ('scap', m(a, b, .5)), ('scap', m(a, b, .84)))
        F('groove before the shoulder blade', 'out', .95, -.17,
          ('scap', a + A(0, -2.1, -2.0)), ('scap', m(a, b, .6) + A(0, -2.0, .2)))
        F('top of the shoulder blade', 'at', .85, .42, ('scap', a + A(s*.15, .5, -.35)))
        F('hollow behind the shoulder', 'out', 1.25, -.24, ('scap', a + A(0, 4.0, -2.9)),
          ('body', (0, -4.9, 20.6)), ('hum', e + A(0, 2.35, 2.6)))
        F('triceps', 'out', 1.25, .24, ('scap', m(a, b, .45) + A(0, 3.0, -.6)),
          ('hum', m(b, e, .55) + A(0, 1.9, 1.0)), ('hum', e + A(0, .55, 1.7)))
        F('point of the shoulder', 'out', .95, .20, ('hum', b + A(0, -.35, -.3)))
        F('crease between breast and foreleg', 'out', .65, -.17,
          ('hum', b + A(0, .5, -3.6)), ('rad', e + A(0, -2.0, .3)))
        F('elbow', 'at', .60, .40, ('rad', e + A(s*.35, 1.45, .35)))
        F('crease behind the elbow', 'out', .65, -.30, ('rad', e + A(0, 2.55, 1.5)),
          ('body', (0, -3.2, 15.2)))
        F('muscle of the forearm', 'out', 1.05, .12, ('rad', m(e, w, .13) + A(0, -.45, 0)),
          ('rad', m(e, w, .34) + A(0, -.35, 0)))
        F('last ribs', 'out', 1.3, .10, ('body', (0, 1.6, 16.2)), ('body', (0, 4.2, 19.6)),
          ('body', (0, 5.4, 24.2)))
        F('flank', 'out', 1.9, -.20, ('body', (0, 8.0, 24.4)), ('body', (0, 7.4, 20.6)))
        F('groove on the thigh', 'out', .75, -.15, ('pelvis', h + A(0, -.4, .6)),
          ('fem', m(h, kn, .55) + A(0, 1.2, .1)), ('tib', m(kn, hk, .16) + A(0, 1.0, .4)))
        F('groove behind the thigh', 'out', .70, -.18, ('pelvis', h + A(0, 3.7, -1.4)),
          ('fem', m(h, kn, .62) + A(0, 3.7, -.2)), ('tib', m(kn, hk, .34) + A(0, 1.5, .5)))
        F('knee', 'at', .70, .18, ('fem', kn + A(s*.35, -1.25, .45)))
        F('calf', 'out', 1.05, .16, ('tib', m(kn, hk, .20) + A(0, .9, .2)),
          ('tib', m(kn, hk, .40) + A(0, .75, .1)))
        for q in ('out', 'in'):
            F('hollow before the heel tendon, ' + q, q, .46, -.19,
              ('tib', m(kn, hk, .60) + A(0, .66, .30)),
              ('tib', m(kn, hk, .92) + A(0, .42, .38)))
    return o

_RL = []

def places():
    """the relief with every point set onto the skin; looked up once on a coarse clay"""
    if _RL:
        return _RL
    g = Clay((-6.6, -19., -.3), (6.6, 21., 32.), .2)
    axial(g)
    limbs(g)
    soften(g)
    xs = np.arange(0, 6.5, .05)
    at = lambda p: map_coordinates(g.D,
                                   ((p - g.lo)/g.h).T, order=1, mode='constant', cval=9.)
    for n, how, s, P, sg, am in relief():
        o = []
        for i, (seg, p) in enumerate(P):
            nx = [(seg, p)] if i == len(P) - 1 else [(seg if t < .5 else P[i + 1][0],
                                                      p*(1-t) + P[i + 1][1]*t)
                                                     for t in np.linspace(0, 1, 7)[:-1]]
            for sg_, q in nx:
                q = q.copy()
                if how != 'at':
                    d = at(np.c_[s*xs, np.full(len(xs), q[1]), np.full(len(xs), q[2])])
                    i_ = np.nonzero(d < 0)[0]
                if how != 'at' and not len(i_):
                    continue  # beside the body: nothing to shape there
                if how != 'at':
                    q[0] = s*xs[i_[-1] if how == 'out' else i_[0]]
                o.append((sg_, q))
        _RL.append((n, o, sg, am))
    return _RL

def tone(g, at=None, k=1.):
    """muscles, joints and hollows under the skin, laid over the soft clay as a shallow relief; rides on the bones like the legs"""
    if not TONE:
        return
    go = lambda seg, p: p if at is None else at[seg](p) if callable(at[seg]) else at[
        seg][:, :3]@p + at[seg][:, 3]
    for n, P, sg, am in places():
        P = np.array([go(seg, p) for seg, p in P])
        m = 3.*sg
        b = g.box(P.min(0) - m, P.max(0) + m)
        p = g.pts(b)
        if not p.size:
            continue
        d = np.full(p.shape[:3], 99., 'f4')
        for u, w in zip(P, P[1:]) if len(P) > 1 else [(P[0], P[0] + A(0, 0, 1e-3))]:
            v = (w - u).astype('f4')
            q = p - u.astype('f4')
            t = np.clip(q@v/max(v@v, 1e-9), 0, 1)
            d = np.minimum(d, ((q - t[..., None]*v)**2).sum(-1))
        g.D[b] -= (TONE*k*am*np.exp(-d/(2*sg*sg))).astype('f4')

def common(g):
    axial(g)
    limbs(g)
    soften(g)
    tone(g)

BUST = 'BUST' in os.environ  # head, neck and shoulders only, for quick looks

def grid(h=H):
    return Clay((-6.6, -27.6, 14.), (6.6, -6.5, 37.), h) if BUST else Clay(
        (-6.6, -27.6, -.3), (6.6, 37.4, 44.4), h)

def refine(v, f, sel):
    """split every edge between two chosen points; neighbours close the gap, so the mesh stays whole"""
    e = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    k = sel[e[:, 0]] & sel[e[:, 1]]
    code = e[:, 0].astype(np.int64)*len(v) + e[:, 1]
    u, ix = np.unique(code[k], return_inverse=True)
    mid = np.full(len(e), -1)
    mid[k] = len(v) + ix
    nv = np.vstack([v, (v[u // len(v)] + v[u % len(v)])/2])
    m = mid.reshape(3, -1).T
    c = (m >= 0).sum(1)
    o = [f[c == 0]]
    a = c == 3
    F, M = f[a], m[a]
    o += [
        np.c_[F[:, 0], M[:, 0], M[:, 2]], np.c_[F[:, 1], M[:, 1], M[:, 0]],
        np.c_[F[:, 2], M[:, 2], M[:, 1]], M
    ]
    for i in range(3):
        a = (c == 1) & (m[:, i] >= 0)
        F, M = f[a], m[a][:, i]
        p, q, r = F[:, i], F[:, (i+1) % 3], F[:, (i+2) % 3]
        o += [np.c_[p, M, r], np.c_[M, q, r]]
    return nv, np.vstack(o)

def onto(g, v, rounds=4):
    """slide points straight onto a finer clay, down its own slope; for points that already lie close to it"""
    v = v.astype(float).copy()
    at = lambda p: map_coordinates(g.D, ((p - g.lo)/g.h).T, order=1, mode='nearest')
    E = np.eye(3)*g.h
    for _ in range(rounds):
        d = at(v)
        G = np.stack([(at(v + e) - at(v - e))/(2*g.h) for e in E], 1)
        v -= (np.clip(d, -.06, .06)/np.maximum((G*G).sum(1), .09))[:, None]*G
    return v

NP, NN = A(0, -12.9, 26.6), A(
    0, -.55, .835)  # the seam: a plane square across the neck, under the jaw

def clip(v, f, side):
    """the part of a mesh on one side of the seam, cut clean along it"""
    v = v.astype(float).copy()
    s = np.where(v[:, 1] > -8, -9.*side, ((v-NP)@NN)*side) - .05
    near = np.abs(s) < .02
    v[near] -= s[near][:, None]*NN*side
    s[near] = 0
    p = s >= 0
    c = p[f].sum(1)
    n = len(v)
    o = [f[c == 3]]
    E = []

    def pt(i, j):
        E.append((i, j))
        return len(E) - 1

    def roll(F, q):
        r = q[F].argmax(1)
        return np.take_along_axis(F, (r[:, None] + np.arange(3)) % 3, 1)

    F1 = roll(f[c == 1], p)
    F2 = roll(f[c == 2], ~p)
    cr = np.vstack([F1[:, [0, 1]], F1[:, [0, 2]], F2[:, [2, 0]], F2[:, [1, 0]]])
    u, ix = np.unique(cr[:, 0].astype(np.int64)*n + cr[:, 1], return_inverse=True)
    a, b = u // n, u % n
    t = s[a]/(s[a] - s[b])
    nv = v[a] + (v[b] - v[a])*t[:, None]
    ids = np.where(near[a], a, n + np.arange(len(u)))[ix]
    e1, e2, e3, e4 = np.split(ids, np.cumsum([len(F1), len(F1), len(F2)]))
    o += [np.c_[F1[:, 0], e1, e2], np.c_[F2[:, 1], F2[:, 2], e3], np.c_[F2[:, 1], e3, e4]]
    f = np.vstack(o)
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    v = np.vstack([v, nv])
    use, inv = np.unique(f, return_inverse=True)
    return v[use], inv.reshape(-1, 3)

def border(v, f):
    """the open edge that lies along the seam, point after point"""
    n = int(f.max()) + 1
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]).astype(np.int64)
    b = e[~np.isin(e[:, 0]*n + e[:, 1], e[:, 1]*n + e[:, 0])]
    b = b[(np.abs((v[b] - NP)@NN) < .3).all(1) & (v[b][:, :, 1] < -8).all(1)]
    nx = dict(zip(b[:, 0].tolist(), b[:, 1].tolist()))
    o = [int(b[0, 0])]
    while nx[o[-1]] != o[0]:
        o.append(nx[o[-1]])
    assert len(o) == len(b), ('more than one open edge at the neck', len(o), len(b))
    return np.array(o)

def biggest(v, f):
    """only the skin itself: no loose crumbs, no walls of hidden hollows"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n, l = connected_components(
        coo_matrix((np.ones(len(f)*2), (np.r_[f[:, 0], f[:, 1]], np.r_[f[:, 1], f[:, 2]])),
                   shape=(len(v), )*2), directed=False)
    k = l == np.bincount(l).argmax()
    m = np.cumsum(k) - 1
    return v[k], m[f[k[f[:, 0]]]]

def sew(vh, fh, vb, fb):
    """head and body joined by a narrow band of triangles around the neck"""
    a, b = border(vh, fh), border(vb, fb) + len(vh)
    v = np.vstack([vh, vb])
    c = v[a].mean(0)
    e1 = A(1, 0, 0)
    e2 = np.cross(NN, e1)
    th = lambda i: np.arctan2((v[i] - c)@e2, (v[i] - c)@e1)

    def run(i):
        t = np.unwrap(th(i))
        i = i if t[-1] > t[0] else i[::-1]
        return i, np.unwrap(th(i))

    a, ta = run(a)
    b, tb = run(b)
    k = np.abs((tb - ta[0] + np.pi) % (2*np.pi) - np.pi).argmin()
    b = np.roll(b, -k)
    tb = np.unwrap(th(b))
    tb += 2*np.pi*np.round((ta[0] - tb[0])/(2*np.pi))
    a, b = np.r_[a, a[0]], np.r_[b, b[0]]
    ta, tb = np.r_[ta, ta[0] + 2*np.pi], np.r_[tb, tb[0] + 2*np.pi]
    T = []
    i = j = 0
    m, n = len(a) - 1, len(b) - 1
    while i < m or j < n:
        if j >= n or (i < m and ta[i + 1] <= tb[j + 1]):
            T.append((a[i + 1], a[i], b[j]))
            i += 1
        else:
            T.append((a[i], b[j], b[j + 1]))
            j += 1
    T = np.array(T)
    out = lambda v, f: ((normals(v, f)*(v - v.mean(0))).sum(1).mean() > 0)
    fh = fh if out(vh, fh) else fh[:, ::-1]
    fb = fb if out(vb, fb) else fb[:, ::-1]
    return v, np.vstack([fh, fb + len(vh), T])

FINE = float(os.environ.get('FINE', '.05'))

def clay_head():
    gh = Clay((-5.5, HEAD[1] - 10.9, HEAD[2] - 8.2), (5.5, -7.2, HEAD[2] + 5.8), FINE)
    common(gh)
    HF.add_head(gh)
    v, f = biggest(*gh.mesh())
    return clip(taubin(v, f, 2), f, 1)

def clay_face():
    """eyes, nose and mouth once more, at a quarter of a millimetre: lid edges need it"""
    gf = Clay((-3.8, HEAD[1] - 10.6, HEAD[2] - 5.9), (3.8, HEAD[1] - 4.0, HEAD[2] + 3.1),
              .027)
    HF.add_head(gf)
    return gf

def coarse(shrink=0.):
    g = grid()
    common(g)
    HF.add_head(g, fine=shrink < 0)
    v, f = g.mesh(shrink)
    return taubin(v, f, 5), f

def finish(v, f, head_, gf):
    def rim(q):  # distance from the edge of the eye opening, in head units
        o = np.full(len(q), 9.)
        for s in (1, -1):
            U, V_, c, n = HF.onball(q - A(s*HF.EX, HF.EF, HF.EU), s)
            o = np.minimum(
                o,
                np.where((c > 0) & (n > .8*HF.ER) & (n < HF.ER + 1.6),
                         np.minimum(HF.edge(U, V_, s), np.maximum(HF.tear(U, V_), 0)), 9.))
        return o

    v, f = sew(*head_, *clip(*biggest(v, f), -1))
    up_ = lambda: v[:, 2] > 21
    q = tohead(v)
    x = np.abs(q[:, 0])
    v, f = refine(v, f,
                  ((np.abs(rim(q)) < .16) | ((q[:, 1] > 6.9) & (x < .92) & (q[:, 2] > -.75) &
                                             (q[:, 2] < .85)) |
                   ((q[:, 1] > 5.8) & (x < 1.7) &
                    (np.abs(q[:, 2] - I(*HF.MOUTH.T)(np.clip(x, 0, 1.9))) < .16))) & up_())
    from scipy.sparse import coo_matrix
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    W = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(v), )*2).tocsr()
    W = W + W.T
    W.data[:] = 1
    dg = np.maximum(np.asarray(W.sum(1)).ravel(), 1)[:, None]
    v = v.astype(float)
    if gf is not None:
        hi = gf.lo + gf.h*(np.array(gf.D.shape) - 1)
        edge_ = np.minimum(v - gf.lo, hi - v).min(1)
        k = np.nonzero((edge_ > .15) & (tohead(v)[:, 1] > 3.3))[0]
        w = (sm((edge_[k] - .15)/.4)*sm((tohead(v[k])[:, 1] - 3.3)/.6))[:, None]
        for _ in range(2):
            u = onto(gf, v[k])
            v[k] = v[k]*(1-w) + u*w
            z = np.zeros(len(v))
            z[k] = .35*w[:, 0]
            v = v + z[:, None]*(
                (W@v)/dg - v)  # onto the finest clay, then even out the triangles
        u = onto(gf, v[k])
        v[k] = v[k]*(1-w) + u*w
    s = (v-NP)@NN
    w = ((1 - sm((np.abs(s) - .25)/.9))*(v[:, 1] < -8))[:, None]
    for _ in range(12):
        for a in (.5, -.53):
            v = v + a*w*((W@v)/dg - v)  # the seam
    q = tohead(v)
    w = (.55*sm((q[:, 1] + 2.6)/1.)*sm((1.9 - q[:, 1])/1.)*sm(
        (v[:, 2] - 25)/2.))[:, None]  # the nape: no step where head and neck meet
    for _ in range(40):
        v = v + w*((W@v)/dg - v)
    q = tohead(v)
    w = sm((q[:, 1] - 1.)/1.5)*sm(
        (np.minimum(np.linalg.norm(q - A(HF.EX, HF.EF, HF.EU), axis=1),
                    np.linalg.norm(q - A(-HF.EX, HF.EF, HF.EU), axis=1)) - 1.25)/
        .8)*(v[:, 2] > 21)
    sl = np.random.default_rng(5).normal(size=(24, 24, 24)).astype('f4')
    v = v + normals(
        v, f)*(.085*w*map_coordinates(sl,
                                      (q*.42 + 8.3).T, order=1, mode='grid-wrap'))[:, None]
    return v.astype('f4'), f

if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor as Pool
    with Pool(4) as P:  # four clays at the same time
        co, he, fa = P.submit(coarse), P.submit(clay_head), (P.submit(clay_face)
                                                             if FINE <= .05 else None)
        me = None if BUST else P.submit(coarse, -.22)
        v, f = co.result()
        hd = he.result()
        gf = fa.result() if fa else None
        print('clay', len(v), round(time.time() - t0, 1), 's')
        if me:
            mv, mf = me.result()
            np.savez_compressed(R + '/meat.npz', v=mv.astype('f4'), f=mf)
    v, f = finish(v, f, hd, gf)
    d = dict(v=v, f=f, eye=np.array(EYE), er=ER*HS)
    for s, k in ((1, 'L'), (-1, 'R')):
        d['ear' + k + 'v'], d['ear' + k + 'f'], d['ear' + k + 'i'] = ear(
            s, turned=HF.TURN[k])
    np.savez_compressed(R + '/skin.npz', **d)
    print('skin', len(v), len(f), round(time.time() - t0, 1), 's',
          v.min(0).round(1),
          v.max(0).round(1))
