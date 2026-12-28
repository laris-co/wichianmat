"""age.py <age> [pose]: the same cat, younger -> kit-<age>.npz, in the form a pose file has.   ages: n0 (new born)  w2  w4  w8  m4
A kitten is not a small cat: every part of the body has its own size at every age. Each part gets the size measured on growing kittens, and the skin is then solved
as a whole: every little edge of it shall become as long as its own part asks for (least squares over all edges). So no joint is cut and nothing tears.
The colour is not painted: the pigment of a Siamese works only where the skin is cool, so heat.py tells where it comes first."""
import numpy as np, sys, os, json, time
import scipy.sparse as sp
from scipy.spatial import cKDTree as KD
from layout import *
from eyeplace import EX, EF, EU, ER
import blink

R = os.path.dirname(os.path.abspath(__file__)) + '/'
t0 = time.time()
A3 = lambda *p: np.array(p, float)
st = lambda x, a, b: (lambda t: t*t*(3 - 2*t))(np.clip((np.asarray(x, float) - a)/(b-a), 0, 1))
nrm = lambda v: v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
# Sizes against the grown cat. trunk: length of the back by week (Univ. La Plata, two theses) and weight of Siamese kittens (90 g, 404 g at 4 weeks, 881 g at 8);
# hind: length of the thigh bone by day on X-ray films of 15 kittens; head and ear: Tollin & Koka 2009; new born: museum measurements (tail 48, hind foot 27, ear 10 mm)
# baby: how round the skull and how short the muzzle; fold: the ear still hangs to the side, degrees; shut: lids; fluff, lift: how long the coat is for the size of the body and how much it stands up
# pig: how dark a point can be, how cool the skin must be for it (0 = 36.8 C, 1 = 26.5 C), how soft the border; back: how much of the fawn shade on the back; white: how pure the pale coat
AGES = dict(
    n0=dict(pose='lie', trunk=.29, fore=.23, hind=.19, girth=.26, paw=.27, head=.41, ear=.19, eye=.44, tail=.19, baby=1.0, fold=34, shut=1., fluff=1.0, lift=2, pig=(0, .9, .2), back=0, white=.85, nose=.0),
    w2=dict(pose='lie', trunk=.40, fore=.31, hind=.27, girth=.36, paw=.36, head=.51, ear=.36, eye=.565, tail=.28, baby=.90, fold=22, shut=0, fluff=1.15, lift=5, pig=(.42, .80, .28), back=0, white=.75, nose=.30),
    w4=dict(pose='sit', trunk=.48, fore=.42, hind=.37, girth=.45, paw=.47, head=.62, ear=.61, eye=.69, tail=.38, baby=.75, fold=8, shut=0, fluff=1.35, lift=9, pig=(.66, .55, .30), back=0, white=.60, nose=.60),
    w8=dict(pose='stand', trunk=.63, fore=.56, hind=.53, girth=.57, paw=.62, head=.76, ear=.82, eye=.83, tail=.54, baby=.52, fold=3, shut=0, fluff=1.32, lift=9, pig=(.90, .28, .24), back=.0, white=.45, nose=.92),
    m4=dict(pose='stand', trunk=.81, fore=.77, hind=.74, girth=.73, paw=.80, head=.90, ear=.95, eye=.93, tail=.78, baby=.22, fold=0, shut=0, fluff=1.15, lift=4, pig=(1., .10, .16), back=.35, white=.25, nose=1.))

def H0(q, b):
    """the shape of a kitten's head in the head units of the grown cat: the muzzle short and small, the skull domed, the jaw low and light"""
    x, f, u = q.T
    d = np.maximum(f - 4.2, 0)
    m = st(f, 4.4, 6.2)
    r = st(u, .7, 2.5)*(1 - st(f, 3.2, 5.4))
    j = st(-u, .5, 1.6)
    f1 = np.where(f > 4.2, 4.2 + d*(1 - .30*b*st(d, 0, 1.8)), f) + .16*b*r*st(f, 2., 4.)
    x1 = x*(1 - .12*b*m)*(1 + .07*b*r)*(1 - .07*b*j)
    u1 = -.35 + (u+.35)*(1 - .12*b*m)*(1 - .10*b*j) + .22*b*r
    return np.c_[x1, f1, u1]

def zones(a, root):
    """eyes and feet of the ears keep their own shape and only change size: (middle, new middle, size, from where to where the zone fades)"""
    o = []
    for s in (1, -1):
        c = A3(s*EX, EF, EU)
        o.append((c, H0(c[None], a['baby'])[0] + A3(0, 0, -.10*a['baby']), a['eye']/a['head'], 1.25*ER, 2.0*ER))
        c = root[s]
        k = a['fold']/50
        o.append((c, H0(c[None], a['baby'])[0] + A3(s*.10*k, -.05*k, -.38*k), a['ear']/a['head'], 1.80, 2.75))
    return o

def H(q, a, Zs):
    p = H0(q, a['baby'])
    w = [1 - st(np.linalg.norm(q - c, axis=1), r0, r1) for c, _, _, r0, r1 in Zs]
    n = np.maximum(1, sum(w))
    return p + sum((x/n)[:, None]*(c1 + k*(q-c) - p) for x, (c, c1, k, _, _) in zip(w, Zs))

def ear(q, t, s, a, Zs):
    """an ear: its foot goes with the skin, further up it hangs to the side as long as the kitten is very small"""
    c, c1, k, _, _ = Zs[1 if s > 0 else 3]
    q = c + (q-c)*(1 - .42*(a['fold']/34 if a['fold'] > 10 else 0)*st(t, .25, 1.))[:, None]
    g = np.radians(a['fold'])*st(t, .0, .40)*s
    d = q - c
    x, u = d[:, 0]*np.cos(g) + d[:, 2]*np.sin(g), -d[:, 0]*np.sin(g) + d[:, 2]*np.cos(g)
    return c1 + k*np.c_[x, d[:, 1], u]

def normals(v, f):
    c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    return nrm(np.stack([np.bincount(f.ravel(), np.repeat(c[:, j], 3), len(v)) for j in range(3)], 1) + 1e-12)

def turn(x, n0, n1):
    """x (m,k,3) turned the way the normal n0 turned to n1"""
    c = np.cross(n0, n1)[:, None]
    k = 1/(1 + np.clip((n0*n1).sum(1), -.9, 1))[:, None, None]
    cx = np.cross(np.broadcast_to(c, x.shape), x)
    return x + cx + np.cross(np.broadcast_to(c, x.shape), cx)*k

def about(x, ax, g):
    """x (m,k,3) turned round the axis ax (m,3) by g (m,)"""
    ax = np.broadcast_to(ax[:, None], x.shape)
    c, s = np.cos(g)[:, None, None], np.sin(g)[:, None, None]
    return x*c + np.cross(ax, x)*s + ax*(ax*x).sum(2, keepdims=True)*(1-c)

def cool(T):
    return np.clip((36.8-T)/10.3, 0, 1.1)

def grow(age, pose=None, a=None, verbose=True):
    a = dict(AGES[age] if a is None else a)
    pose = pose or a['pose']
    say = lambda *x: verbose and print(*x, round(time.time() - t0, 1), 's')
    Z = np.load(R + 'skin.npz')
    S = np.load(R + 'strands.npz')
    W = np.load(R + 'weights.npz')
    P = np.load(R + pose + '.npz') if pose != 'stand' else None
    pt = np.load(R + 'skin-paint.npz')
    T = np.load(R + 'heat.npz')
    v, f = Z['v'].astype(float), Z['f']
    N = len(v)
    M = np.eye(4)[:3] if P is None else P['headM']
    if P is None:
        X0, F0, src, tuck = v, f, np.arange(N), None
        fur, whisk = S['Fur'], S['Whiskers']
        at = {k: S['Fur|' + k] for k in ('pt', 'bk', 'rnd', 'rad')}
        es = {q: Z[f'ear{q}v'].astype(float) for q in 'LR'}
        ef = {q: S['Ear' + q] for q in 'LR'}
    else:
        tuck = P['tucked']
        pv = P['pv'].astype(float)
        X0 = np.vstack([P['v'].astype(float), pv])
        F0 = np.vstack([f[~tuck[f].all(1)], P['pf'] + N])
        src = np.r_[np.arange(N), KD(P['pressed']).query(pv, workers=-1)[1]]
        fur, whisk = P['Fur'], P['Whiskers']
        at = {k: P['Fur|' + k] for k in ('pt', 'bk', 'rnd', 'rad')}
        es = {q: P[f'ear{q}v'].astype(float) for q in 'LR'}
        ef = {q: P['Ear' + q] for q in 'LR'}
    names = ['body', 'head'] + [p + s for s in 'LR' for p in ('scap', 'hum', 'rad', 'hand', 'toesf', 'fem', 'tib', 'foot', 'toesh')]
    ids, w, u = W['body|i'][src], W['body|w'][src].astype(float), W['body|u'][src]
    # ---- the size every place asks for: s along and across; on the long bones the length differs from the girth
    tw = st(u, .015, .12)
    seg = np.zeros((len(src), len(names)))
    np.put_along_axis(seg, ids, w, 1)
    seg /= seg.sum(1, keepdims=True)
    iso = dict(head=a['head'], scap=(a['trunk'] + a['girth'])/2, hand=a['paw'], toesf=a['paw'], toesh=a['paw'], foot=a['paw'])
    tr, gi = a['trunk'], a['girth']
    long_ = dict(hum=(a['fore'], (tr+gi)/2), rad=(a['fore'], gi), fem=(a['hind'], (tr+gi)/2), tib=(a['hind'], gi), foot=((a['hind'] + a['paw'])/2, a['paw']))
    B = np.load(R + 'adult-bones.npz')
    bone = dict(hum='Humerus', rad='Radius', fem='Femur', tib='Tibia', foot='Metatarsal.03')
    G9 = np.zeros((len(src), 3, 3))
    size = np.zeros(len(src))
    for i, n in enumerate(names):
        k = n[:-1] if n[-1] in 'LR' and n not in ('body', 'head') else n
        c = seg[:, i]
        if n == 'body':
            g = tr*(1-tw) + a['tail']*tw
            G9 += (c*g)[:, None, None]*np.eye(3)
            size += c*g
        elif k in long_:
            l, g = long_[k]
            t = nrm(np.subtract(*J[n[-1]][k][::-1]))
            if P is not None:
                nm = bone[k] + '.' + n[-1]
                nm = nm if nm + '|v' in B.files else next(x[:-2] for x in B.files if x.startswith(bone[k][:9]) and x.endswith(n[-1] + '|v'))
                b0, b1 = B[nm + '|v'].astype(float), P['b|' + nm].astype(float)
                x, _, y = np.linalg.svd((b0 - b0.mean(0)).T@(b1 - b1.mean(0)))
                t = (y.T@np.diag([1, 1, np.sign(np.linalg.det(y.T@x.T))])@x.T)@t
            G9 += c[:, None, None]*(g*np.eye(3) + (l-g)*np.outer(t, t))
            size += c*(l + 2*g)/3
        else:
            G9 += (c*iso[k])[:, None, None]*np.eye(3)
            size += c*iso[k]
    hw = st(seg[:, 1], .25, .90)
    # ---- the head: taken back to the standing cat, given the shape and size of its age, put back
    back = lambda p: tohead((p - M[:, 3])@M[:, :3])
    put = lambda q: head(*(q*a['head']).T)@M[:, :3].T + M[:, 3]
    root = {}
    for s, q in ((1, 'L'), (-1, 'R')):
        t_ = Z[f'ear{q}i'][:, 0]
        root[s] = tohead(Z[f'ear{q}v'][t_ < .08].astype(float)).mean(0)
    Zs = zones(a, root)
    say(age, pose, 'feet of the ears', root[1].round(2))
    core = np.nonzero(hw > 0)[0]
    Xr = X0.copy()                                   # the lids closed, if they are still shut
    if a['shut'] > 0:
        k = np.nonzero(seg[:, 1] > .8)[0]
        p = (X0[k] - M[:, 3])@M[:, :3]
        Xr[k] = blink.lids(p, p, a['shut'])@M[:, :3].T + M[:, 3]
    Hp = np.zeros_like(X0)
    Hp[core] = put(H(back(Xr[core]), a, Zs))
    # ---- solve
    e = np.sort(np.vstack([F0[:, [0, 1]], F0[:, [1, 2]], F0[:, [2, 0]]]), 1)
    e = np.unique(e[:, 0].astype(np.int64)*len(X0) + e[:, 1])
    e = np.c_[e // len(X0), e % len(X0)]
    if P is not None:                                # the new skin of the pose lies under the old one at the seams: tie them
        used = np.zeros(len(X0), bool)
        used[F0.ravel()] = True
        a_, b_ = np.nonzero(used[:N])[0], N + np.nonzero(used[N:])[0]
        d, i = KD(X0[a_]).query(X0[b_], workers=-1)
        same = (seg[a_[i]]*seg[b_]).sum(1) > .25
        k = (d < .32) & same
        e = np.vstack([e, np.c_[a_[i[k]], b_[k]]])
    used = np.unique(e)
    re = np.full(len(X0), -1)
    re[used] = np.arange(len(used))
    i, j = e.T
    E = Xr[j] - Xr[i]
    h = .5*(hw[i] + hw[j])[:, None]
    tgt = (1-h)*np.einsum('nab,nb->na', .5*(G9[i] + G9[j]), E) + h*(Hp[j] - Hp[i])
    m, n = len(e), len(used)
    D = sp.csr_matrix((np.r_[-np.ones(m), np.ones(m)], (np.r_[np.arange(m), np.arange(m)], np.r_[re[i], re[j]])), (m, n))
    L = (D.T@D).tocsr()
    b = D.T@tgt
    z = X0[used, 2]
    fl = 4*(1 - st(z, .05, .40))                     # what touches the floor stays on it
    aim = Xr[used]*size[used, None]
    eps = 1e-6
    import pyamg
    x = np.zeros((n, 3))
    x0 = aim.copy()
    for ax in range(3):
        d = np.full(n, eps) + (fl if ax == 2 else 0)
        Q = (L + sp.diags(d)).tocsr()
        if ax in (0, 2):
            ml = pyamg.smoothed_aggregation_solver(Q, B=np.ones((n, 1)), symmetry='symmetric')
        res = []
        x[:, ax] = ml.solve(b[:, ax] + d*aim[:, ax], x0=x0[:, ax], tol=1e-7, accel='cg', maxiter=200, residuals=res)
    V = Xr*size[:, None]
    V[used] = x
    lost = np.setdiff1d(np.arange(len(X0)), used)
    if len(lost):
        V[lost] = V[used[KD(X0[used]).query(X0[lost], workers=-1)[1]]]
    V[:, 2] -= np.percentile(V[used, 2], .05)
    if a['baby'] > .4:
        q = back(Xr[used])
        near = lambda i, r0, r1: 1 - st(np.linalg.norm(q - Zs[i][0], axis=1), r0, r1)
        eyes_, ears_ = near(0, 1.15*ER, 2.6*ER) + near(2, 1.15*ER, 2.6*ER), near(1, 1.5, 2.6) + near(3, 1.5, 2.6)
        core_ = near(0, 1.0*ER, 1.22*ER) + near(2, 1.0*ER, 1.22*ER)
        H_ = hw[used]
        sm = np.maximum.reduce([st(H_, 0, .1)*(1 - st(H_, .90, 1.)), .8*st(H_, .5, 1)*st(q[:, 2], 1.0, 2.0)*(1 - np.clip(ears_, 0, 1)),
                                .30*st(H_, .5, 1)*np.clip(eyes_, 0, 1)*(1 - np.clip(core_, 0, 1))])
        d = 1/(1e-5 + sm)
        ed = np.linalg.norm(V[used][re[j]] - V[used][re[i]], axis=1)
        t_ = (.11*a['head']/.5/np.median(ed))**2          # folds narrower than about a millimetre and a half (times the size) go
        Q = (sp.diags(d) + t_*(D.T@D)).tocsr()
        ms = pyamg.smoothed_aggregation_solver(Q, B=np.ones((n, 1)), symmetry='symmetric')
        V[used] = np.stack([ms.solve(d*V[used][:, ax], x0=V[used][:, ax], tol=1e-7, accel='cg', maxiter=100) for ax in range(3)], 1)
        say('folds smoothed')
    off = (V - Hp)[(hw > .995) & (re >= 0)]
    say('solved', n, 'points, rounds', len(res), '| the head sits still to', off.std(0).round(3), 'cm')
    off = off.mean(0)
    # ---- the hair
    n0, n1 = normals(Xr, F0), normals(V, F0)
    face = st(seg[:, 1], .3, .9)
    size = size*(1-face) + a['head']*face
    long_h = size*a['fluff']*(1 - .16*face*(a['fluff'] > 1.1))
    far = KD(X0[used])
    H6 = fur.reshape(-1, 6, 3)
    O = np.empty_like(H6)
    rg = np.random.default_rng(11)
    kk = np.empty(len(H6), int)
    lf = np.radians(a['lift'])
    for s0 in range(0, len(H6), 400000):
        s = slice(s0, s0 + 400000)
        X = H6[s].astype(float)
        r = X[:, 0]
        k = used[far.query(r, workers=-1)[1]]
        kk[s] = k
        if a['shut'] > 0:
            g = np.nonzero(seg[k, 1] > .85)[0]
            p = ((X[g].reshape(-1, 3) - M[:, 3])@M[:, :3])
            X[g] = (blink.lids(p, p[::6], a['shut'], 6)@M[:, :3].T + M[:, 3]).reshape(-1, 6, 3)
            r = X[:, 0]
        r1 = V[k] + np.einsum('nab,nb->na', G9[k]*(1 - face[k])[:, None, None] + np.eye(3)*(face[k]*a['head'])[:, None, None], r - Xr[k])
        q = turn(X - r[:, None], n0[k], n1[k])*long_h[k][:, None, None]
        dr = nrm(q[:, 3])
        ax = np.cross(dr, n1[k])
        si = np.linalg.norm(ax, axis=1)
        up = (lf*rg.uniform(.3, 1.7, len(k)) + lf*.35*rg.normal(size=len(k)))*st(si, .05, .5)*(1 - .75*face[k])
        q = about(q, nrm(ax), up)
        q = about(q, n1[k], lf*.8*rg.normal(size=len(k))*(1 - .5*face[k]))
        O[s] = r1[:, None] + q
    say('hairs', len(H6))
    # ---- the colour: cool places first
    I_, c0, soft = a['pig']
    dark = lambda T_: I_*st(cool(T_), c0 - soft, c0 + soft)
    Tv = T['T'][src]
    nz = np.random.default_rng(5)
    mv = dark(Tv)
    out = dict(headM=np.c_[M[:, :3], M[:, 3]])
    out['Fur'] = O.reshape(-1, 3).astype('f4')
    out['Fur|pt'] = (at['pt']*np.clip(dark(Tv[kk] + .7*nz.normal(size=len(kk))), 0, 1)).astype('f4')
    bk = at['bk']
    out['Fur|bk'] = np.clip(np.where(bk > 0, bk*a['back'], bk) - a['white']*(1 - np.clip(out['Fur|pt']*2, 0, 1)), -1, 1).astype('f4')
    out['Fur|rnd'] = at['rnd']
    out['Fur|rad'] = (at['rad']*(.42 + .58*size[kk])).astype('f4')
    out['v'] = V[:N].astype('f4')
    P_ = pt['P'].astype(float)
    out['sP'], out['sN'] = (P_*mv[:N]).astype('f4'), pt['nose'].astype('f4')
    if P is not None:
        out.update(pv=V[N:].astype('f4'), pf=P['pf'], pP=(P['pP']*mv[N:]).astype('f4'), tucked=tuck)
    # ---- ears, whiskers, eyes go with the head
    for s, q in ((1, 'L'), (-1, 'R')):
        t_ = Z[f'ear{q}i'][:, 0]
        ev = put(ear(back(es[q]), t_, s, a, Zs)) + off
        fr = ef[q].reshape(-1, 6, 3).astype(float)
        k = KD(es[q]).query(fr[:, 0], workers=-1)[1]
        fp = put(ear(back(fr.reshape(-1, 3)), np.repeat(t_[k], 6), s, a, Zs)) + off
        fp = fp.reshape(-1, 6, 3)
        fp = fp[:, :1] + (fp - fp[:, :1])*min(1.25, a['fluff'])
        out[f'ear{q}v'], out['Ear' + q] = ev.astype('f4'), fp.reshape(-1, 3).astype('f4')
        md = dark(T['ear' + q])
        out[f'Ear{q}|pt'] = (S[f'Ear{q}|pt']*np.clip(dark(T['ear' + q][k] + .5*nz.normal(size=len(k))), 0, 1)).astype('f4')
        out[f'Ear{q}|bk'] = np.full(len(k), -a['white'], 'f4')
        out[f'earD{q}'] = md.astype('f4')
    wk = whisk.reshape(-1, 8, 3).astype(float)
    k = used[far.query(wk[:, 0], workers=-1)[1]]
    out['Whiskers'] = (V[k][:, None] + (wk - X0[k][:, None])*a['head']*.86).reshape(-1, 3).astype('f4')
    ey = put(np.stack([Zs[0][1], Zs[2][1]])) + off
    out['eye'], out['eyeS'] = ey, np.array(a['eye'])
    out['back'], out['age'] = np.array(a['back']), np.array(age)
    say('back %.1f cm high, head %.1f cm wide with skin' % (V[used][(seg[used, 0] > .8) & (tw[used] < .1), 2].max(), np.ptp(V[used][hw[used] > .99, 0]) if pose != 'curl' else 0))
    return out

if __name__ == '__main__':
    g = sys.argv[1]
    o = grow(g, sys.argv[2] if len(sys.argv) > 2 else None)
    np.savez(R + f'kit-{g}.npz', **o)
    print('saved', f'kit-{g}.npz', round(time.time() - t0, 1), 's')
