"""hero.py: blender-one siamese.blend --python hero.py -- <out.png> <samples> <percent> [yaw]   BLINK=0..1 closes the lids.
The portrait: eye height, one big soft window high in front, a low fill, one gentle light from behind; nose, eyes and ears sharp together, only the wall is soft."""
import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy, math, numpy as np
from mathutils import Vector, Matrix
from layout import NECKLINE, PIVOT, TAIL, spline, turnshare
from palette import lin
from eyeplace import GAZE

R = os.path.dirname(os.path.abspath(__file__))
a = sys.argv[sys.argv.index('--') + 1:]
yaw = math.radians(float(a[3]) if len(a) > 3 else 24)
sc = bpy.context.scene
D = bpy.data
K = .1
env = lambda k, d: float(os.environ.get(k, d))
cp = bpy.context.preferences.addons['cycles'].preferences
cp.compute_device_type = 'METAL'
cp.get_devices()
[setattr(d, 'use', d.type == 'METAL') for d in cp.devices]
sc.cycles.device = 'GPU'
sc.cycles.samples = int(a[1])
sc.render.resolution_percentage = int(a[2])
Z = np.load(R + '/skin.npz')
S = np.load(R + '/strands.npz')
piv = np.array([0, -PIVOT])
NOD = -math.radians(env('NOD', 0))
TILT = math.radians(env('TILT', 0))
LOOK = math.radians(
    env('LOOK', 0)
)  # degrees: NOD the nose is lifted, TILT the head leans to one side, LOOK the eyes look past the lens, EARL and EARR an ear turns outward
_tl, _tu = spline(TAIL)
_tl = np.asarray(_tl)
_tu = np.asarray(_tu)/_tu[-1]
DROP = math.radians(env('DROP', 104))

def tail(P, per=1):
    """for the portrait the tail hangs down behind her instead of cutting through the picture; DROP = degrees"""
    if not DROP:
        return P
    r = P[::per]
    k = np.nonzero((r[:, 1] > 14.2) & (r[:, 2] > 16))[0]
    if not len(k):
        return P
    P = P.copy()
    d = ((r[k, None, 1:] - _tl[None, ::6])**2).sum(2) if len(k) < 20000 else None
    if d is None:
        d = np.concatenate(
            [((r[k[i:i + 20000], None, 1:] - _tl[None, ::6])**2).sum(2).astype('f4')
             for i in range(0, len(k), 20000)])
    j = d.argmin(1)*6
    u = np.asarray(_tu)[j]
    near = np.sqrt(d.min(1) + r[k, 0]**2) < 4.6
    w = np.clip((u-.02)/.40, 0, 1)
    w = w*w*(3 - 2*w)*near
    a = np.repeat(-DROP*w, per)
    ix = (k[:, None]*per + np.arange(per)).ravel()
    c, s = np.cos(a), np.sin(a)
    y0, z0 = _tl[int(len(_tl)*.10)]
    y, z = P[ix, 1] - y0, P[ix, 2] - z0
    P[ix, 1] = y0 + c*y - s*z
    P[ix, 2] = z0 + s*y + c*z
    return P

def turn(P, per=1):
    """the skin of the neck twists between the line withers to breast and the line nape to throat; everything in front of that is the stiff head. Every point of a hair moves with the same field as the skin below it: hairs that only turned with their root sank into the skin on the stretched side (73 to 91 of 100)"""
    P = tail(P, per)
    w = turnshare(P[:, 1], P[:, 2])
    c, s = np.cos(NOD*w), np.sin(NOD*w)
    y, z = P[:, 1] - NECKLINE[1][0], P[:, 2] - NECKLINE[1][1]
    Y, z = NECKLINE[1][0] + c*y - s*z, s*y + c*z
    c, s = np.cos(TILT*w), np.sin(TILT*w)
    X, Z_ = c*P[:, 0] + s*z, NECKLINE[1][
        1] - s*P[:, 0] + c*z  # first the nod, then the lean, then the turn
    g = yaw*w
    c, s = np.cos(g), np.sin(g)
    x, y = X - piv[0], Y - piv[1]
    return np.c_[piv[0] + c*x - s*y, piv[1] + s*x + c*y, Z_].astype('f4')

def earturn(P, q, per=1):
    """an ear turns round its own long axis; its foot stays where it is"""
    a = math.radians(env('EAR' + q, 0))
    if not a:
        return P
    k = 1 if q == 'L' else -1
    ev, T_ = Z[f'ear{q}v'].astype(float), Z[f'ear{q}i'][:, 0]
    b, t = ev[T_ < T_.min() + .04].mean(0), ev[T_ > T_.max() - .02].mean(0)
    ln = np.linalg.norm(t - b)
    ax_ = (t-b)/ln
    r = P[::per]
    h = np.clip(((r-b)@ax_)/ln, 0, 1)
    w = np.clip((h-.04)/.50, 0, 1)
    w = np.repeat(w*w*(3 - 2*w), per)
    g = -k*a*w
    d = P - b
    al = (d@ax_)[:, None]*ax_
    pe = d - al
    return (b + al + pe*np.cos(g)[:, None] +
            np.cross(ax_, pe)*np.sin(g)[:, None]).astype('f4')

def mv(o, P):
    o.data.vertices.foreach_set('co', (P*K).ravel())
    o.data.update()

def cv(o, P):
    o.data.attributes['position'].data.foreach_set('vector', (P*K).ravel())
    o.data.update_tag()

V, F = Z['v'], S['Fur']
BK = env('BLINK', 0)
if BK > 0:
    import blink
    V, F = blink.lids(V, V, BK), blink.lids(F, F[::6], BK, 6)
STEP = os.environ.get('STEP')
go = lambda P, per=1: P
EA = {q: Z[f'ear{q}v'].astype(float) for q in 'LR'}
HM = Matrix.Identity(4)
if STEP:  # a moment of the walk instead of standing still: STEP = the frame of gait.py
    import gait as G
    W_ = np.load(R + '/weights.npz')
    fr_ = float(STEP)
    w_ = {k: [W_[f'{k}|{c}'] for c in 'riwu'] for k in ('body', 'Fur')}
    from comb import Comb
    C_ = Comb(G, Z['v'], Z['f'], W_)
    V = G.move(V, *w_['body'], fr_)
    F = C_(F, fr_, V)
    go = lambda P, per=1: G.move(P, P[::per], np.full(
        (len(P) // per, 1), G.IX['head']), np.ones(
            (len(P) // per, 1), 'f4'), np.zeros(len(P) // per), fr_, per)
    T_ = G.pose(fr_)[0][1]
    HM = Matrix(((1, 0, 0, T_[4]*K), (0, T_[0], -T_[1], T_[2]*K), (0, T_[1], T_[0],
                                                                   T_[3]*K), (0, 0, 0, 1)))
mv(D.objects['Body'], turn(V))
cv(D.objects['Fur'], turn(F, 6))
cv(D.objects['Whiskers'], turn(go(S['Whiskers'], 8), 8))
for q in 'LR':
    mv(D.objects['Ear.' + q], turn(go(earturn(EA[q], q))))
    cv(D.objects['EarFur.' + q], turn(go(earturn(S['Ear' + q], q, 6), 6), 6))
bpy.context.view_layer.update()
M = Matrix.Translation((0, piv[1]*K, 0))@Matrix.Rotation(yaw, 4, 'Z')@Matrix.Translation(
    (0, -piv[1]*K, 0))@Matrix.Translation(
        (0, NECKLINE[1][0]*K, NECKLINE[1][1]*K))@Matrix.Rotation(
            TILT, 4, 'Y')@Matrix.Rotation(NOD, 4, 'X')@Matrix.Translation(
                (0, -NECKLINE[1][0]*K, -NECKLINE[1][1]*K))
DEEP = 'Eye.Principled BSDF:Emission Strength=.18,Eye.Hue/Saturation/Value:Saturation=1.15,' if os.environ.get(
    'ROOM',
    'dusk') == 'dusk' else ''  # before the dark wall the iris would look nearly white
for kv in filter(None, (DEEP + os.environ.get('NODES', '')).split(',')):
    mn, rest = kv.split('.', 1)
    nn, val = rest.split('=')
    nn, _, inp = nn.partition(':')
    q_ = D.materials[mn].node_tree.nodes[nn]
    (q_.inputs[inp] if inp else q_.outputs[0]).default_value = float(val)
eyes = [M@HM@D.objects['Eye.' + q].matrix_world for q in 'LR']
mid = (eyes[0].translation + eyes[1].translation)/2
az = yaw + math.radians(env('OFF', 9))
d = 13.
loc = Vector((mid.x + math.sin(az)*d, mid.y - math.cos(az)*d, mid.z + env('HIGH', .35)))
for s, q, m in (
    (1, 'L', eyes[0]), (-1, 'R', eyes[1])
):  # both eyes look into the lens; each pupil stands 22 degrees outward of that line, as measured on nine photographed eyes
    w = (m.to_3x3()@Vector((0, 0, 1))).normalized()
    to = Matrix.Rotation(math.radians(s*GAZE[0]) + LOOK, 3,
                         'Z')@(loc - m.translation).normalized()
    g = w.angle(to)
    r = Matrix.Rotation(min(g, math.radians(16)), 3,
                        w.cross(to)) if g > 1e-4 else Matrix.Identity(3)
    D.objects['Eye.' + q].matrix_world = Matrix.Translation(
        m.translation)@r.to_4x4()@Matrix.Translation(-m.translation)@m
f = Vector((-math.sin(az), math.cos(az), 0))
side = Vector((math.cos(az), math.sin(az), 0))
cam = D.objects['Cam']
at = mid + side*env('SIDE', .10) + f*.4 + Vector((0, 0, env('DOWN', -.42)))
cam.location = loc
cam.rotation_euler = (at - loc).to_track_quat('-Z', 'Y').to_euler()
cam.data.lens = env('LENS', 150)
cam.data.clip_end = 300
cam.data.dof.use_dof = True
cam.data.dof.focus_distance = (
    (eyes[0].translation + eyes[1].translation)/2 - loc).length - .12
cam.data.dof.aperture_fstop = env('STOP', 2.0)
sc.render.resolution_x, sc.render.resolution_y = map(
    int,
    os.environ.get('RES', '1600x1600').split('x'))
sc.render.film_transparent = False
D.objects['LightRig'].rotation_euler = (0, 0, az)
import studio

studio.on(os.environ.get('ROOM', 'dusk'))
for c, h in (('Coat', 0), ('Skin', 0), ('Flesh', 1), ('Bones', 1)):
    D.collections[c].hide_render = bool(h)
for o in D.collections['Skin'].objects:
    o.hide_render = False
if os.environ.get(
        'BOX'):  # only a part of the picture: left,top,right,bottom as shares of its size
    x0, y0, x1, y1 = map(float, os.environ['BOX'].split(','))
    r_ = sc.render
    r_.use_border = r_.use_crop_to_border = True
    r_.border_min_x, r_.border_max_x, r_.border_min_y, r_.border_max_y = x0, x1, 1 - y1, 1 - y0
D.objects['Body'].data.materials[0] = D.materials['Skin under coat']
sc.render.filepath = a[0]
import sharp

sharp.on(sc)
bpy.ops.render.render(write_still=True)
print('HERO', a[0])
