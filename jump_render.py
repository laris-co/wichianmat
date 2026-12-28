"""jump_render.py: walk_render.py for the jump, a wider view
GAIT=jump WIN=$PWD/weights-gallop.npz blender-one siamese.blend --python jump_render.py -- <outdir> <samples> <percent> <view> <layers,comma> <first> <last> <step>
Moves skin, hair, muscles and bones of each frame with gait.py and renders it. Layers: coat flesh acoat abones"""
import bpy, sys, os, math, time, json, numpy as np
from mathutils import Vector, Matrix

R = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, R)
import importlib

G = importlib.import_module(os.environ.get('GAIT', 'gait'))
from layout import TAIL, spline, head, turnshare, PIVOT

a = sys.argv[sys.argv.index('--') + 1:]
out, sam, pc, vw, ls, i0, i1, st = a[0], int(a[1]), int(
    a[2]), a[3], a[4].split(','), *map(int, a[5:8])
LOOK = len(a) > 8 and a[8] == 'look'
sc = bpy.context.scene
D = bpy.data
K = .1
os.makedirs(out, exist_ok=True)
cp = bpy.context.preferences.addons['cycles'].preferences
cp.compute_device_type = 'METAL'
cp.get_devices()
[setattr(d, 'use', d.type == 'METAL') for d in cp.devices]
sc.cycles.device = 'GPU'
sc.cycles.samples = sam
sc.render.resolution_percentage = pc
sc.render.use_persistent_data = False
sc.render.image_settings.color_mode = 'RGBA'
import studio

studio.on()
W = np.load(os.environ.get('WIN', R + '/weights.npz'))
w = {k: {q: W[f'{k}|{q}'] for q in 'iwur'} for k in ('body', 'Fur', 'Fibres', 'Flesh')}
S = np.load(R + '/strands.npz')
Z = np.load(R + '/skin.npz')
F = np.load(R + '/flesh.npz')
B = np.load(R + '/adult-bones.npz')
sg = json.load(open(R + '/bone-seg.json'))
tl, _ = spline(TAIL)

def tail(P):
    d = ((P[:, None, 1:] - tl[None, ::8])**2).sum(2)
    i = d.argmin(1)
    return np.where((P[:, 1] > 14.8) & (np.sqrt(d.min(1)) < 2.6), i/(d.shape[1] - 1.), 0.)

one = lambda P, r, s, f, per: G.move(P, r, np.full(
    (len(r), 1), G.IX[s]), np.ones((len(r), 1), 'f4'), np.zeros(len(r)), f, per)
YAW = 0.

def turn(P, per=1):
    """head and neck turn toward the camera, the shoulders stay"""
    if not YAW:
        return P
    g = YAW*turnshare(P[:, 1], P[:, 2])
    c, s = np.cos(g), np.sin(g)
    x, y = P[:, 0], P[:, 1] + PIVOT
    return np.c_[c*x - s*y, -PIVOT + s*x + c*y, P[:, 2]]

def mv(o, P):
    o.data.vertices.foreach_set('co', (P*K).astype('f4').ravel())
    o.data.update()

def cv(o, P):
    at = o.data.attributes['position']
    at.data.foreach_set('vector', (P*K).astype('f4').ravel())
    o.data.update_tag()

bt = {n: tail(B[n + '|v']) for n in sg if sg[n] == 'body'}
E0 = {s: D.objects['Eye.' + s].matrix_world.copy() for s in 'LR'}
from blink import lids
from comb import Comb

COMB = Comb(G, Z['v'], Z['f'],
            W)  # the hairs keep their angle to the skin where a joint bends
BL = len(a) > 9 and a[9] == 'blink'

def frame(f):
    global YAW
    g = (f - G.PERIOD*2)/G.PERIOD
    bk = 0. if not BL else float(np.interp(g, [.08, .34, .50, .90], [0, 1, 1, 0]))
    bk = bk*bk*(3 - 2*bk)  # a slow blink inside one stride
    k = np.clip((f - G.PERIOD - 2)/20, 0, 1)
    YAW = math.radians(32)*k*k*(3 - 2*k) if LOOK else 0.
    q = w['body']
    V_ = G.move(lids(Z['v'], q['r'], bk), q['r'], q['i'], q['w'], q['u'], f)
    mv(D.objects['Body'], turn(V_))
    q = w['Fur']
    cv(D.objects['Fur'], turn(COMB(lids(S['Fur'], q['r'], bk, 6), f, V_), 6))
    for s in 'LR':
        mv(D.objects['Ear.' + s], turn(one(Z[f'ear{s}v'], Z[f'ear{s}v'], 'head', f, 1)))
        P = S['Ear' + s]
        cv(D.objects['EarFur.' + s], turn(one(P, P[::6], 'head', f, 6), 6))
    P = S['Whiskers']
    cv(D.objects['Whiskers'], turn(one(P, P[::8], 'head', f, 8), 8))
    T = G.pose(f)[0][1]
    M = Matrix(((1, 0, 0, T[4]*K), (0, T[0], -T[1], T[2]*K), (0, T[1], T[0], T[3]*K),
                (0, 0, 0, 1)))
    M = Matrix.Translation(
        (0, -PIVOT*K, 0))@Matrix.Rotation(YAW, 4, 'Z')@Matrix.Translation((0, PIVOT*K, 0))@M
    for s in 'LR':
        D.objects['Eye.' + s].matrix_world = M@E0[s]
    q = w['Flesh']
    mv(D.objects['Flesh'], G.move(F['v'], q['r'], q['i'], q['w'], q['u'], f))
    q = w['Fibres']
    cv(D.objects['Fibres'], G.move(S['Fibres'], q['r'], q['i'], q['w'], q['u'], f, 6))
    for n, s in sg.items():
        P = B[n + '|v']
        mv(
            D.objects[n],
            G.move(P, P, np.full((len(P), 1), G.IX[s]), np.ones((len(P), 1), 'f4'),
                   bt.get(n, np.zeros(len(P))), f))

# floor marks 10 cm apart move back with the planted paws, so the eye can check them
m = D.materials.new('Mark')
m.use_nodes = True
m.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (.42, .27, .25, 1)
m.node_tree.nodes['Principled BSDF'].inputs['Roughness'].default_value = .9
marks = []
for i in range(-14, 15):
    bpy.ops.mesh.primitive_plane_add(size=1)
    o = bpy.context.object
    o.scale = (1.5, .045, 1)
    o.name = f'Mark{i}'
    o.data.materials.append(m)
    marks.append((o, i))
    [c.objects.unlink(o) for c in list(o.users_collection)]
    D.collections['Studio'].objects.link(o)
cam = D.objects['Cam']
sc.camera = cam
az, h, dist, lens, at, wd, hh = dict(
    side=(90, 2.6, 17, 75, (0, .10, 1.98), 1600, 1100),
    jump=(90, 3.5, 24.5, 75, (0, .10, 3.05), 1600, 1100),
    quarter=(38, 3.1, 15, 78, (0, -.05, 1.9), 1600, 1100))[vw]
az = math.radians(az)
at = Vector(at)
cam.location = (math.sin(az)*dist, -math.cos(az)*dist, h)
cam.rotation_euler = (at - cam.location).to_track_quat('-Z', 'Y').to_euler()
cam.data.lens = lens
cam.data.clip_end = 200
sc.render.resolution_x, sc.render.resolution_y = wd, hh
D.objects['LightRig'].rotation_euler = (0, 0, az)
for c in ('Flesh', 'Bones'):
    D.collections[c].hide_viewport = False
for f in range(i0, i1, st):
    t = time.time()
    frame(f)
    for o, i in marks:
        y = i*10 + ((getattr(G, 'STRIDE', 0.)*f/G.PERIOD) % 10)
        o.location = (0, y*K, .004)
        o.hide_viewport = False
    for ly in ls:
        show = dict(coat=('Coat', 'Skin'), flesh=('Flesh', 'Skin'), acoat=('Coat', 'Skin'),
                    abones=('Bones', 'Skin'))[ly]
        for c in ('Coat', 'Skin', 'Flesh', 'Bones'):
            D.collections[c].hide_render = c not in show
        [
            setattr(n.outputs[0], 'default_value', float(ly == 'abones'))
            for n in [D.materials['Eye'].node_tree.nodes.get('White')] if n
        ]
        for o in D.collections['Skin'].objects:
            o.hide_render = ly in ('flesh', 'abones') and not o.name.startswith('Eye')
        al = ly[0] == 'a'
        sc.render.film_transparent = al
        D.objects['Sweep'].hide_render = al
        [setattr(o, 'hide_render', al) for o, _ in marks]
        D.objects['Body'].data.materials[0] = D.materials['Skin under coat']
        sc.render.filepath = f'{out}/{ly}-{f:02}.png'
        bpy.ops.render.render(write_still=True)
    print('FRAME', f, round(time.time() - t, 1), 's', flush=True)
