"""sit_render.py: blender-one siamese.blend --python sit_render.py -- <prefix> <samples> <percent> layer:view[:kind] ..."""
import bpy, sys, os, math, time, numpy as np
from mathutils import Vector, Matrix

R = os.path.dirname(os.path.abspath(__file__))
a = sys.argv[sys.argv.index('--') + 1:]
sc = bpy.context.scene
D = bpy.data
K = .1
cp = bpy.context.preferences.addons['cycles'].preferences
cp.compute_device_type = 'METAL'
cp.get_devices()
[setattr(d, 'use', d.type == 'METAL') for d in cp.devices]
sc.cycles.device = 'GPU'
sc.cycles.samples = int(a[1])
sc.render.resolution_percentage = int(a[2])
sc.render.image_settings.color_mode = 'RGBA'
PZ = os.environ.get('POSE', 'sit')
LIE = PZ != 'sit'
Z = np.load(f'{R}/{PZ}.npz')
mv = lambda o, P: (o.data.vertices.foreach_set('co',
                                               (P*K).astype('f4').ravel()), o.data.update())
cv = lambda o, P: (o.data.attributes['position'].data.foreach_set(
    'vector', (P*K).astype('f4').ravel()), o.data.update_tag())
mv(D.objects['Body'], Z['v'])
cv(D.objects['Fur'], Z['Fur'])
FA = D.objects['Fur'].data.attributes
[
    FA[k].data.foreach_set('value', Z['Fur|' + k].astype('f4')) for k in ('pt', 'bk', 'rnd')
    if 'Fur|' + k in Z.files
]
HR = float(os.environ.get('HAIR', '.0016'))
t_ = np.linspace(0, 1, 6)
'Fur|rad' in Z.files and FA['radius'].data.foreach_set(
    'value',
    np.outer(Z['Fur|rad'], (HR*(1 - t_**2.2) + .0004*t_**2.2)*K).astype('f4').ravel())
cv(D.objects['Whiskers'], Z['Whiskers'])
h = Z['headM']
M = Matrix([[*map(float, h[i, :3]), float(h[i, 3])*K] for i in range(3)] + [[0, 0, 0, 1]])
for q in 'LR':
    mv(D.objects['Ear.' + q], Z[f'ear{q}v'])
    cv(D.objects['EarFur.' + q], Z['Ear' + q])
    D.objects['Eye.' + q].matrix_world = M@D.objects['Eye.' + q].matrix_world@Matrix.Scale(
        .93 if PZ in ('sleep', 'curl') else 1,
        4)  # asleep: the ball sits a little behind the closed lids
[mv(D.objects[k[2:]], Z[k]) for k in Z.files if k.startswith('b|')]

def fresh(nm, P, f, mat, **at):
    m = len(f)
    me = D.meshes.new(nm)
    me.vertices.add(len(P))
    me.vertices.foreach_set('co', (P*K).astype('f4').ravel())
    me.loops.add(m*3)
    me.loops.foreach_set('vertex_index', f.astype('i4').ravel())
    me.polygons.add(m)
    me.polygons.foreach_set('loop_start', np.arange(0, m*3, 3, dtype='i4'))
    me.update(calc_edges=True)
    me.polygons.foreach_set('use_smooth', [True]*m)
    for n_, x in at.items():
        me.attributes.new(n_, 'FLOAT', 'POINT').data.foreach_set('value', x.astype('f4'))
    me.materials.append(mat)
    return me

if 'pv' in Z.files and len(Z['pv']):  # trunk and legs have a new skin
    B = D.objects['Body']
    me = B.data
    mat = me.materials[0]
    D.collections['Skin'].objects.link(
        D.objects.new(
            'Patch',
            fresh('Patch', Z['pv'], Z['pf'], mat, pt=Z['pP'], nose=Z['pP']*0,
                  rim=Z['pP']*0)))
    if 'tucked' in Z.files:  # the old skin that was replaced is left out: folded away inside, it would poke through here and there
        f = np.empty(len(me.loops), 'i4')
        me.loops.foreach_get('vertex_index', f)
        f = f.reshape(-1, 3)
        at = {}
        for n_ in ('pt', 'nose', 'rim'):
            x = np.empty(len(me.vertices), 'f4')
            me.attributes[n_].data.foreach_get('value', x)
            at[n_] = x
        B.data = fresh('BodyKept', Z['v'], f[~Z['tucked'][f].all(1)], mat, **at)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from palette import KIND, NAMES
import studio

studio.on()
lin = lambda h: tuple(((int(h[i:i + 2], 16)/255 + .055)/1.055)**2.4 for i in (1, 3, 5))
V = dict(side=(90, 2.4, 17, 100, (0, .10, 2.0), 1300, 1500),
         quarter=(38, 3.0, 15, 104, (0, 0, 2.0), 1300, 1500),
         front=(6, 2.9, 15, 85, (0, 0, 2.12), 1100, 1500))
if LIE:
    V = dict(side=(90, 1.9, 17, 92, (0, .05, 1.25), 1700, 1000),
             quarter=(38, 2.6, 15, 92, (0, 0, 1.15), 1700, 1150),
             front=(6, 2.2, 15, 92, (0, 0, 1.2), 1200, 1100))
if PZ == 'curl':
    V = dict(front=(5, 6.6, 15, 112, (.05, .1, .5), 1700, 1200),
             quarter=(-32, 5.6, 15, 112, (.05, .1, .5), 1700, 1200),
             side=(48, 5.2, 15, 112, (.05, .1, .5), 1700, 1200),
             top=(0, 14.8, 2.2, 100, (.05, .1, .4), 1500, 1500))
for s in a[3:]:
    ly, vw, *k = s.split(':')
    k = k[0] if k else 'seal'
    t = time.time()
    if vw.startswith('az'):
        V[vw] = (float(
            vw[2:]), 2.7, 15, 100, (0, .05, 2.0), 1200, 1400)  # one step of a full turn
    for i, nm in enumerate(NAMES):
        D.node_groups['Kind'].nodes[nm].outputs[0].default_value = (*lin(KIND[k][i]), 1)
    show = dict(coat=('Coat', 'Skin'), acoat=('Coat', 'Skin'), abones=('Bones', 'Skin'))[ly]
    for c in ('Coat', 'Skin', 'Flesh', 'Bones'):
        D.collections[c].hide_render = c not in show
        D.collections[c].hide_viewport = False
    for o in D.collections['Skin'].objects:
        o.hide_render = ly == 'abones' and not o.name.startswith('Eye')
    [
        setattr(n.outputs[0], 'default_value', float(ly == 'abones'))
        for n in [D.materials['Eye'].node_tree.nodes.get('White')] if n
    ]
    al = ly[0] == 'a'
    sc.render.film_transparent = al
    D.objects['Sweep'].hide_render = al
    az, hh, dist, lens, at, w, ht = V[vw]
    az = math.radians(az)
    at = Vector(at)
    cam = D.objects['Cam']
    cam.location = (math.sin(az)*dist, -math.cos(az)*dist, hh)
    cam.rotation_euler = (at - cam.location).to_track_quat('-Z', 'Y').to_euler()
    cam.data.lens = lens
    cam.data.clip_end = 200
    sc.render.resolution_x, sc.render.resolution_y = w, ht
    D.objects['LightRig'].rotation_euler = (0, 0, az)
    sc.render.filepath = f'{a[0]}{ly}-{vw}' + ('' if k == 'seal' else '-' + k) + '.png'
    import sharp
    sharp.on(sc, None if ly == 'coat' else 0.)
    bpy.ops.render.render(write_still=True)
    print('SIT', s, round(time.time() - t, 1), 's', flush=True)
