"""breeds_render.py: blender-one siamese.blend --python breeds_render.py -- <prefix> <samples> <percent> kind:layer:view ..."""
import bpy, sys, os, math, time, numpy as np
from mathutils import Vector

R = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, R)
import breed as BR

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
Z = np.load(R + '/skin.npz')
S = np.load(R + '/strands.npz')
B = np.load(R + '/adult-bones.npz')
names = [k[:-2] for k in B.files if k.endswith('|v')]

def mv(o, P):
    o.data.vertices.foreach_set('co', (P*K).astype('f4').ravel())
    o.data.update()

def cv(o, P):
    o.data.attributes['position'].data.foreach_set('vector', (P*K).astype('f4').ravel())
    o.data.update_tag()

V = dict(side=(90, 2.6, 17, 80, (0, .42, 2.02), 1600, 1100),
         quarter=(38, 3.1, 15, 85, (0, -.05, 1.95), 1500, 1200),
         portrait=(24, 3.15, 9, 110, (0, -1.95, 2.95), 1200, 1300),
         face=(8, 3.0, 8, 115, (0, -2.0, 3.0), 1200, 1200))
E0 = {q: D.objects['Eye.' + q].matrix_world.copy() for q in 'LR'}
last = None
for s in a[3:]:
    kd, ly, vw = s.split(':')
    t = time.time()
    if kd != last:
        mv(D.objects['Body'], BR.warp(Z['v'], kd))
        cv(D.objects['Fur'], BR.warp(S['Fur'], kd, 6))
        cv(D.objects['Whiskers'], BR.warp(S['Whiskers'], kd, 8))
        for i, q in enumerate('LR'):
            mv(D.objects['Ear.' + q], BR.ear(Z[f'ear{q}v'], q, kd))
            cv(D.objects['EarFur.' + q], BR.ear(S['Ear' + q], q, kd))
            m = E0[q].copy()
            m.translation = Vector(BR.eyes(kd)[i]*K)
            D.objects['Eye.' + q].matrix_world = m
        for n in names:
            mv(D.objects[n], BR.warp(B[n + '|v'], kd))
        last = kd
    show = dict(coat=('Coat', 'Skin'), acoat=('Coat', 'Skin'), abones=('Bones', 'Skin'))[ly]
    for c in ('Coat', 'Skin', 'Flesh', 'Bones'):
        D.collections[c].hide_render = c not in show
        D.collections[c].hide_viewport = False
    for o in D.collections['Skin'].objects:
        o.hide_render = ly == 'abones' and not o.name.startswith('Eye')
    D.objects['Body'].data.materials[0] = D.materials['Skin under coat']
    al = ly[0] == 'a'
    sc.render.film_transparent = al
    sc.render.image_settings.color_mode = 'RGBA'
    D.objects['Sweep'].hide_render = al
    az, h, dist, lens, at, w, hh = V[vw]
    az = math.radians(az)
    at = Vector(at)
    cam = D.objects['Cam']
    cam.location = (math.sin(az)*dist, -math.cos(az)*dist, h)
    cam.rotation_euler = (at - cam.location).to_track_quat('-Z', 'Y').to_euler()
    cam.data.lens = lens
    cam.data.clip_end = 200
    sc.render.resolution_x, sc.render.resolution_y = w, hh
    D.objects['LightRig'].rotation_euler = (0, 0, az)
    sc.render.filepath = f'{a[0]}{kd}-{ly}-{vw}.png'
    import sharp
    sharp.on(sc, None if ly == 'coat' else 0.)
    bpy.ops.render.render(write_still=True)
    print('BREED', s, round(time.time() - t, 1), 's', flush=True)
