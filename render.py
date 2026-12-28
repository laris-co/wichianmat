"""render.py: blender-one siamese.blend --python render.py -- <out prefix> <samples> <percent> shot [shot ...]   shot = layer:view[:kind]
layers: coat skin flesh bones xray;  views: side quarter portrait front back top"""
import bpy, sys, math, time, os
from mathutils import Vector

a = sys.argv[sys.argv.index('--') + 1:]
sc = bpy.context.scene
D = bpy.data
cp = bpy.context.preferences.addons['cycles'].preferences
cp.compute_device_type = 'METAL'
cp.get_devices()
[setattr(d, 'use', d.type == 'METAL') for d in cp.devices]
sc.cycles.device = 'GPU'
sc.render.image_settings.color_mode = 'RGBA'
sc.cycles.samples = int(a[1])
sc.render.resolution_percentage = int(a[2])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import studio

studio.on()
cam = D.objects.get('Cam') or D.objects.new('Cam', D.cameras.new('Cam'))
cam.name in sc.collection.objects or sc.collection.objects.link(cam)
sc.camera = cam
V = dict(side=(90, 2.6, 17, 80, (0, .20, 2.02), 1600, 1100),
         quarter=(38, 3.1, 15, 85, (0, -.05, 1.95), 1500, 1200),
         portrait=(24, 3.15, 9, 110, (0, -1.95, 2.95), 1200, 1300),
         front=(0, 2.9, 13, 85, (0, -1, 1.95), 1000, 1300),
         back=(140, 4.2, 16, 85, (0, .3, 2.0), 1500, 1200),
         face=(8, 3.0, 8, 115, (0, -2.0, 3.0), 1200, 1200),
         top=(90, 16, 1.5, 60, (0, .2, 1.5), 1600, 900))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from palette import KIND, NAMES

lin = lambda h: tuple(((int(h[i:i + 2], 16)/255 + .055)/1.055)**2.4 for i in (1, 3, 5))
for s in a[3:]:
    ly, vw, *k = s.split(':')
    t = time.time()
    k = k[0] if k else 'seal'
    for i, nm in enumerate(NAMES):
        D.node_groups['Kind'].nodes[nm].outputs[0].default_value = (*lin(KIND[k][i]), 1)
    show = dict(coat=('Coat', 'Skin'), skin=('Skin', ), flesh=('Flesh', ),
                bones=('Bones', ), xray=('Skin', 'Bones'), fleshbones=('Flesh', 'Bones'),
                acoat=('Coat', 'Skin'), abones=('Bones', ))[ly]
    for c in ('Coat', 'Skin', 'Flesh', 'Bones'):
        D.collections[c].hide_render = c not in show
        D.collections[c].hide_viewport = False
    D.objects['Body'].data.materials[0] = D.materials[dict(xray='Glass skin',
                                                           skin='Skin').get(
                                                               ly, 'Skin under coat')]
    for e in 'LR':
        D.objects['Ear.' + e].data.materials[0] = D.materials['Glass skin' if ly ==
                                                              'xray' else 'Ear' + e]
        D.objects['Eye.' + e].hide_render = False
    if ly == 'flesh':  # eyes stay in the flesh picture
        D.collections['Skin'].hide_render = False
        [
            setattr(o, 'hide_render', not o.name.startswith('Eye'))
            for o in D.collections['Skin'].objects
        ]
    else:
        [setattr(o, 'hide_render', False) for o in D.collections['Skin'].objects]
    [
        setattr(n.outputs[0], 'default_value',
                float(ly in ('abones', 'bones', 'fleshbones', 'xray')))
        for n in [D.materials['Eye'].node_tree.nodes.get('White')] if n
    ]  # in the bone pictures the ball behind the iris is ivory, not dark
    al = ly in ('acoat', 'abones')
    sc.render.film_transparent = al
    D.objects['Sweep'].hide_render = al
    if ly == 'abones':
        D.collections['Skin'].hide_render = False
        [
            setattr(o, 'hide_render', not o.name.startswith('Eye'))
            for o in D.collections['Skin'].objects
        ]
    az, h, dist, lens, at, w, hh = V[vw]
    az = math.radians(az)
    at = Vector(at)
    cam.location = Vector((math.sin(az)*dist, -math.cos(az)*dist, h))
    cam.rotation_euler = (at - cam.location).to_track_quat('-Z', 'Y').to_euler()
    cam.data.lens = lens
    cam.data.clip_end = 200
    sc.render.resolution_x, sc.render.resolution_y = w, hh
    D.objects['LightRig'].rotation_euler = (0, 0, az)
    sc.render.filepath = f'{a[0]}{ly}-{vw}' + ('' if k == 'seal' else '-' + k) + '.png'
    import sharp
    sharp.on(sc, None if ly == 'coat' else 0.)
    bpy.ops.render.render(write_still=True)
    print('RENDER', sc.render.filepath, round(time.time() - t, 1), 's', flush=True)
