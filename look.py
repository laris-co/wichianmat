"""look.py: blender-one X.blend --python look.py -- <prefix> <samples> <size> name:az:el:dist:lens[:dz:dy] (target = between the eyes + dy, dz) ...   quick test pictures of the head"""
import bpy, sys, math, os, time
from mathutils import Vector, Matrix

a = sys.argv[sys.argv.index('--') + 1:]
pre, smp, size = a[0], int(a[1]), int(a[2])
D = bpy.data
sc = bpy.context.scene
cp = bpy.context.preferences.addons['cycles'].preferences
cp.compute_device_type = 'METAL'
cp.get_devices()
[setattr(d, 'use', d.type == 'METAL') for d in cp.devices]
sc.cycles.device = 'GPU'
sc.cycles.samples = smp
sc.render.use_persistent_data = True
sc.render.resolution_percentage = 100
sc.render.resolution_x = sc.render.resolution_y = size
for c in ('Flesh', 'Bones'):
    D.collections[c].hide_render = True
D.objects['Body'].data.materials[0] = D.materials['Skin under coat']
lin = lambda h: tuple(((int(h[i:i + 2], 16)/255 + .055)/1.055)**2.4 for i in (1, 3, 5))
env = os.environ.get
D.materials['Backdrop'].node_tree.nodes['Principled BSDF'].inputs[
    'Base Color'].default_value = (*lin(env('BACK', '#8d9690')), 1)
if env('ROOM'):
    sys.path.insert(0, env('STUDIO', os.path.dirname(os.path.abspath(__file__))))
    import studio
    print('ROOM', studio.on())
if env('LIGHT'):
    for kv in env('LIGHT').split(','):
        n, e = kv.split('=')
        D.objects[n].data.energy = float(e)
if env('WORLD'):
    sc.world.node_tree.nodes['Background'].inputs[1].default_value = float(env('WORLD'))
if env('LOOK'):
    sc.view_settings.look = env('LOOK')
if env('DN') == '0':
    sc.cycles.use_denoising = False
if env('KEEP'):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import sharp
    sharp.on(sc, float(env('KEEP')))
if env('BOX'):
    x0, y0, x1, y1 = map(float, env('BOX').split(','))
    r_ = sc.render
    r_.use_border = True
    r_.use_crop_to_border = True
    r_.border_min_x, r_.border_max_x, r_.border_min_y, r_.border_max_y = x0, x1, 1 - y1, 1 - y0
if env('NODES'):
    for kv in env('NODES').split(','):
        mn, rest = kv.split('.', 1)
        nn, val = rest.split('=')
        D.materials[mn].node_tree.nodes[nn].outputs[0].default_value = float(val)
if env('EXP'):
    sc.view_settings.exposure = float(env('EXP'))
eye = {q: D.objects['Eye.' + q] for q in 'LR'}
m0 = {q: o.matrix_world.copy() for q, o in eye.items()}
mid = (m0['L'].translation + m0['R'].translation)/2
rig = D.objects['LightRig']
cam = D.objects['Cam']
cam.data.clip_end = 300
for v in a[3:]:
    p = v.split(':')
    n = p[0]
    az, el, dist, lens = map(float, p[1:5])
    dz = float(p[5]) if len(p) > 5 else 0.
    dy = float(p[6]) if len(p) > 6 else (.12 if abs(az) < 1 else .25)
    az, el = math.radians(az), math.radians(el)
    at = mid + Vector((float(p[7]) if len(p) > 7 else 0., dy, dz))
    loc = at + dist*Vector(
        (math.sin(az)*math.cos(el), -math.cos(az)*math.cos(el), math.sin(el)))
    cam.location = loc
    cam.rotation_euler = (at - loc).to_track_quat('-Z', 'Y').to_euler()
    cam.data.lens = lens
    cam.data.dof.use_dof = False
    rig.rotation_euler = (0, 0, az + math.radians(float(env('RIG', '0'))))
    for s, q in (
        (1, 'L'), (-1, 'R')
    ):  # both eyes look at the lens; each pupil stands a few degrees outward of that line, as in real cats
        m = m0[q]
        w = (m.to_3x3()@Vector((0, 0, 1))).normalized()
        to = (loc - m.translation).normalized()
        to = Matrix.Rotation(math.radians(s*float(env('OUT', '5'))), 3, 'Z')@to
        g = w.angle(to)
        mx = math.radians(float(env('TURN', '24')))
        r = Matrix.Rotation(min(g, mx), 3, w.cross(to)) if g > 1e-4 else Matrix.Identity(3)
        print(n, 'eye', q, 'turns', round(math.degrees(min(g, mx)), 1))
        eye[q].matrix_world = Matrix.Translation(
            m.translation)@r.to_4x4()@Matrix.Translation(-m.translation)@m
    t = time.time()
    sc.render.filepath = f'{pre}-{n}.png'
    bpy.ops.render.render(write_still=True)
    print('LOOK', n, round(time.time() - t, 1), 's')
