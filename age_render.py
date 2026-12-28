"""age_render.py: blender-one siamese.blend --python age_render.py -- <out prefix> <samples> <percent> <age> view[,view...]
Puts a younger cat (kit-<age>.npz) in the place of the grown one and takes her picture. age 'adult' or a pose (sit, lie, curl) = the grown cat.
views: row  = side-on a little from the front, every age at the same scale, for the row of ages;  own = her own portrait, filling the picture;  face = the head
       side = straight from the side, at the scale of the row;  line = as row, but cut out with her shadow, to stand beside the others in one picture"""
import bpy, sys, os, math, time, numpy as np
from mathutils import Vector, Matrix

R = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, R)
from palette import KIND, NAMES, lin
import studio, sharp

a = sys.argv[sys.argv.index('--') + 1:]
pre, smp, pct, age, views = a[0], int(a[1]), int(a[2]), a[3], a[4].split(',')
D = bpy.data
sc = bpy.context.scene
K = .1
cp = bpy.context.preferences.addons['cycles'].preferences
cp.compute_device_type = 'METAL'
cp.get_devices()
[setattr(d, 'use', d.type == 'METAL') for d in cp.devices]
sc.cycles.device = 'GPU'
sc.cycles.samples = smp
sc.render.resolution_percentage = pct
kid = age not in ('adult', 'sit', 'lie', 'curl')
Z = None if age == 'adult' else np.load(f'{R}/kit-{age}.npz' if kid else f'{R}/{age}.npz')

def mv(o, P):
    o.data.vertices.foreach_set('co', (P*K).astype('f4').ravel())
    o.data.update()

def cv(o, P):
    o.data.attributes['position'].data.foreach_set('vector', (P*K).astype('f4').ravel())
    o.data.update_tag()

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

under = D.materials['Skin under coat']
B = D.objects['Body']
B.data.materials[0] = under
eyes = {q: D.objects['Eye.' + q] for q in 'LR'}
if Z is not None:
    mv(B, Z['v'])
    cv(D.objects['Fur'], Z['Fur'])
    FA = D.objects['Fur'].data.attributes
    for k in ('pt', 'bk', 'rnd'):
        FA[k].data.foreach_set('value', Z['Fur|' + k].astype('f4'))
    t_ = np.linspace(0, 1, 6)
    FA['radius'].data.foreach_set('value', np.outer(Z['Fur|rad'], (.0016*(1 - t_**2.2) + .0004*t_**2.2)*K).astype('f4').ravel())
    cv(D.objects['Whiskers'], Z['Whiskers'])
    h = Z['headM']
    M = Matrix([[*map(float, h[i, :3]), float(h[i, 3])*K] for i in range(3)] + [[0, 0, 0, 1]])
    for i, q in enumerate('LR'):
        mv(D.objects['Ear.' + q], Z[f'ear{q}v'])
        cv(D.objects['EarFur.' + q], Z['Ear' + q])
        E = eyes[q]
        bpy.context.view_layer.update()
        W = M@E.matrix_world
        if kid:
            c = Vector([float(x)*K for x in Z['eye'][i]])
            E.matrix_world = Matrix.Translation(c)@Matrix.Scale(float(Z['eyeS']), 4)@Matrix.Translation(-W.translation)@W
            EA = D.objects['EarFur.' + q].data.attributes
            for k in ('pt', 'bk'):
                EA[k].data.foreach_set('value', Z[f'Ear{q}|{k}'].astype('f4'))
            r = np.empty(len(EA['radius'].data), 'f4')
            EA['radius'].data.foreach_get('value', r)
            EA['radius'].data.foreach_set('value', r*(.35 + .65*float(Z['eyeS'])))
        else:
            E.matrix_world = W@Matrix.Scale(.93 if age == 'curl' else 1, 4)
    me = B.data
    f = np.empty(len(me.loops), 'i4')
    me.loops.foreach_get('vertex_index', f)
    f = f.reshape(-1, 3)
    at = {}
    for n_ in ('pt', 'nose', 'rim', 'haw'):
        x = np.empty(len(me.vertices), 'f4')
        me.attributes[n_].data.foreach_get('value', x)
        at[n_] = x
    if kid:
        at['pt'] = Z['sP']
        k_ = dict(n0=.0, w2=.10, w4=.35, w8=.85, m4=1.)[age]     # rims of the lids and the third lid are still pink
        at['rim'], at['haw'] = at['rim']*(.12 + .88*k_), at['haw']*k_
    if 'pv' in Z.files and len(Z['pv']):
        z0 = Z['pP']*0
        D.collections['Skin'].objects.link(D.objects.new('Patch', fresh('Patch', Z['pv'], Z['pf'], under, pt=Z['pP'], nose=z0, rim=z0, haw=z0)))
        f = f[~Z['tucked'][f].all(1)]
    B.data = fresh('BodyKept', Z['v'], f, under, **at)
for i, nm in enumerate(NAMES):
    D.node_groups['Kind'].nodes[nm].outputs[0].default_value = (*lin(KIND['seal'][i]), 1)
if kid:  # the skin of a very small kitten is pink where the hair is thin: nose, ears, paws; the nose darkens with the points
    y = dict(n0=1., w2=.75, w4=.40, w8=.10, m4=0.)[age]
    ns = dict(n0=0., w2=.25, w4=.62, w8=.95, m4=1.)[age]
    mix = lambda p, q, t: tuple(x + (z-x)*t for x, z in zip(p, q))
    pink, nosepink = lin('#dca99b'), lin('#d58f86')
    D.node_groups['Kind'].nodes['nose'].outputs[0].default_value = (*mix(nosepink, lin(KIND['seal'][4]), ns), 1)
    D.node_groups['Kind'].nodes['mid'].outputs[0].default_value = (*mix(lin(KIND['seal'][5]), lin('#7d716a'), min(1, y*2)), 1)
    D.node_groups['Kind'].nodes['light'].outputs[0].default_value = (*mix(lin(KIND['seal'][3]), lin('#4b423d'), min(1, y*2)), 1)
    def swap(mat, sock, col):
        t = mat.node_tree
        for l in list(t.links):
            if l.from_node.type == 'GROUP' and l.from_socket.name == sock:
                n = t.nodes.new('ShaderNodeRGB')
                n.outputs[0].default_value = (*col, 1)
                to = l.to_socket
                t.links.remove(l)
                t.links.new(n.outputs[0], to)
    swap(under, 'body', mix(lin(KIND['seal'][0]), pink, .12 + .42*y))
    dk = {n0: v for n0, v in zip(('n0', 'w2', 'w4', 'w8', 'm4'), (0., .30, .62, .92, 1.))}[age]
    for q in 'LR':
        swap(D.materials['Ear' + q], 'point', mix(lin('#d9a79b'), lin(KIND['seal'][2]), dk))
    e = D.materials['Eye'].node_tree.nodes
    for n in e:  # the blue is still greyish in the first weeks
        if n.type == 'HUE_SAT':
            n.inputs['Saturation'].default_value = dict(n0=.5, w2=.50, w4=.68, w8=.86, m4=.93)[age]
    e['PupilW'].outputs[0].default_value = dict(n0=.3, w2=.33, w4=.32, w8=.30, m4=.27)[age]
    e['PupilH'].outputs[0].default_value = dict(n0=.36, w2=.37, w4=.37, w8=.36, m4=.345)[age]
    dim = D.materials['Skin under coat'].node_tree.nodes
studio.on(os.environ.get('ROOM', 'cream'))
for c, hd in (('Coat', 0), ('Skin', 0), ('Flesh', 1), ('Bones', 1)):
    D.collections[c].hide_render = bool(hd)
    D.collections[c].hide_viewport = False
for o in D.collections['Skin'].objects:
    o.hide_render = False
V = np.concatenate([Z['v'][~Z['tucked']], Z['pv']]) if Z is not None and 'pv' in Z.files else Z['v'] if Z is not None else None
if V is None:
    V = np.empty(len(B.data.vertices)*3, 'f4')
    B.data.vertices.foreach_get('co', V)
    V = V.reshape(-1, 3)/K
lo, hi = np.percentile(V, .05, axis=0)*K, np.percentile(V, 99.95, axis=0)*K
bpy.context.view_layer.update()
mid = (eyes['L'].matrix_world.translation + eyes['R'].matrix_world.translation)/2
cam = D.objects['Cam']
cam.data.clip_end = 300
cam.data.dof.use_dof = False
e_ = os.environ.get
for vw in views:
    t0 = time.time()
    az = math.radians(float(e_('AZ', dict(row=52, own=38, face=22, side=90, line=52)[vw])))
    f_ = Vector((math.sin(az), -math.cos(az), 0))
    side = Vector((math.cos(az), math.sin(az), 0))
    c = Vector(((lo[0]+hi[0])/2, (lo[1]+hi[1])/2, (lo[2]+hi[2])/2))
    X = V*K@np.array(side)
    w = float(np.percentile(X, 99.9) - np.percentile(X, .1))
    cx = float(np.percentile(X, 99.9) + np.percentile(X, .1))/2 - c.dot(side)
    if vw in ('row', 'side', 'line'):       # one scale for all ages: 100 pixels are 5 cm; the floor lies at the same height in every picture
        dist, elev = 30., math.radians(5)
        pw = max(w*1.0 + (1.7 if vw == 'line' else 1.1), 2.0)
        ph = 5.0
        at = c + side*cx
        at.z = ph/2 - .42
        sc.render.resolution_x, sc.render.resolution_y = int(pw*200), int(ph*200)
        wide = max(pw, ph)
    elif vw == 'own':
        dist, elev = 16., math.radians(float(e_('EL', 7)))
        hgt = hi[2]*1.08
        pw, ph = max(w*1.18, hgt*1.0), max(hgt*1.25, w*.80)
        at = c + side*cx
        at.z = hgt/2*.98
        k = 1400/max(pw, ph)
        sc.render.resolution_x, sc.render.resolution_y = int(pw*k), int(ph*k)
        wide = max(pw, ph)
    else:
        dist, elev = 14., math.radians(float(e_('EL', 5)))
        s_ = float(Z['eyeS']) if kid else 1.
        wide = 2.25*dict(n0=.42, w2=.52, w4=.64, w8=.80, m4=.93).get(age, 1.)
        at = mid + Vector((0, 0, -.04*wide)) + side*(.06*wide)
        sc.render.resolution_x = sc.render.resolution_y = 1100
    cam.location = at + f_*dist*math.cos(elev) + Vector((0, 0, dist*math.sin(elev)))
    cam.rotation_euler = (at - cam.location).to_track_quat('-Z', 'Y').to_euler()
    cam.data.sensor_width = 36
    cam.data.sensor_fit = 'AUTO'
    cam.data.lens = 36*dist/wide
    D.objects['LightRig'].rotation_euler = (0, 0, az)
    cut = vw == 'line'
    sc.render.film_transparent = cut
    sc.render.image_settings.color_mode = 'RGBA' if cut else 'RGB'
    D.objects['Sweep'].visible_camera = not cut      # cut out: the room is not seen, but its warm light still falls on her
    if cut and 'Catch' not in D.objects:
        me = D.meshes.new('Catch')
        me.from_pydata([(-20, -20, .001), (20, -20, .001), (20, 20, .001), (-20, 20, .001)], [], [(0, 1, 2, 3)])
        o = D.objects.new('Catch', me)
        sc.collection.objects.link(o)
        o.is_shadow_catcher = True
    if 'Catch' in D.objects:
        D.objects['Catch'].hide_render = not cut
    sc.render.filepath = f'{pre}{age}-{vw}.png'
    sharp.on(sc)
    bpy.ops.render.render(write_still=True)
    print('AGE', age, vw, sc.render.resolution_x, sc.render.resolution_y, 'floor at', round((at.z)*1.0, 3), round(time.time() - t0, 1), 's', flush=True)
