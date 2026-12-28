"""scene.py (Blender): the grown Siamese in layers. usage: blender-one --factory-startup --python scene.py -- <save.blend>
Collections: Coat, Skin, Flesh, Bones, Studio. render.py shows them one at a time."""
import bpy, numpy as np, sys, os, math
from mathutils import Vector

R = os.path.dirname(os.path.abspath(__file__))
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
K = .1
lin = lambda h: tuple(((int(h[i:i + 2], 16)/255 + .055)/1.055)**2.4 for i in (1, 3, 5))
COL = {}
for n in ('Coat', 'Skin', 'Flesh', 'Bones', 'Studio'):
    c = bpy.data.collections.new(n)
    sc.collection.children.link(c)
    COL[n] = c

class Mat:
    def __init__(s, name):
        s.m = bpy.data.materials.new(name)
        s.m.use_nodes = True
        s.t = s.m.node_tree
        s.t.nodes.clear()
        s.o = s.n('OutputMaterial')

    def n(s, k, **v):
        q = s.t.nodes.new('ShaderNode' + k)
        for a, b in v.items():
            if hasattr(q, a):
                setattr(q, a, b)
            else:
                i = q.inputs[a.replace('_', ' ')]
                if isinstance(b, bpy.types.NodeSocket):
                    s.t.links.new(b, i)
                else:
                    i.default_value = b
        return q

    def attr(s, a, out='Fac'):
        return s.n('Attribute', attribute_name=a).outputs[out]

    def mix(s, f, a, b, mode='MIX'):
        q = s.t.nodes.new('ShaderNodeMix')
        q.data_type = 'RGBA'
        q.blend_type = mode
        for i, x in ((0, f), (6, a), (7, b)):
            if isinstance(x, bpy.types.NodeSocket):
                s.t.links.new(x, q.inputs[i])
            else:
                q.inputs[i].default_value = x if i == 0 or len(x) == 4 else (*x, 1)
        return q.outputs[2]

    def math(s, op, a, b=0.):
        q = s.t.nodes.new('ShaderNodeMath')
        q.operation = op
        for i, x in ((0, a), (1, b)):
            if isinstance(x, bpy.types.NodeSocket):
                s.t.links.new(x, q.inputs[i])
            else:
                q.inputs[i].default_value = x
        return q.outputs[0]

    def end(s, sh):
        s.t.links.new(sh.outputs[0], s.o.inputs[0])
        return s.m

sys.path.insert(0, R)
from palette import KIND, NAMES, WALL

def palette(M, group):
    """colours come from one node group per role, so render.py can change the whole cat at once"""
    g = bpy.data.node_groups.get('Kind')
    if not g:
        g = bpy.data.node_groups.new('Kind', 'ShaderNodeTree')
        o = g.nodes.new('NodeGroupOutput')
        for i, nm in enumerate(NAMES):
            g.interface.new_socket(nm, in_out='OUTPUT', socket_type='NodeSocketColor')
            q = g.nodes.new('ShaderNodeRGB')
            q.name = nm
            q.outputs[0].default_value = (*lin(KIND['seal'][i]), 1)
            g.links.new(q.outputs[0], o.inputs[i])
    q = M.t.nodes.new('ShaderNodeGroup')
    q.node_tree = g
    return q.outputs

def mesh(n, v, f, col, mat, **at):
    me = bpy.data.meshes.new(n)
    me.vertices.add(len(v))
    me.vertices.foreach_set('co', (v*K).astype('f4').ravel())
    m = len(f)
    me.loops.add(m*3)
    me.loops.foreach_set('vertex_index', f.astype('i4').ravel())
    me.polygons.add(m)
    me.polygons.foreach_set('loop_start', np.arange(0, m*3, 3, dtype='i4'))
    me.update(calc_edges=True)
    me.polygons.foreach_set('use_smooth', [True]*m)
    me.validate()
    for a, x in at.items():
        q = me.attributes.new(a, 'FLOAT', 'POINT')
        q.data.foreach_set('value', x.astype('f4'))
    me.materials.append(mat)
    o = bpy.data.objects.new(n, me)
    COL[col].objects.link(o)
    return o

def hair(n, S, col, mat, r0, r1, Kp=6, rad=None, **at):
    cv = bpy.data.hair_curves.new(n)
    N = len(S) // Kp
    cv.add_curves([Kp]*N)
    cv.attributes['position'].data.foreach_set('vector', (S*K).astype(
        'f4').ravel()) if 'position' in cv.attributes else cv.position_data.foreach_set(
            'vector', (S*K).astype('f4').ravel())
    r = cv.attributes.get('radius') or cv.attributes.new('radius', 'FLOAT', 'POINT')
    t = np.linspace(0, 1, Kp)
    w = (r0*(1 - t**2.2) + r1*t**2.2)*K
    r.data.foreach_set(
        'value', (np.tile(w, N) if rad is None else np.outer(rad, w).ravel()).astype('f4'))
    for a, x in at.items():
        q = cv.attributes.new(a, 'FLOAT', 'CURVE')
        q.data.foreach_set('value', x.astype('f4'))
    cv.materials.append(mat)
    o = bpy.data.objects.new(n, cv)
    COL[col].objects.link(o)
    return o

# ---- coat: cream -> warm brown -> near black along pt; bk above 0 = fawn back, below 0 = white chest
M = Mat('Coat')
k = palette(M, 0)
pt, bk, rn = M.attr('pt'), M.attr('bk'), M.attr('rnd')
ic = M.n('HairInfo').outputs['Intercept']
up = lambda x, a, b: M.n('MapRange', interpolation_type='SMOOTHSTEP', Value=x, From_Min=a,
                         From_Max=b).outputs[0]
bp_ = M.math('MAXIMUM', bk, 0.)
body = M.mix(
    M.math(
        'MULTIPLY', bp_,
        M.math(
            'ADD', ic,
            M.math('MULTIPLY', M.math('SUBTRACT', 1., ic),
                   M.math('ADD', .55, M.math('MULTIPLY', bp_, .40))))), k['body'],
    k['back'])
body = M.mix(M.math('MULTIPLY', M.math('MAXIMUM', M.math('MULTIPLY', bk, -1.), 0.), .75),
             body, (*lin('#f8f3ea'), 1))
dark = M.mix(M.math('MULTIPLY', rn, .30), k['point'], k['light'])
dark = M.mix(
    M.n('MapRange', Value=pt, From_Min=1.0, From_Max=1.25, To_Min=0.,
        To_Max=.55).outputs[0], dark,
    (.002, .0016, .0013))  # point hairs are lighter at the root and darkest at the tip
pj = M.math('ADD', M.math('ADD', pt, M.math('MULTIPLY', M.math('SUBTRACT', rn, .5), .16)),
            M.math('MULTIPLY', pt, M.math('MULTIPLY', M.math('SUBTRACT', ic, .62), .42)))
ln = lambda x, a, b: M.n('MapRange', Value=x, From_Min=a, From_Max=b).outputs[0]
c = M.mix(ln(pj, .04, .56), body, k['mid'], 'DARKEN')
c = M.mix(ln(pj, .42, .96), c, dark)
v = M.math('ADD', .62, M.math('MULTIPLY', rn, .56))
hs = M.n('HueSaturation', Value=v, Color=c)
h = M.n('BsdfHairPrincipled', parametrization='COLOR', Color=hs.outputs[0], Roughness=.28,
        Radial_Roughness=.42, Coat=.60, IOR=1.50, Offset=math.radians(3.))
d = M.n('BsdfDiffuse', Color=hs.outputs[0])
x = M.n('MixShader', Fac=.16)
x.name = 'Soft'
M.t.links.new(h.outputs[0], x.inputs[1])
M.t.links.new(d.outputs[0], x.inputs[2])
coat = M.end(x)
M = Mat('Whisker')
wh = M.end(M.n('BsdfPrincipled', Base_Color=(.90, .88, .84, 1), Roughness=.32, Alpha=.92))

# ---- skin
def skin(nm, bare):
    M = Mat(nm)
    k = palette(M, 0)
    pt = M.attr('pt')
    no = M.attr('nose')
    rim = M.attr('rim')
    haw = M.attr('haw')
    base = M.mix(pt, (*lin('#e2b3a0'), 1) if bare else k['body'],
                 k['light'] if bare else k['mid'])
    base = base if bare else M.mix(
        M.n('MapRange', Value=pt, From_Min=.45, From_Max=.95).outputs[0], base, k['point'])
    base = M.mix(no, base, M.mix(.28, k['nose'], (.004, .003, .003, 1)))
    base = M.mix(rim, base, (*lin('#1a1311'), 1))
    base = M.mix(haw, base, (*lin('#5d4c48'), 1))
    vr = M.n('TexVoronoi', feature='SMOOTH_F1', Vector=M.n('TexCoord').outputs['Object'],
             Scale=470.)
    bp = M.n('Bump', Strength=M.math('MULTIPLY', no, .55), Distance=.0016,
             Height=vr.outputs[0])  # nose leather: fine grain, matt, no plastic
    return M.end(
        M.n(
            'BsdfPrincipled', Base_Color=base, Roughness=M.math(
                "SUBTRACT", .56, M.math("MULTIPLY", no, .13)), Specular_IOR_Level=M.math(
                    'ADD', .12, M.math('MULTIPLY', no, .10)),
            Coat_Weight=M.math('ADD', M.math("MULTIPLY", rim, .06),
                               M.math('MULTIPLY', haw, .60)), Coat_Roughness=M.math(
                                   'SUBTRACT', .22, M.math('MULTIPLY', haw, .14)),
            Normal=bp.outputs[0], Subsurface_Weight=.15 if bare else 0.,
            Subsurface_Scale=.05, Subsurface_Radius=(1, .35, .2)))

Z = np.load(R + '/skin.npz')
Pn = np.load(R + '/skin-paint.npz')
a = dict(pt=Pn['P'], nose=Pn['nose'], rim=Pn['rim'], haw=Pn['haw'])
under = skin('Skin under coat', False)
bare = skin('Skin', True)
body_ = mesh('Body', Z['v'], Z['f'], 'Skin', under, **a)
for s in 'LR':  # ears: dark rim, dusky mauve hollow, a little light shines through
    I = Z[f'ear{s}i']
    M = Mat('Ear' + s)
    k = palette(M, 0)
    inn = M.attr('inn')
    ns = M.n('TexNoise', Scale=9., Detail=3.)
    lo = M.attr('low')
    hol = M.mix(
        M.math('MULTIPLY', lo, M.math('ADD', .55, M.math('MULTIPLY', ns.outputs[0], .7))),
        (*lin('#5a403b'), 1), (*lin('#a87e75'), 1))
    c = M.mix(
        M.math('MULTIPLY', inn, M.math('ADD', .60, M.math('MULTIPLY', ns.outputs[0], .55))),
        k['point'], hol)
    p = M.n('BsdfPrincipled', Base_Color=c, Roughness=.72, Specular_IOR_Level=.22,
            Subsurface_Weight=.15, Subsurface_Scale=.02)
    t = M.n('BsdfTranslucent', Color=M.mix(inn, (*lin('#3a1d14'), 1), (*lin('#7e3d2e'), 1)))
    x = M.n('MixShader', Fac=.20)
    M.t.links.new(p.outputs[0], x.inputs[1])
    M.t.links.new(t.outputs[0], x.inputs[2])
    e = np.abs(I[:, 2])
    mesh('Ear.' + s, Z[f'ear{s}v'], Z[f'ear{s}f'], 'Skin', M.end(x), inn=I[:, 1]*np.clip(
        (.97-e)/.42, 0, 1)**1.3*np.clip((.95 - I[:, 0])/.30, 0, 1),
         low=I[:, 1]*np.clip(1 - I[:, 0]/.62, 0, 1)**1.2)
HR = float(os.environ.get('HAIR', '.0016'))
S = np.load(R + '/strands.npz')
g = lambda n: {q: S[f'{n}|{q}'] for q in ('pt', 'bk', 'rnd')}
hair('Fur', S['Fur'], 'Coat', coat, HR, .0004, rad=S['Fur|rad'], **g('Fur'))
[
    hair('EarFur.' + s, S['Ear' + s], 'Coat', coat, HR, .0004, rad=S[f'Ear{s}|rad'],
         **g('Ear' + s)) for s in 'LR'
]
hair('Whiskers', S['Whiskers'], 'Coat', wh, .0034, .0005, 8, rad=S['Whiskers|rad'])
# ---- eyes: the blue is a full circle 14 mm wide with a dark ring round it; it ends before the corners of the lids
# deep blue iris with fine fibres, spindle pupil, dark limbal ring; brighter below, shaded under the upper lid. local x = side, y = up, z = out, radius 1
M = Mat('Eye')
tc = M.n('TexCoord').outputs['Object']
sx = M.n('SeparateXYZ', Vector=tc)
X, Y = sx.outputs[0], sx.outputs[1]
r = M.math(
    'DIVIDE',
    M.math('SQRT', M.math('ADD', M.math('MULTIPLY', X, X), M.math('MULTIPLY', Y, Y))), .87)
inv = M.math('DIVIDE', 1., M.math('MAXIMUM', r, .05))
ux, uy = M.math('MULTIPLY', X, inv), M.math('MULTIPLY', Y, inv)

def fib(a, b,
        det):  # fibres: noise on the direction from the middle, slowly changing outward
    cb = M.n('CombineXYZ', X=M.math('MULTIPLY', ux, a), Y=M.math('MULTIPLY', uy, a),
             Z=M.math('MULTIPLY', r, b))
    return M.n('TexNoise', Vector=cb.outputs[0], Scale=1., Detail=det).outputs[0]

rp = M.n('ValToRGB', Fac=r)
rp.name = 'Iris'
e = rp.color_ramp
e.elements[0].position, e.elements[0].color = .26, (*lin('#363f49'), 1)
e.elements[1].position, e.elements[1].color = 1.0, (*lin('#0a0c12'), 1)
for p, c in ((.36, '#566680'), (.50, '#7690b1'), (.70, '#8ca6c4'), (.88, '#7592b4'),
             (.955, '#506a8e'), (.985, '#1b2433')):
    q = e.elements.new(p)
    q.color = (*lin(c), 1)
f1 = M.n('MapRange', Value=fib(11., 3.4, 3.), From_Min=.34, From_Max=.70, To_Min=.86,
         To_Max=1.09).outputs[0]
f2 = M.n('MapRange', Value=fib(30., 6.5, 3.), From_Min=.32, From_Max=.70, To_Min=.88,
         To_Max=1.10).outputs[0]
lidsh = M.n('MapRange', interpolation_type='SMOOTHSTEP', Value=Y, From_Min=-.12,
            From_Max=.47, To_Min=1., To_Max=.30).outputs[0]
far_ = M.n('MapRange', interpolation_type='SMOOTHSTEP', Value=M.math(
    'ADD', M.math('MULTIPLY', X, .50), M.math('MULTIPLY', Y, -.86)), From_Min=.08,
           From_Max=.66, To_Min=.92, To_Max=1.34).outputs[0]
mot = M.n('MapRange', Value=M.n('TexNoise', Vector=tc, Scale=4.6, Detail=4.).outputs[0],
          From_Min=.36, From_Max=.66, To_Min=.74, To_Max=1.16).outputs[0]
vv = M.math('MULTIPLY', M.math('MULTIPLY', M.math('MULTIPLY', f1, f2), mot),
            M.math('MULTIPLY', lidsh, far_)
            )  # light that enters high on one side lights up the iris low on the other side
vv = M.mix(
    M.n('MapRange', Value=r, From_Min=.90, From_Max=1.0).outputs[0], (1, 1, 1),
    (1, 1, 1)) and M.n('HueSaturation', Value=vv, Saturation=.93,
                       Color=rp.outputs[0]).outputs[0]
pw = M.n('Value')
pw.name = 'PupilW'
pw.outputs[0].default_value = .235
ph = M.n('Value')
ph.name = 'PupilH'
ph.outputs[0].default_value = .325
sl = M.math('ADD',
            M.math('POWER', M.math('DIVIDE', M.math('ABSOLUTE', X), pw.outputs[0]), 2.0),
            M.math('POWER', M.math('DIVIDE', M.math('ABSOLUTE', Y), ph.outputs[0]), 2.0))
sm = M.n('MapRange', interpolation_type='SMOOTHSTEP', Value=sl, From_Min=.90, From_Max=1.12)
c = M.mix(sm.outputs[0], (.0025, .002, .002), vv)
ivory = M.n('Value')
ivory.name = 'White'
ivory.outputs[0].default_value = 0.
c = M.mix(
    M.math(
        'MULTIPLY', ivory.outputs[0],
        M.math('MAXIMUM',
               M.n('MapRange', Value=r, From_Min=.985, From_Max=1.02).outputs[0],
               M.n('MapRange', Value=sx.outputs[2], From_Min=.30,
                   From_Max=.24).outputs[0])), c, (.56, .47, .36))
lp = M.n('LightPath')
c = M.mix(
    M.math('MINIMUM', 1.,
           M.math('ADD', lp.outputs['Diffuse Depth'], lp.outputs['Glossy Depth'])), c,
    (.004, .004, .004))
eye = M.end(
    M.n('BsdfPrincipled', Base_Color=M.mix(.30, c, (0, 0, 0)), Roughness=.50,
        Specular_IOR_Level=.0, Emission_Color=c, Emission_Strength=.36)
)  # a blue iris has no pigment, it scatters light: a little of it comes from inside
M = Mat('Cornea')
az_ = M.n('Value')
az_.name = 'RigAz'
vr = M.n('VectorRotate', rotation_type='Z_AXIS',
         Vector=M.n('TexCoord').outputs['Reflection'], Angle=M.math(
             'MULTIPLY', az_.outputs[0], -1.))
sv = M.n(
    'SeparateXYZ', Vector=vr.outputs[0]
)  # the clear dome mirrors a photographer's studio: one window high on the left, 2 mm wide on the eye, white and sharp, and a faint sky. Worked out by formula, so it is clean and sharp

def pane(az, el, hu, hv, soft,
         rnd):  # a soft-edged window with round corners, seen in the mirror
    a_, e_ = math.radians(az), math.radians(el)
    w = Vector((math.sin(a_)*math.cos(e_), -math.cos(a_)*math.cos(e_), math.sin(e_)))
    e1 = Vector((math.cos(a_), math.sin(a_), 0))
    e2 = w.cross(e1)* -1 if w.cross(e1).z < 0 else w.cross(e1)
    dot = lambda k: M.math(
        'ADD',
        M.math('ADD', M.math('MULTIPLY', sv.outputs[0], k.x),
               M.math('MULTIPLY', sv.outputs[1], k.y)),
        M.math('MULTIPLY', sv.outputs[2], k.z))
    f = M.math('MAXIMUM', dot(w), .02)
    q = [
        M.math('MAXIMUM',
               M.math('SUBTRACT', M.math('ABSOLUTE', M.math('DIVIDE', dot(e), f)), h - rnd),
               0.) for e, h in ((e1, hu), (e2, hv))
    ]
    d = M.math(
        'SQRT', M.math('ADD', M.math('MULTIPLY', q[0], q[0]), M.math(
            'MULTIPLY', q[1], q[1])))
    return M.n('MapRange', interpolation_type='SMOOTHSTEP', Value=d, From_Min=rnd - soft,
               From_Max=rnd + soft, To_Min=1., To_Max=0.).outputs[0]

win = M.math('MULTIPLY', pane(-16, 27, .215, .225, .015, .06), 260.)
sky = M.math(
    'MULTIPLY',
    M.n('MapRange', interpolation_type='SMOOTHSTEP', Value=sv.outputs[2], From_Min=.05,
        From_Max=.95).outputs[0], .9)
F_ = M.math('MULTIPLY', M.math('MINIMUM',
                               M.n('Fresnel', IOR=1.376).outputs[0], .30),
            M.math('SUBTRACT', 1.,
                   M.n('NewGeometry').outputs['Backfacing']))
em = M.n('Emission', Color=(.96, .98, 1., 1.), Strength=M.math('MULTIPLY', F_,
                                                               M.math('ADD', win, sky)))
gl = M.n('AddShader')
M.t.links.new(M.n('BsdfRefraction', IOR=1.376, Roughness=0.).outputs[0], gl.inputs[0])
M.t.links.new(em.outputs[0], gl.inputs[1])
tr = M.n('BsdfTransparent')
x = M.n('MixShader', Fac=M.n('LightPath').outputs['Is Shadow Ray'])
M.t.links.new(gl.outputs[0], x.inputs[1])
M.t.links.new(tr.outputs[0], x.inputs[2])
cornea = M.end(x)
from layout import head, PITCH
from eyeplace import GAZE
for i, (s, n) in enumerate(((1, 'L'), (-1, 'R'))):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=1, segments=96, ring_count=48)
    o = bpy.context.object
    o.name = 'Eye.' + n
    bpy.ops.object.shade_smooth()
    w = head(s*math.sin(math.radians(GAZE[0])), math.cos(math.radians(GAZE[0])),
             GAZE[1]) - head(0, 0, 0)
    w = Vector(w).normalized()
    o.scale = (float(Z['er'])*K, )*3
    o.location = Vector(Z['eye'][i]*K)
    up = Vector((0, 0, 1))
    up = (up - w*up.dot(w)).normalized()
    xx = up.cross(w)
    from mathutils import Matrix
    o.rotation_euler = Matrix((xx, up, w)).transposed().to_euler()
    o.data.materials.append(eye)
    for c in list(o.users_collection):
        c.objects.unlink(o)
    COL['Skin'].objects.link(o)
    # a cat's eye is not a painted ball: flat iris 4.5 mm behind a clear dome 17 mm wide (local z looks out, radius 1)
    for q in o.data.vertices:
        r = math.hypot(q.co.x, q.co.y)
        if q.co.z > .560:
            q.co.z = .553 + .100*(1 - (r/.828)**2)
    dm = bpy.data.meshes.new('Cornea.' + n)
    rr = [i/40*.845 for i in range(41)]
    vs = [(0, 0, 1.10)] + [(r*math.cos(a), r*math.sin(a), .20 + math.sqrt(.81 - r*r))
                           for r in rr[1:] for a in [j*math.pi/48 for j in range(96)]]
    fs = [(0, 1 + j, 1 + (j+1) % 96)
          for j in range(96)] + [(1 + i*96 + j, 1 + (i+1)*96 + j, 1 + (i+1)*96 +
                                  (j+1) % 96, 1 + i*96 + (j+1) % 96) for i in range(39)
                                 for j in range(96)]
    dm.from_pydata(vs, [], fs)
    dm.polygons.foreach_set('use_smooth', [True]*len(fs))
    dm.materials.append(cornea)
    co = bpy.data.objects.new('Eye.' + n + '.cornea', dm)
    COL['Skin'].objects.link(co)
    co.parent = o
# ---- flesh
if 'Fibres' in S:
    F = np.load(R + '/flesh.npz')
    M = Mat('Flesh')
    idn = M.attr('mid')
    ten = M.attr('ten')
    gr = M.attr('gap')
    wn = M.n('TexWhiteNoise', noise_dimensions='1D', W=idn)
    red = M.mix(wn.outputs[0], (*lin('#7d1f1c'), 1), (*lin('#b04436'), 1))
    red = M.mix(
        M.n('MapRange', Value=gr, From_Min=0., From_Max=.22).outputs[0],
        (*lin('#3f0d0d'), 1), red)
    c = M.mix(ten, red, (*lin('#d9c4ac'), 1))
    flesh = M.end(
        M.n('BsdfPrincipled', Base_Color=c, Roughness=.38, Subsurface_Weight=.12,
            Subsurface_Scale=.03, Coat_Weight=.25, Coat_Roughness=.25))
    mesh('Flesh', F['v'], F['f'], 'Flesh', flesh, mid=F['w'].astype('f4'), ten=F['ten'],
         gap=F['g'])
    M = Mat('Fibre')
    wn = M.n('TexWhiteNoise', noise_dimensions='1D', W=M.attr('bk'))
    red = M.mix(wn.outputs[0], (*lin('#8a2622'), 1), (*lin('#c4584a'), 1))
    c = M.mix(M.attr('pt'), red, (*lin('#e6d5c0'), 1))
    c = M.n('HueSaturation', Value=M.math('ADD', .72, M.math('MULTIPLY', M.attr('rnd'),
                                                             .5)), Color=c).outputs[0]
    hair('Fibres', S['Fibres'], 'Flesh',
         M.end(M.n('BsdfPrincipled', Base_Color=c, Roughness=.35)), .0085, .0035,
         **g('Fibres'))
# ---- bones
B = np.load(R + '/adult-bones.npz')

def bm(n, h, ro, sp=0.):
    M = Mat(n)
    ns = M.n('TexNoise', Scale=16., Detail=6.)
    c = M.mix(M.math('MULTIPLY', ns.outputs[0], .55), (*lin(h), 1),
              (*lin('#b79a6c'), 1)) if sp else (*lin(h), 1)
    return M.end(
        M.n('BsdfPrincipled', Base_Color=c, Roughness=ro, Subsurface_Weight=.08,
            Subsurface_Scale=.02))

ivory, cart, tooth, claw = bm('Bone', '#efd9a8', .45,
                              1), bm('Cartilage', '#a9c0cc', .4), bm(
                                  'Tooth', '#f6f1e4', .2), bm('Claw', '#cdb692', .25)
for n in sorted(k[:-2] for k in B.files if k.endswith('|v')):
    mesh(
        n, B[n + '|v'], B[n + '|f'], 'Bones', cart if n.startswith('Cartilage') else
        tooth if n.startswith('Teeth') else claw if n.startswith('Claw') else ivory)
# ---- studio
M = Mat('Backdrop')
wall = M.end(M.n('BsdfPrincipled', Base_Color=(*lin(WALL), 1), Roughness=.9))
prof = [(-14, 0), (6, 0)] + [(6 + 4*math.sin(a), 4 - 4*math.cos(a))
                             for a in np.linspace(0, math.pi/2, 16)[1:]] + [(10, 18)]

def light(n, loc, at, size, watt, col):
    l = bpy.data.lights.new(n, 'AREA')
    l.size = size
    l.energy = watt
    l.color = col
    o = bpy.data.objects.new(n, l)
    o.location = loc
    o.rotation_euler = (Vector(at) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    COL['Studio'].objects.link(o)
    o.parent = rig
    return o

rig = bpy.data.objects.new('LightRig', None)
COL['Studio'].objects.link(rig)
fc = cornea.node_tree.driver_add('nodes["RigAz"].outputs[0].default_value')
fc.driver.type = 'SUM'
vr_ = fc.driver.variables.new()
vr_.type = 'TRANSFORMS'
vr_.targets[0].id = rig
vr_.targets[0].transform_type = 'ROT_Z'
vr_.targets[0].transform_space = 'WORLD_SPACE'  # the mirrored window turns with the lamps
v = np.array([(x, y, z) for y, z in prof for x in (-22, 22)], float)/K
f = np.array([
    t for i in range(len(prof) - 1)
    for t in ((2*i, 2*i + 1, 2*i + 3), (2*i, 2*i + 3, 2*i + 2))
])
sw = mesh('Sweep', v, f, 'Studio', wall)
sw.parent = rig
light('Key', (-4.5, -6, 7), (0, 0, 2), 3.2, 880, (1, .95, .89))
light('Fill', (6, -5, 3), (0, 0, 2), 5, 300, (.92, .96, 1))
light('RimL', (-4, 4.5, 5.5), (0, 0, 2.4), 1.8, 92, (1, .90, .78))
light('RimR', (4.5, 4, 5), (0, 0, 2.4), 1.8, 62, (1, .93, .84))
cat_ = light('Catch', (-3.4, -9.0, 6.6), (0, -2.3, 3.1), 2.5, 560, (1, .98, .95))
cat_.data.shape = 'DISK'
# the domes see only this lamp, everything else sees all lamps but it. The window one sees in the eye is not a lamp: pane() draws it in the cornea
only = bpy.data.collections.new('Domes')
rest = bpy.data.collections.new('Not the domes')
for q in 'LR':
    dome = bpy.data.objects[f'Eye.{q}.cornea']
    only.objects.link(dome)
    rest.objects.link(dome)
for c in rest.collection_objects:
    c.light_linking.link_state = 'EXCLUDE'
for n in ('Key', 'Fill', 'RimL', 'RimR'):
    bpy.data.objects[n].light_linking.receiver_collection = rest
cat_.light_linking.receiver_collection = only

w = bpy.data.worlds.new('W')
sc.world = w
w.use_nodes = True
w.node_tree.nodes['Background'].inputs[0].default_value = (.80, .80, .80, 1)
w.node_tree.nodes['Background'].inputs[1].default_value = .45
w.cycles_visibility.glossy = False  # the room behind the camera is dark: pupils stay black
sc.render.engine = 'CYCLES'
sc.view_settings.view_transform = 'AgX'
sc.view_settings.look = 'AgX - Medium High Contrast'
sc.cycles.use_denoising = True
sc.cycles.transparent_max_bounces = 24
# glass skin for the X-ray
M = Mat('Glass skin')
lw = M.n('LayerWeight', Blend=.35)
rp = M.n('ValToRGB', Fac=lw.outputs['Facing'])
e = rp.color_ramp
e.elements[0].position, e.elements[0].color = .25, (.02, .02, .02, 1)
e.elements[1].color = (.60, .60, .60, 1)
tr = M.n('BsdfTransparent', Color=(.93, .96, .99, 1))
p = M.n('BsdfPrincipled', Base_Color=(*lin('#7ea6d6'), 1), Roughness=.3,
        Emission_Color=(*lin('#8fbdf0'), 1), Emission_Strength=.25)
x = M.n('MixShader', Fac=rp.outputs[0])
M.t.links.new(tr.outputs[0], x.inputs[1])
M.t.links.new(p.outputs[0], x.inputs[2])
gl = M.end(x)
gl.use_fake_user = True
bare.use_fake_user = True
under.use_fake_user = True
for n in ('Flesh', 'Bones'):
    COL[n].hide_render = COL[
        n].hide_viewport = True  # opens on the finished cat; tick the other layers on in the outliner
cam = bpy.data.objects.new('Cam', bpy.data.cameras.new('Cam'))
sc.collection.objects.link(cam)
sc.camera = cam
az = math.radians(38)
at = Vector((0, -.05, 1.95))
cam.location = (math.sin(az)*15, -math.cos(az)*15, 3.1)
cam.rotation_euler = (at - cam.location).to_track_quat('-Z', 'Y').to_euler()
cam.data.lens = 85
rig.rotation_euler = (0, 0, az)
sc.render.resolution_x, sc.render.resolution_y = 1500, 1200
sc.cycles.samples = 96
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1], compress=False)
print('SAVED', sys.argv[-1], len(COL['Bones'].objects), 'bone objects')
