"""clay.py (Blender): the bare skin from six sides, grey, without fur -> six small pictures"""
import bpy, numpy as np, sys, os
from mathutils import Vector

R = os.path.dirname(os.path.abspath(__file__))
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
Z = np.load(R + '/skin.npz')

def M(n, v, f, c):
    me = bpy.data.meshes.new(n)
    me.from_pydata((v*.1).tolist(), [], f.tolist())
    me.polygons.foreach_set('use_smooth', [True]*len(me.polygons))
    o = bpy.data.objects.new(n, me)
    o.color = (*c, 1)
    sc.collection.objects.link(o)
    return o

M('Skin', Z['v'], Z['f'], (.80, .72, .62))
[M('ear' + k, Z[f'ear{k}v'], Z[f'ear{k}f'], (.6, .48, .42)) for k in 'LR']
for e in Z['eye']:
    bpy.ops.mesh.primitive_uv_sphere_add(radius=float(Z['er'])*.1, location=(e*.1).tolist(),
                                         segments=48, ring_count=24)
    o = bpy.context.object
    o.color = (.2, .45, .9, 1)
    bpy.ops.object.shade_smooth()
sc.render.engine = 'BLENDER_WORKBENCH'
s = sc.display.shading
s.light = 'STUDIO'
s.show_cavity = True
s.show_shadows = True
s.color_type = 'OBJECT'
sc.world = bpy.data.worlds.new('w')
cam = bpy.data.objects.new('c', bpy.data.cameras.new('c'))
sc.collection.objects.link(cam)
sc.camera = cam
cam.data.type = 'ORTHO'
sc.render.resolution_x, sc.render.resolution_y = 900, 700
for nm, d, sz, at in (('side', (1, 0, 0), 6.9, (0, .15, 2.05)), ('quarter', (.62, -.78, .2),
                                                                 5.6, (0, -.2, 1.9)),
                      ('back', (.7, .7, .35), 6, (0, .3, 2)), ('front', (0, -1, .05), 4.6,
                                                               (0, 0, 1.9)),
                      ('face', (.0, -1, -.05), 1.75,
                       (0, -2.4, 3.05)), ('face3', (.7, -.7, .05), 1.75, (0, -2.4, 3.05))):
    d = Vector(d)
    cam.location = Vector(at) + d*20
    cam.rotation_euler = (-d).to_track_quat('-Z', 'Y').to_euler()
    cam.data.ortho_scale = sz
    sc.render.filepath = f'{R}/out/clay-{nm}.png'
    bpy.ops.render.render(write_still=True)
