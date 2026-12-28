"""showbones.py (Blender): the bare bones from a few sides, grey, to look at"""
import bpy, numpy as np, sys, math, os
from mathutils import Vector

R = os.path.dirname(os.path.abspath(__file__))
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
Z = np.load(R + '/adult-bones.npz')
for n in [k[:-2] for k in Z.files if k.endswith('|v')]:
    me = bpy.data.meshes.new(n)
    me.from_pydata((Z[n + '|v']*.1).tolist(), [], Z[n + '|f'].tolist())
    me.polygons.foreach_set('use_smooth', [True]*len(me.polygons))
    sc.collection.objects.link(bpy.data.objects.new(n, me))
sc.render.engine = 'BLENDER_WORKBENCH'
s = sc.display.shading
s.light = 'MATCAP'
s.show_cavity = True
s.color_type = 'SINGLE'
s.single_color = (.85, .78, .62)
sc.world = bpy.data.worlds.new('w')
s.background_type = 'VIEWPORT'
s.background_color = (.09, .1, .12)
cam = bpy.data.objects.new('c', bpy.data.cameras.new('c'))
sc.collection.objects.link(cam)
sc.camera = cam
cam.data.type = 'ORTHO'
sc.render.resolution_x, sc.render.resolution_y = 1300, 950
for nm, d, sz, at in (('side', (1, 0, 0), 6.7, (0, .15, 2.05)), ('quarter', (.6, -.8, .25),
                                                                 5.2, (0, -.3, 1.9)),
                      ('head', (.8, -.6, .12), 1.35, (0, -2.35, 2.95))):
    d = Vector(d)
    cam.location = Vector(at) + d*20
    cam.rotation_euler = (-d).to_track_quat('-Z', 'Y').to_euler()
    cam.data.ortho_scale = sz
    sc.render.filepath = f'{R}/out/bones-{nm}.png'
    bpy.ops.render.render(write_still=True)
