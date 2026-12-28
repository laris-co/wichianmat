"""heat_render.py: blender-one siamese.blend --python heat_render.py -- <out.png> <samples> <percent> [side|face]
The skin without its coat, coloured by how warm heat.py says it is: deep blue 27 C, pale 33 C, orange 37 C and more. The same camera as render.py coat:side, so the two can lie on each other."""
import bpy, sys, os, math, numpy as np
from mathutils import Vector
R = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, R)
import studio, sharp
a = sys.argv[sys.argv.index('--') + 1:]
D, sc = bpy.data, bpy.context.scene
cp = bpy.context.preferences.addons['cycles'].preferences
cp.compute_device_type = 'METAL'
cp.get_devices()
[setattr(d, 'use', d.type == 'METAL') for d in cp.devices]
sc.cycles.device, sc.cycles.samples, sc.render.resolution_percentage = 'GPU', int(a[1]), int(a[2])
studio.on()
T = np.load(R + '/heat.npz')
lin = lambda h: tuple(((int(h[i:i + 2], 16)/255 + .055)/1.055)**2.4 for i in (1, 3, 5))
m = D.materials.new('Heat')
m.use_nodes = True
t = m.node_tree
p = t.nodes['Principled BSDF']
p.inputs['Roughness'].default_value = .62
at = t.nodes.new('ShaderNodeAttribute')
at.attribute_name = 'T'
mr = t.nodes.new('ShaderNodeMapRange')
mr.inputs['From Min'].default_value, mr.inputs['From Max'].default_value = 26., 38.
cr = t.nodes.new('ShaderNodeValToRGB')
e = cr.color_ramp.elements
e[0].position, e[0].color = 0., (*lin('#173a7a'), 1)
e[1].position, e[1].color = 1., (*lin('#e8622a'), 1)
for q, c in ((.28, '#3f7fc4'), (.55, '#cfe0e6'), (.80, '#f7d9a4')):
    x = e.new(q)
    x.color = (*lin(c), 1)
t.links.new(at.outputs['Fac'], mr.inputs['Value'])
t.links.new(mr.outputs[0], cr.inputs[0])
t.links.new(cr.outputs[0], p.inputs['Base Color'])
for o, k in (('Body', 'T'), ('Ear.L', 'earL'), ('Ear.R', 'earR')):
    me = D.objects[o].data
    me.attributes.new('T', 'FLOAT', 'POINT').data.foreach_set('value', T[k].astype('f4'))
    me.materials[0] = m
for c, h in (('Coat', 1), ('Skin', 0), ('Flesh', 1), ('Bones', 1)):
    D.collections[c].hide_render = bool(h)
    D.collections[c].hide_viewport = False
for o in D.collections['Skin'].objects:
    o.hide_render = False
V = dict(side=(90, 2.6, 17, 80, (0, .20, 2.02), 1600, 1100), face=(8, 3.0, 8, 115, (0, -2.0, 3.0), 1200, 1200))
az, h, dist, lens, at_, w, hh = V[a[3] if len(a) > 3 else 'side']
az, at_ = math.radians(az), Vector(at_)
cam = sc.camera
cam.location = Vector((math.sin(az)*dist, -math.cos(az)*dist, h))
cam.rotation_euler = (at_ - cam.location).to_track_quat('-Z', 'Y').to_euler()
cam.data.lens, cam.data.clip_end = lens, 200
cam.data.dof.use_dof = False
D.objects['LightRig'].rotation_euler = (0, 0, az)
sc.render.resolution_x, sc.render.resolution_y = w, hh
sc.render.film_transparent = False
sc.render.filepath = a[0]
sharp.on(sc)
bpy.ops.render.render(write_still=True)
print('HEAT', a[0])
