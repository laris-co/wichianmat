"""first_view.py: first.npz with a coat of short hairs -> first.png.   ./blender.sh --factory-startup --python first_view.py -- first.png 200000"""
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[sys.argv.index('--') + 1:]
OUT, HAIRS = args[0], int(args[1])
Z = np.load(HERE + '/first.npz')
v, f, n, dark = Z['v']*.1, Z['f'], Z['n'], Z['dark']              # 1 unit in Blender = 10 cm
rng = np.random.default_rng(1)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

def material(name, rough):
    """colour comes from the attribute `dark`: cream where it is 0, seal brown where it is 1"""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nodes, link = m.node_tree.nodes, m.node_tree.links.new
    a, ramp = nodes.new('ShaderNodeAttribute'), nodes.new('ShaderNodeValToRGB')
    a.attribute_name = 'dark'
    ramp.color_ramp.elements[0].color = (.80, .66, .50, 1)
    ramp.color_ramp.elements[1].color = (.030, .017, .011, 1)
    b = nodes['Principled BSDF']
    b.inputs['Roughness'].default_value = rough
    link(a.outputs['Fac'], ramp.inputs['Fac'])
    link(ramp.outputs['Color'], b.inputs['Base Color'])
    return m

def add(name, data, mat):
    o = bpy.data.objects.new(name, data)
    scene.collection.objects.link(o)
    data.materials.append(mat)
    return o

skin = bpy.data.meshes.new('skin')
skin.from_pydata(v.tolist(), [], f.tolist())
skin.attributes.new('dark', 'FLOAT', 'POINT').data.foreach_set('value', dark.astype('f4'))
skin.polygons.foreach_set('use_smooth', [True]*len(f))
add('skin', skin, material('skin', .8))

# hairs: a random place on a random face (big faces get more), leaning back and down like a real coat
a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
i = rng.choice(len(f), HAIRS, p=area/area.sum())
s, t = np.sqrt(rng.random(HAIRS))[:, None], rng.random(HAIRS)[:, None]
mix = lambda x: x[f[i, 0]]*(1 - s) + x[f[i, 1]]*(s*(1 - t)) + x[f[i, 2]]*(s*t)
root, up, shade = mix(v), mix(n), mix(dark[:, None])[:, 0]
back = np.array([0, .55, -.85]) + rng.normal(0, .16, (HAIRS, 3))
back -= up*(back*up).sum(1)[:, None]
back /= np.linalg.norm(back, axis=1)[:, None] + 1e-9
length = (.105 - .060*shade)*rng.uniform(.7, 1.15, HAIRS)
length *= np.clip((root[:, 1] + .82)/.25, .25, 1)                 # short on the muzzle
step = np.linspace(0, 1, 4)[None, :, None]
points = root[:, None] + length[:, None, None]*(step*(back*.86)[:, None] + (step*.55 - step**2*.28)*up[:, None])
hair = bpy.data.hair_curves.new('coat')
hair.add_curves([4]*HAIRS)
hair.points.foreach_set('position', points.astype('f4').ravel())
hair.points.foreach_set('radius', np.tile(np.array([.0016, .0015, .0011, .0003], 'f4'), HAIRS))
hair.attributes.new('dark', 'FLOAT', 'CURVE').data.foreach_set('value', shade.astype('f4'))
add('coat', hair, material('hair', .5))

for e in Z['eyes']*.1:                                            # a blue ball with a black pupil; the glint is a lamp
    for size, move, colour in ((.088, 0, (.10, .30, .72, 1)), (.047, .050, (.002, .002, .003, 1))):
        w = Vector((np.sign(e[0])*.02 - .12, -1, .0)).normalized()
        bpy.ops.mesh.primitive_uv_sphere_add(radius=size, location=Vector(e) + w*move, segments=48, ring_count=24)
        o = bpy.context.object
        bpy.ops.object.shade_smooth()
        m = bpy.data.materials.new('eye')
        m.use_nodes = True
        m.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = colour
        m.node_tree.nodes['Principled BSDF'].inputs['Roughness'].default_value = .06
        o.data.materials.append(m)
bpy.ops.mesh.primitive_uv_sphere_add(radius=.034, location=(0, -.905, 2.235))
bpy.context.object.scale = (1.25, .7, .85)
bpy.context.object.data.materials.append(m)

world = scene.world = bpy.data.worlds.new('w')
world.use_nodes = True
world.node_tree.nodes['Background'].inputs['Color'].default_value = (.80, .76, .70, 1)
world.node_tree.nodes['Background'].inputs['Strength'].default_value = .8
# the room is one sheet of paper: floor, then a round bend up into the wall, so there is no line behind the cat
bend = [(-20, 0), (6, 0)] + [(6 + 6*np.sin(q), 6 - 6*np.cos(q)) for q in np.linspace(.1, np.pi/2, 16)] + [(12, 30)]
sheet = bpy.data.meshes.new('room')
sheet.from_pydata([(x, y, z) for y, z in bend for x in (-30, 30)], [], [(2*k, 2*k + 1, 2*k + 3, 2*k + 2) for k in range(len(bend) - 1)])
sheet.polygons.foreach_set('use_smooth', [True]*len(sheet.polygons))
paper = bpy.data.materials.new('paper')
paper.use_nodes = True
paper.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (.80, .74, .66, 1)
paper.node_tree.nodes['Principled BSDF'].inputs['Roughness'].default_value = .9
add('room', sheet, paper)

def lamp(place, size, watts, colour):
    d = bpy.data.lights.new('lamp', 'AREA')
    d.size, d.energy, d.color = size, watts, colour
    o = bpy.data.objects.new('lamp', d)
    o.location = place
    o.rotation_euler = (Vector((0, 0, 1.4)) - Vector(place)).to_track_quat('-Z', 'Y').to_euler()
    scene.collection.objects.link(o)

lamp((-4, -5, 5), 3, 560, (1, .95, .88))                          # key lamp, front left
lamp((3.5, 4, 4), 2, 380, (1, .90, .78))                          # rim lamp, behind
camera = bpy.data.objects.new('camera', bpy.data.cameras.new('camera'))
camera.data.lens = 85
camera.location = (-2.6, -8.6, 2.3)
camera.rotation_euler = (Vector((.12, 0, 1.38)) - camera.location).to_track_quat('-Z', 'Y').to_euler()
scene.collection.objects.link(camera)
scene.camera = camera

scene.render.engine = 'CYCLES'
scene.cycles.samples = 48
scene.cycles.use_denoising = True
try:
    p = bpy.context.preferences.addons['cycles'].preferences
    p.compute_device_type = 'METAL'
    p.get_devices()
    for d in p.devices:
        d.use = True
    scene.cycles.device = 'GPU'
except Exception as e:
    print('no GPU, the processor does it:', e)
scene.view_settings.view_transform = 'AgX'
scene.render.resolution_x, scene.render.resolution_y = 900, 1000
scene.render.filepath = os.path.abspath(OUT)
bpy.ops.render.render(write_still=True)
print('FIRST', OUT, HAIRS, 'hairs')
