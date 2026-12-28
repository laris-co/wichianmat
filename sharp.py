"""sharp.py: pictures in which single hairs stay. The smoothing filter for noise takes fur for noise and wipes it out.
Here every picture is rendered once and kept both ways: on the cat most of the unfiltered picture is used, on wall and floor the filtered one.
use: import sharp; sharp.on(scene, keep=.7)          keep 0 = all smoothed, 1 = nothing smoothed on the cat"""
import bpy, os

def on(sc, keep=None, colls=('Coat', 'Skin', 'Flesh', 'Bones')):
    keep = float(os.environ.get('KEEP', '.7')) if keep is None else keep
    vl = sc.view_layers[0]
    sc.cycles.use_denoising = keep < 1
    if keep <= 0 or keep >= 1:
        sc.use_nodes = False
        return
    vl.cycles.denoising_store_passes = True
    vl.use_pass_object_index = True
    for o in bpy.data.objects:
        o.pass_index = 0
    for c in colls:
        if c in bpy.data.collections:
            for o in bpy.data.collections[c].all_objects:
                o.pass_index = 0 if o.name.startswith(
                    'Eye') else 1  # the glassy eyes are better smooth
    sc.use_nodes = True
    t = sc.node_tree
    t.nodes.clear()
    n = t.nodes.new
    rl = n('CompositorNodeRLayers')
    rl.scene = sc
    m = n('CompositorNodeIDMask')
    m.index = 1
    m.use_antialiasing = True
    k = n('CompositorNodeMath')
    k.operation = 'MULTIPLY'
    k.inputs[1].default_value = keep
    x = n('CompositorNodeMixRGB')
    o = n('CompositorNodeComposite')
    l = t.links.new
    l(rl.outputs['IndexOB'], m.inputs[0])
    l(m.outputs[0], k.inputs[0])
    l(k.outputs[0], x.inputs[0])
    l(rl.outputs['Image'], x.inputs[1])
    l(rl.outputs['Noisy Image'], x.inputs[2])
    l(x.outputs[0], o.inputs[0])
