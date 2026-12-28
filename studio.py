"""studio.py: the two rooms she is photographed in. use: import studio; studio.on('cream')
cream  a bright room: wall and floor warm and lighter than the coat, one big soft window to the side, light all around, so the dark points stand out
dusk   a dark blue-green wall far behind her: the pale coat glows, a light from behind draws the outline"""
import bpy, os

lin = lambda h: tuple(((int(h[i:i + 2], 16)/255 + .055)/1.055)**2.4 for i in (1, 3, 5))
ROOM = dict(
    cream=dict(wall='#f0e3d2', glow=1.0, Key=1500, Fill=330, RimL=120, RimR=90, world=.75,
               size=4.2), dusk=dict(wall='#23383d', glow=0., Key=2300, Fill=240, RimL=420,
                                    RimR=300, world=.50, size=3.8))

def on(room=None, **k):
    r = dict(ROOM[room or os.environ.get('ROOM', 'cream')])
    r.update(k)
    D = bpy.data
    e = os.environ.get
    r['wall'] = e('BACK', r['wall'])
    for n in ('Key', 'Fill', 'RimL', 'RimR'):
        D.objects[n].data.energy = float(e(n.upper(), r[n]))
    D.objects['Key'].data.size = float(e('SIZE', r['size']))
    bpy.context.scene.world.node_tree.nodes['Background'].inputs[1].default_value = float(
        e('WORLD', r['world']))
    m = D.materials['Backdrop']
    t = m.node_tree
    p = t.nodes['Principled BSDF']
    p.inputs['Base Color'].default_value = (*lin(r['wall']), 1)
    p.inputs['Emission Color'].default_value = (*lin(r['wall']), 1)
    g = t.nodes.get('Glow')
    if not g:  # far behind her the wall gives light of its own; round her feet it does not, so she keeps her shadow
        N, L = t.nodes.new, t.links.new
        g = N('ShaderNodeValue')
        g.name = 'Glow'
        q = N('ShaderNodeNewGeometry')
        s = N('ShaderNodeVectorMath')
        s.operation = 'MULTIPLY'
        s.inputs[1].default_value = (1, 1, .8)
        l = N('ShaderNodeVectorMath')
        l.operation = 'LENGTH'
        f = N('ShaderNodeMapRange')
        f.interpolation_type = 'SMOOTHSTEP'
        f.inputs['From Min'].default_value, f.inputs['From Max'].default_value = 3.0, 11.0
        x = N('ShaderNodeMath')
        x.operation = 'MULTIPLY'
        L(q.outputs['Position'], s.inputs[0])
        L(s.outputs[0], l.inputs[0])
        L(l.outputs['Value'], f.inputs['Value'])
        L(f.outputs[0], x.inputs[0])
        L(g.outputs[0], x.inputs[1])
        L(x.outputs[0], p.inputs['Emission Strength'])
    g.outputs[0].default_value = float(e('GLOW', r['glow']))
    return r
