"""open_glb.py (Blender): opens a .glb the way anybody would and says what arrived.   ./blender.sh --factory-startup --python tries/open_glb.py -- game/siamese.glb"""
import bpy, sys

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=sys.argv[-1])
D = bpy.data
rig = next(o for o in D.objects if o.type == 'ARMATURE')
skin = [o for o in D.objects if o.parent == rig and o.type == 'MESH']
print('opened:', ', '.join(f'{o.name} {len(o.data.polygons)} triangles' for o in skin), '|',
      len(rig.data.bones), 'joints |', ' '.join(sorted(a.name for a in D.actions)))
