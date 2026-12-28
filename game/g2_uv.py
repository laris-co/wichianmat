"""g2_uv.py (Blender): lays the parts of game/mesh.npz flat along the cuts. blender-one --factory-startup --python game/g2_uv.py  -> game/uv.npz (one u,v for every corner)"""
import bpy, numpy as np, os, time

t0 = time.time()
R = os.path.dirname(os.path.abspath(__file__))
Z = np.load(R + '/mesh.npz')
v, f, part, seam, names = [Z[k] for k in ('v', 'f', 'part', 'seam', 'names')]
me = bpy.data.meshes.new('Cat')
me.from_pydata([tuple(map(float, x)) for x in v], [], [tuple(map(int, x)) for x in f])
ob = bpy.data.objects.new('Cat', me)
bpy.context.scene.collection.objects.link(ob)
bpy.context.view_layer.objects.active = ob
ob.select_set(True)
S = {tuple(map(int, e)) for e in seam}
k = 0
for e in me.edges:
    if tuple(sorted(e.vertices)) in S:
        e.use_seam = True
        k += 1
me.uv_layers.new(name='UVMap')
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.select_all(action='SELECT')
print('cuts', k, 'methods', [
    i.identifier for i in bpy.ops.uv.unwrap.get_rna_type().properties['method'].enum_items
])
bpy.ops.uv.unwrap(method='MINIMUM_STRETCH', iterations=60, margin=.001, fill_holes=False)
bpy.ops.uv.select_all(action='SELECT')
bpy.ops.uv.average_islands_scale()
bpy.ops.object.mode_set(mode='OBJECT')
uv = np.empty(len(me.loops)*2)
me.uv_layers[0].data.foreach_get('uv', uv)
uv = uv.reshape(-1, 3, 2)
GAIN = dict(head=1.75, trunk=.92, tail=.9, legFL=1.1, legFR=1.1, legHL=1.05, legHR=1.05,
            soleFL=.8, soleFR=.8, soleHL=.8, soleHR=.8, earLout=1.1, earLin=1.25,
            earRout=1.1, earRin=1.25)  # the face gets the most room on the map
A3 = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)/2
d1, d2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
A2 = (d1[:, 0]*d2[:, 1] - d1[:, 1]*d2[:, 0])/2
for i, n in enumerate(names):
    m = part == i
    if not m.any():
        continue
    s = np.sqrt(A3[m].sum()/max(abs(A2[m]).sum(), 1e-12))*GAIN[str(n)]*.01
    r = np.abs(A2[m])/np.maximum(A3[m], 1e-9)
    r /= np.median(r)
    print('%-8s %5d triangles  flipped %d  stretch: 5 %% %.2f, 95 %% %.2f' %
          (n, m.sum(), int((np.sign(A2[m]) != np.sign(np.median(
              A2[m]))).sum()), *np.quantile(r, [.05, .95])))
    c = uv[m].reshape(-1, 2).mean(0)
    uv[m] = (uv[m] - c)*s + c
me.uv_layers[0].data.foreach_set('uv', uv.ravel())
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.uv.select_all(action='SELECT')
bpy.ops.uv.pack_islands(udim_source='CLOSEST_UDIM', rotate=True, rotate_method='ANY',
                        scale=True, merge_overlap=False, margin_method='FRACTION',
                        margin=.0035, shape_method='CONCAVE')
bpy.ops.object.mode_set(mode='OBJECT')
me.uv_layers[0].data.foreach_get('uv', (q := np.empty(len(me.loops)*2)))
uv = q.reshape(-1, 3, 2)
d1, d2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
print('map filled %.0f %%' % (100*np.abs(d1[:, 0]*d2[:, 1] - d1[:, 1]*d2[:, 0]).sum()/2),
      'range',
      uv.min().round(3),
      uv.max().round(3))
np.savez(R + '/uv.npz', uv=uv)
print('UV done', round(time.time() - t0, 1), 's')
