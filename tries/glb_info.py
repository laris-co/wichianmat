"""glb_info.py <file.glb>: open a game model with nothing but the standard library and say what is in it"""
import json
import os
import struct
import sys

raw = open(sys.argv[1], 'rb').read()
magic, version, size = struct.unpack('<4sII', raw[:12])
n = struct.unpack('<I', raw[12:16])[0]
G = json.loads(raw[20:20 + n])
A = G['accessors']
print(magic.decode(), 'version', version, '%.2f MB' % (size/1e6), '| needs extensions:', G.get('extensionsRequired', 'none'))
P = [p for m in G['meshes'] for p in m['primitives']]
print('triangles', sum(A[p['indices']]['count'] for p in P)//3, '| points', sum(A[p['attributes']['POSITION']]['count'] for p in P))
print('per point:', ', '.join(sorted({a for p in P for a in p['attributes']})))
print('joints', len(G['skins'][0]['joints']), '| materials', len(G['materials']), '| pictures', [i['mimeType'] for i in G['images']])
lo, hi = [[f([A[p['attributes']['POSITION']][k][i] for p in P]) for i in range(3)] for k, f in (('min', min), ('max', max))]
print('size in metres: wide %.3f, high %.3f, long %.3f, lowest point %.4f' % (hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], lo[1]))
for a in G['animations']:
    t = max(A[s['input']]['max'][0] for s in a['samplers'])
    print('  clip %-8s %5.2f s, %d tracks' % (a['name'], t, len(a['channels'])))
