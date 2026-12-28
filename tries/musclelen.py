"""musclelen.py: how much the big limb muscles shorten while she walks, runs and jumps, and how much thicker that would make them
A muscle keeps its volume: shorter by s means wider by 1/sqrt(s). Sheets and straps (belly, tensor, sartorius) are left out:
the straight line between their two ends is no measure of them, they bend round the body. Needs viewer/flesh.* (./pack.sh)."""
import json, os, sys
import numpy as np

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, R)
import gait, jump, run

J = json.load(open(R + '/viewer/flesh.json'))
nv = J['nv']
p = np.frombuffer(open(R + '/viewer/flesh.bin', 'rb').read(), '<u2', nv*4).reshape(-1, 4)
p = p[:, :3]/65535*(J['hi'] - J['lo']) + J['lo']
S = np.frombuffer(open(R + '/viewer/fleshw.bin', 'rb').read(), 'u1').reshape(nv, 12)
bone, w, u = S[:, :4].astype(int), (S[:, 4:8]/255).astype('f4'), S[:, 8]/255
start = [b['v'] for b in J['bones']] + [nv]
ends = []
for a, b in zip(start, start[1:]):  # the two ends: the outer tenths along the long axis
    c = p[a:b] - p[a:b].mean(0)
    t = c@np.linalg.svd(c, full_matrices=False)[2][0]
    lo, hi = np.quantile(t, [.1, .9])
    ends.append((a + np.nonzero(t <= lo)[0], a + np.nonzero(t >= hi)[0]))


def length(P):
    return np.array([np.linalg.norm(P[x].mean(0) - P[y].mean(0)) for x, y in ends])


L0 = length(p)
f4 = p.astype('f4')
least = {k: np.min([length(G.move(f4, f4, bone, w, u, f))/L0 for f in range(n)], axis=0)
         for k, G, n in (('walk', gait, 26), ('run', run, 26), ('jump', jump, 52))}
print('shortest length against standing, in %      walk  run  jump   a 2 cm thick muscle gets thicker by')
for i, b in enumerate(J['bones']):
    if ', left' in b['e'] and any(k in b['e'] for k in ('Triceps', 'Biceps', 'Vastus', 'Gastroc', 'Semi')):
        s = [least[k][i] for k in least]
        print(f"{b['e']:42} {s[0]*100:4.0f} {s[1]*100:4.0f} {s[2]*100:5.0f}   {20*(1/np.sqrt(min(s)) - 1):.1f} mm")
