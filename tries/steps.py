"""steps.py: the walk in numbers: speed, how long each paw stands, how many paws stand at once, and how short the legs ever fall"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import gait as G

print('one cycle %d frames = %.2f s, stride %.0f cm, speed %.2f m/s' % (G.PERIOD, G.PERIOD/30, G.STRIDE, G.STRIDE/100/(G.PERIOD/30)))
name = {'hL': 'left hind ', 'fL': 'left fore ', 'hR': 'right hind', 'fR': 'right fore'}
down = {k: [] for k in name}
short = 0
for f in range(G.PERIOD):
    _, joints, s = G.pose(f)
    short = max(short, s)
    for k in name:
        down[k].append(joints[k][5])
for k, t in name.items():
    print(t, ''.join('█' if d else '·' for d in down[k]), '%d %% of the cycle on the floor' % (100*np.mean(down[k])))
n = np.sum([down[k] for k in name], 0)
print('paws on the floor at once:', dict(zip(*[a.tolist() for a in np.unique(n, return_counts=True)])), ' largest reach missed %.2f cm' % short)
