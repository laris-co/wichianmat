"""seam.py: how sharply the skin bends where the head is sewn to the body, against the skin around it"""
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
from body import NN, NP

Z = np.load('skin.npz')
v, f = Z['v'].astype(float), Z['f'].astype(np.int64)
n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
edges = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
face = np.tile(np.arange(len(f)), 3)
order = np.lexsort((edges[:, 1], edges[:, 0]))
edges, face = edges[order], face[order]
i = np.flatnonzero((edges[1:] == edges[:-1]).all(1))              # an edge that two triangles share
bend = np.degrees(np.arccos(np.clip((n[face[i]]*n[face[i + 1]]).sum(1), -1, 1)))
middle = v[edges[i]].mean(1)
away = np.abs((middle - NP)@(NN/np.linalg.norm(NN)))
neck = (np.abs(middle[:, 0]) < 9) & (middle[:, 1] < -6) & (middle[:, 2] > 18) & (middle[:, 2] < 33)
for lo, hi in ((0, .1), (.1, .3), (.3, 1), (1, 2), (2, 3)):
    b = bend[neck & (away >= lo) & (away < hi)]
    print('%.1f to %.1f cm from the seam: %6d edges, bend 95 %% %.1f degrees, 99 %% %.1f' % (lo, hi, len(b), *np.quantile(b, [.95, .99])))
