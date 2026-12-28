"""hair_numbers.py: the coat in numbers, place by place: hairs, length, thickness, darkness"""
import os
import numpy as np

here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = np.load(os.path.join(here, 'strands.npz'))
n = int(S['nouter'])
H, dark, rad = S['Fur'].reshape(-1, 6, 3), S['Fur|pt'], S['Fur|rad']
BASE = .0016                                                               # cm: half the width of a hair at its root (scene.py, HR)
print('%d hairs on the body: %d outer, %d undercoat, 6 points each' % (len(H), n, len(H) - n))
print('ears %d and %d, whiskers %d' % (len(S['EarL|pt']), len(S['EarR|pt']), len(S['Whiskers|rad'])))
r = H[:n, 0]
x, y, z = r.T
length = np.linalg.norm(np.diff(H[:n], axis=1), axis=2).sum(1)*10          # cm -> mm
places = {'nose bridge and muzzle': (y < -19) & (z > 26), 'cheek and crown': (y < -14.5) & (y > -19) & (z > 27),
          'breast': (y < -12) & (z < 24) & (z > 17), 'back': (z > 27) & (y > -6) & (y < 10),
          'flank': (np.abs(x) > 3.6) & (y > -4) & (y < 7) & (z > 16) & (z < 25), 'belly': (z < 17) & (y > -3) & (y < 7),
          'hind leg': (z < 12) & (y > 5) & (z > 3), 'paws': z < 2.5, 'tail': y > 17.5}
print('%-24s %9s %12s %16s %10s' % ('place', 'hairs', 'length mm', 'thick 1/1000 mm', 'darkness'))
for k, m in places.items():
    print('%-24s %9d %12.1f %16.1f %10.2f' % (k, m.sum(), np.median(length[m]), np.median(rad[:n][m])*2*BASE*10000, np.median(dark[:n][m])))
