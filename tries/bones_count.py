"""bones_count.py: how many bones the grown skeleton has, group by group"""
import collections
import os
import re
import numpy as np

here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = np.load(os.path.join(here, 'adult-bones.npz'))
names = [k[:-2] for k in B.keys() if k.endswith('|v')]
groups = {'C': 'neck', 'T': 'chest spine', 'L': 'loin spine', 'Sacrum': 'sacrum', 'Cd': 'tail', 'Chevron': 'under the tail',
          'Rib': 'ribs', 'Cartilage': 'rib cartilage', 'Sternum': 'breastbone', 'Skull': 'head', 'Mandible': 'head', 'Teeth': 'head'}
n = collections.Counter(groups.get(re.match(r'[A-Za-z]+', k)[0], 'legs and paws') for k in names)
for g, c in n.most_common():
    print('%-16s %3d' % (g, c))
print('%-16s %3d   (%d points, %d faces)' %
      ('all', len(names), sum(len(B[k + '|v']) for k in names), sum(len(B[k + '|f']) for k in names)))
