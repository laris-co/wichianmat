"""legs.py: the four long bones of our cat beside the mean of 37 measured cats (PMC11598937)"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from layout import J, HEAD, SPINE

real = {'hum': ('humerus', 10.1), 'rad': ('radius', 9.7), 'fem': ('femur', 10.8), 'tib': ('tibia', 11.4)}
bend = lambda a, b, c: np.degrees(np.arccos(np.dot(a - b, c - b)/np.linalg.norm(a - b)/np.linalg.norm(c - b)))
for k, (name, mean) in real.items():
    ours = np.linalg.norm(J['L'][k][1] - J['L'][k][0])
    print('%-8s joint to joint %5.2f cm   37 cats %5.1f cm   ratio %.2f' % (name, ours, mean, ours/mean))
for s in 'LR':
    a, b, c = J[s]['fem'][0], *J[s]['tib']
    d, e, g = J[s]['hum'][0], *J[s]['rad']
    print(s, 'knee opens to %.0f degrees, elbow to %.0f' % (bend(a, b, c), bend(d, e, g)))
print('neck joint %.1f cm above the floor, spine from there to the croup %.1f cm' %
      (HEAD[2], np.linalg.norm(np.diff(SPINE, axis=0), axis=1).sum()))
