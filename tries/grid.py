"""grid.py: one ball of 3 cm in clay of four cell sizes: what a finer grid costs and what it gives"""
import os
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from sdf import Clay, taubin

for h in (.4, .2, .1, .05):
    t = time.time()
    clay = Clay((-4, -4, -4), (4, 4, 4), h)
    clay.ell((0, 0, 0), 3., k=.01)
    v, f = clay.mesh()
    v = taubin(v, f, 4)
    off = np.abs(np.linalg.norm(v, axis=1) - 3.)
    print('cell %.2f cm   %10d cells %6.1f MB   %7d points   largest error %.4f cm   %5.2f s' %
          (h, clay.D.size, clay.D.nbytes/1e6, len(v), off.max(), time.time() - t))
