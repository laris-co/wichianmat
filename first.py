"""first.py: a small sitting cat, soft clay from a handful of balls and chains -> first.npz.   python first.py"""
import numpy as np
from scipy.ndimage import gaussian_filter
from sdf import Clay, normals, taubin

clay = Clay((-9, -13, -.6), (9, 15, 30), .16)      # a box of 1.6 mm cells, in centimetres
L, R = 1, -1

# trunk: one long pear from the hips to the neck, each bead is (x, y, z, radius)
clay.chain([(0, 4.6, 6.0, 5.4), (0, 2.6, 9.5, 4.9), (0, -.4, 13.4, 3.9), (0, -2.2, 16.8, 2.9), (0, -3.0, 19.4, 2.5)], k=.6)
clay.ell((0, -3.4, 13.0), (2.9, 2.5, 3.8), k=1.6)                                     # breast
for s in (L, R):
    clay.chain([(s*3.4, 3.6, 5.6, 3.3), (s*4.4, .4, 4.4, 2.5), (s*4.0, -1.6, 2.4, 1.4)], k=1.2)    # thigh
    clay.chain([(s*3.9, 1.2, 1.0, .95), (s*3.9, -2.2, .9, .95), (s*3.9, -3.9, .75, .8)], k=.5)     # hind paw
    clay.chain([(s*2.0, -3.2, 11.0, 1.5), (s*1.7, -4.4, 6.0, 1.0), (s*1.6, -4.7, 2.0, .85)], k=.9)  # foreleg
    clay.ell((s*1.6, -5.4, .8), (1.05, 1.5, .85), k=.5)                               # fore paw
clay.chain([(0, 9.0, 2.0, 1.4), (4.6, 9.2, 1.1, 1.05), (7.4, 5.2, .95, .95), (7.2, .4, .9, .85)], k=.8)  # tail

# head: skull, muzzle, then the hollows for the eyes
clay.ell((0, -4.2, 22.8), (3.55, 3.6, 3.1), k=1.0)
clay.ell((0, -7.1, 21.7), (1.65, 1.9, 1.35), k=1.0)
for s in (L, R):
    clay.ell((s*2.3, -3.9, 22.0), (1.7, 2.1, 1.8), k=.8)                              # cheek
    clay.ell((s*1.72, -7.1, 23.2), (1.04, 1.0, .92), k=.3, cut=True)                  # eye hollow
    clay.chain([(s*2.2, -3.3, 24.9, 1.45), (s*2.9, -3.1, 26.6, .95), (s*3.35, -2.9, 28.4, .22)], k=.5, flat=((0, 1, .1), .42))
    clay.ell((s*2.75, -4.35, 26.1), (.72, .62, 1.35), k=.3, cut=True)                 # inside of the ear

clay.D = gaussian_filter(clay.D, .9)
v, f = clay.mesh()
v = taubin(v, f, 6)
v[:, 2] = np.maximum(v[:, 2], 0)
f = f if ((normals(v, f)*(v - v.mean(0))).sum(1).mean() > 0) else f[:, ::-1]          # faces look outward
n = normals(v, f)

# point colour, 0 cream to 1 dark: near the mask, the ears, the paws and the tail
near = lambda c, r0, r1: np.clip((r1 - np.linalg.norm(v - np.array(c), axis=1))/(r1 - r0), 0, 1)
dark = near((0, -8.2, 22.2), 2.2, 5.2)
for s in (L, R):
    dark = np.maximum(dark, near((s*3.1, -3.0, 27.4), 1.9, 3.2))
    dark = np.maximum(dark, np.clip((5.6 - v[:, 2])/3.4, 0, 1)*(np.abs(v[:, 0]) < 5.6)*(v[:, 1] < -1.9))
dark = np.maximum(dark, np.clip((v[:, 1] - 8.4)/1.4, 0, 1)*(v[:, 2] < 3.6))
dark = np.maximum(dark, np.clip((v[:, 0] - 5.9)/.8, 0, 1)*(v[:, 2] < 2.6))

np.savez('first.npz', v=v, f=f, n=n, dark=dark, eyes=np.array([(s*1.72, -5.95, 23.15) for s in (L, R)]))
print(len(v), 'points', len(f), 'faces', 'height %.1f cm' % v[:, 2].max())
