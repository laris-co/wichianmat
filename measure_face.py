"""our face against real Thai / old-style Siamese (ranges read from photos), seen from straight in front, lengths as a share of the head width with fur"""
import numpy as np, sys

sys.path.insert(0, '.')
from layout import *
import headform as HF, eyeplace as E

Z = np.load('skin.npz')
q = tohead(Z['v'])
fur = .22/HS
k = (q[:, 1] > .3) & (q[:, 1] < 5.5) & (Z['v'][:, 2] > 27)
W = 2*(np.abs(q[k][:, 0]).max() + fur)

def say(n, x, lo, hi, m=None):
    print(f"{'ok ' if lo<=x<=hi else '-> '}{n:34s}{x:6.3f}   real {lo}-{hi}" +
          (f' (middle {m})' if m else ''))

print('head width with fur', round(W*HS, 2), 'cm')
a, up, ww = E.eyeframe(1)
c = A(E.EX, E.EF, E.EU)
P = lambda U, V: c + E.ray(np.array([U]), np.array([V]), 1)[0]*E.ER
i, o = P(-E.HALF, 0), P(E.HALF, 0)
hi, lo = E.rims(np.linspace(-E.HALF, E.HALF, 99), 1)
t, b = P(0, hi.max()), P(0, lo.min())
say('eye width', (o[0] - i[0])/W, .14, .19, .16)
say('eye height / width',
    np.linalg.norm((t - b)[[0, 2]])/np.hypot(o[0] - i[0], o[2] - i[2]), .55, .80)
say('between the eye centres', 2*E.EX/W, .37, .43, .40)
say('face outside the eye', .5 - o[0]/W, .18, .24, .21)
say('slant, degrees', np.degrees(np.arctan2(o[2] - i[2], o[0] - i[0])), 19, 36, 28)
say('between the inner corners / eye width', 2*i[0]/(o[0] - i[0]), 1.0, 1.6)
ev = tohead(Z['earLv'])
n = len(ev) // 2
G = ev[:n].reshape(HF.EARN, HF.EARM, 3)[9:]  # the foot below is hidden inside the head
D = None
from scipy.spatial import cKDTree

hd = cKDTree(q[k | ((q[:, 1] > -2) & (Z['v'][:, 2] > 27))])
s = np.array([[np.linalg.norm(hd.query(p)[0]) for p in r] for r in G[::2, ::2]])
tip = G[np.unravel_index(G[..., 2].argmax(), G.shape[:2])]
S = G[::2, ::2]
free = (s > .22)
L = []  # where the ear leaves the head
for col in (1, -2):
    r = S[:, col]
    f = free[:, col]
    j = np.nonzero(f)[0][0] if f.any() else 0
    L.append(r[j])
L = sorted(L, key=lambda p: abs(p[0]))
inn, out = L
base = np.linalg.norm((out - inn)[[0, 2]])
mid = (inn+out)/2
H = np.linalg.norm((tip - mid)[[0, 2]])
say('ear height', H/W, .36, .47, .41)
say('ear base / height', base/H, .79, 1.14)
say('between the inner ear feet', 2*abs(inn[0])/W, .30, .50, .38)
say('outer ear foot above the eyes', (out[2] - E.EU)/W, .06, .16, .10)
say('crown above the eyes', (q[k][:, 2].max() - E.EU)/W, .28, .42)
print('tips apart', round(2*abs(tip[0])/W, 2), ' ear lean',
      round(float(np.degrees(np.arctan2(tip[0] - mid[0], tip[2] - mid[2]))), 1),
      'degrees (real about 30)')
