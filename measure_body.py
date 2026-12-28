"""our standing cat from the side against real ones (ranges read from side photos), as a share of the shoulder height with fur"""
import numpy as np, sys

sys.path.insert(0, '.')
from layout import *
import headform as HF

Z = np.load('skin.npz')
v = Z['v'].astype(float)
fur = .30
x, y, z = v.T
G = .05
S = z[(y > -11.5) & (y < -8.5)].max() + fur
print('shoulder height with fur', round(S, 2), 'cm   top of head', round(z[y < -10].max(), 1),
      ' ears', round(max(Z['earLv'][:, 2].max(), Z['earRv'][:, 2].max()), 1))

def say(n, a, lo, hi, m=None):
    print(f"{'ok ' if lo<=a<=hi else '-> '}{n:40s}{a:6.3f}   real {lo}-{hi}" +
          (f' (middle {m})' if m else ''))

def depth(sel, zz,
          h=.25):  # front-to-back depth and side-to-side width of a leg at a height
    k = sel & (np.abs(z - zz) < h)
    return np.ptp(y[k]) + 2*fur*.6, np.ptp(x[k]) + 2*fur*.6

fl = (y < -4) & (x > .2) & (z < 15)
hl = (y > 3) & (x > .2) & (z < 15)
for nm, sel, L in (('foreleg', fl,
                    ((11.5, 'below the elbow', .128, .17), (8.5, 'mid forearm', .104, .135),
                     (4.2, 'wrist', .082, .106))), ('hind leg', hl, ((3.6, 'hind foot',
                                                                      .088, .125), ))):
    for h, n, lo, hi in L:
        d, w = depth(sel, h)
        say(n + ' depth', d/S, lo, hi)
        print('      width from the front', round(w/d, 2), 'of its depth')
k = fl & (z < 1.6)
say('fore paw length', (np.ptp(y[k]) + .2)/S, .142, .165)
a = depth(fl, 8.5)[1]
say('fore paw width / forearm width', (np.ptp(x[k]) + .2)/a, 1.09, 1.37)
tr = (z > 13) & (np.abs(x) < 4.5)
bot = lambda c: z[(np.abs(y - c) < .5) & (np.abs(x) < 1.0) & (z > 10)].min() - fur
top = lambda c: z[(np.abs(y - c) < .5) & (np.abs(x) < 1.0)].max() + fur
ch = top(-7) - bot(-7)
say('chest depth', ch/S, .45, .56, .525)
say('flank depth / chest depth', (top(9.5) - bot(9.5))/ch, .93, 1.05)
q = tohead(v)
nose = v[q[:, 1].argmax()]
e = Z['earLv']
foot = e[(np.abs(Z['earLi'][:, 0] - .12) < .03) & (Z['earLi'][:, 2] > .9)].mean(0)
say('head: nose tip to ear rear foot', np.linalg.norm((nose - foot)[1:])/S, .33, .44, .38)
