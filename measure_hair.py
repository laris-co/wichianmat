"""measure_hair.py <gait|run> <picture 0 to 26> ...: how many hair tips sink under the skin while the cat moves, place by place (every 14th hair)"""
import sys, os, time, importlib, numpy as np

sys.path.insert(0, os.getcwd())
from scipy.spatial import cKDTree as KD
from comb import Comb, normals

G = importlib.import_module(sys.argv[1])
fr = [float(x) for x in sys.argv[2:]]
Z = np.load('skin.npz')
v, f = Z['v'], Z['f']
S = np.load('strands.npz')
NO = int(S['nouter'])
W = np.load('weights.npz')
b = [W['body|' + c] for c in 'riwu']
k = np.arange(0, NO, 14)
W2 = {f'Fur|{c}': W[f'Fur|{c}'][k] for c in 'riwuq'}
H = S['Fur'][:NO*6].reshape(-1, 6, 3)[k].reshape(-1, 3)
C = Comb(G, v, f, W2)
r = W2['Fur|r']

def under(V, H):
    N = normals(V, f)
    d, j = KD(V).query(H[:, -1], workers=-1)
    return ((H[:, -1] - V[j])*N[j]).sum(1)

for x in fr:
    V = G.move(v, *b, x)
    t = time.time()
    P = C(H, x, V)
    t = time.time() - t
    h = under(V, P.reshape(-1, 6, 3))
    bad = h < -.005
    z = []
    for nm, m in (('front legs', (r[:, 2] < 17) & (r[:, 1] < -3)),
                  ('hind legs', (r[:, 2] < 17) & (r[:, 1] > 6)),
                  ('shoulder', (r[:, 2] >= 17) & (r[:, 1] < -3) & (r[:, 1] > -14)),
                  ('thigh and rump', (r[:, 2] >= 17) & (r[:, 1] > 6) & (r[:, 1] < 17)),
                  ('tail', r[:, 1] >= 17.5), ('neck and head', r[:, 1] <= -14)):
        z.append('%s %.1f' % (nm, 100*bad[m].mean()))
    print(f'{sys.argv[1]} {x:g} combed: {100*bad.mean():.2f} % under the skin;',
          ', '.join(z), '; tip height middle %.3f' % np.median(h))
