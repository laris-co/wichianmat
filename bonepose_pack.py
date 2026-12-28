"""bonepose_pack.py: where each bone goes when the cat sits, lies or sleeps -> viewer/pose-bones.json (12 numbers a bone, same order as skel.json)"""
import numpy as np, json

B = np.load('adult-bones.npz')
sg = json.load(open('bone-seg.json'))
nb = len(json.load(open('viewer/skel.json'))['bones'])
assert nb == len(sg)
O = {}
for ps, src in (('sit', 'sit'), ('lie', 'lie'), ('sleep', 'curl')):
    Q = np.load(src + '.npz')
    r = []
    er = []
    for n in sg:
        a, b = B[n + '|v'].astype(float), Q['b|' + n].astype(float)
        ca, cb = a.mean(0), b.mean(0)
        u, _, vt = np.linalg.svd((a - ca).T@(b-cb))
        D = np.diag([1, 1, np.sign(np.linalg.det(vt.T@u.T))])
        R = vt.T@D@u.T
        t = cb - R@ca
        er.append(np.linalg.norm(a@R.T + t - b, axis=1).max())
        r += [round(float(x), 4) for x in np.c_[R, t].T.ravel()]
    O[ps] = r
    k = int(np.argmax(er))
    print(ps, 'worst distance from the true place, cm', round(max(er), 2),
          list(sg)[k], '| bones off by over 2 mm:', sum(e > .2 for e in er))
json.dump(O, open('viewer/pose-bones.json', 'w'), separators=(',', ':'))
