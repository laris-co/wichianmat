"""flesh_pack.py: outer muscles -> viewer/flesh.bin + flesh.json, same format as skel.py, one part per muscle and side (standing only; the parts are the outer surface, not whole muscles)"""
import numpy as np, json
import muscles as MU
from skel import thin

TH = dict(
    zip(MU.NAMES, [
        'กล้ามเนื้อขมับ', 'กล้ามเนื้อเคี้ยว', 'กล้ามเนื้อยกริมฝีปาก', 'กล้ามเนื้อรอบตา',
        'กล้ามเนื้ออ้าปาก', 'กล้ามเนื้ออกถึงกกหู', 'บ่า ส่วนคอ', 'กล้ามเนื้อไหล่ถึงแขน',
        'บ่า ส่วนสะบัก', 'กล้ามเนื้อยกสะบัก', 'บ่า ส่วนหลัง', 'ไหล่ ส่วนสะบักหลัง',
        'ไหล่ ส่วนข้าง', 'ไตรเซปส์ หัวยาว', 'ไตรเซปส์ หัวข้าง', 'ปีกหลัง', 'กล้ามเนื้ออก',
        'กล้ามเนื้ออก ส่วนท้าย', 'เฉียงท้องด้านนอก', 'กล้ามเนื้อหน้าท้อง', 'พังผืดหลัง',
        'สะโพก มัดกลาง', 'สะโพก มัดใหญ่', 'กล้ามเนื้อหางถึงต้นขา',
        'กล้ามเนื้อตึงพังผืดต้นขา', 'ซาร์ทอเรียส', 'ต้นขาด้านหน้า มัดนอก', 'ต้นขาด้านหลัง',
        'ต้นขาหลัง ส่วนใน', 'ต้นขาด้านใน', 'น่อง', 'เอ็นร้อยหวาย', 'หน้าแข้ง',
        'กล้ามเนื้อข้างน่อง', 'กล้ามเนื้องอนิ้วเท้า', 'ปลายแขน ด้านหัวแม่เท้า',
        'เหยียดข้อมือ', 'เหยียดนิ้ว', 'เหยียดข้อมือ ด้านนอก', 'งอข้อมือ ด้านนอก',
        'กล้ามเนื้อคว่ำและงอข้อมือ', 'เอ็นเท้าหน้า', 'เอ็นเท้าหลัง', 'กล้ามเนื้อหาง'
    ]))
assert len(TH) == 44
LO, HI = -45., 45.
F = np.load('flesh.npz')
v, f, w, gr = F['v'].astype(float), F['f'], F['w'], F['g']
# lift the flesh over bones that would stick out (cheek, jaw, shoulder blade, forearm)
import scipy.sparse as sp
from hug import Hug

B = np.load('adult-bones.npz')
e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
A = sp.coo_matrix(
    (np.ones(len(e)*2, 'f4'), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
    (len(v), )*2).tocsr()
A.data[:] = 1
A = sp.diags((1/np.maximum(1, np.asarray(A.sum(1)).ravel())).astype('f4'))@A
P = np.vstack([
    B[k] for k in B.files
    if k.endswith('|v') and not k.startswith(('Claw', 'Teeth', 'Phalanx', 'Metat', 'Metac',
                                              'Sesam', 'Chevron'))
])
d, a0, a1 = Hug(v, f, A)(v, P, margin=.12, it=14)
print('bone above the flesh, cm: before', round(a0, 2), 'after', round(a1, 2),
      'largest lift', round(float(np.linalg.norm(d, axis=1).max()), 2))
v = v + d
t = v[f]
fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
N = np.stack([np.bincount(f.ravel(), np.repeat(fn[:, k], 3), len(v)) for k in range(3)], 1)
N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9
W = w[f]
own = np.where(W[:, 1] == W[:, 2], W[:, 1], W[:, 0])
side = (t[:, :, 0].mean(1) < 0).astype(int)
mid = ('Muscles of the tail', 'Rectus abdominis', 'Lumbodorsal fascia')
WT = np.load(__import__('os').environ.get('WIN', 'weights.npz'))
SK = []
MI = []
MC = []
V, NN, I, M = [], [], [], []
nv = ni = 0
rng = np.random.default_rng(3)
for m, nm in enumerate(MU.NAMES):
    hue = float(rng.uniform(.80, 1.08))
    for s in ((0, 1) if nm not in mid else (None, )):
        ff = f[(own == m) & ((side == s) if s is not None else True)]
        if len(ff) < 30:
            continue
        i, j = np.unique(ff, return_inverse=True)
        ff = j.reshape(-1, 3)
        q = np.c_[v[i], N[i], gr[i]]
        k = np.floor(v[i]/.11).astype(int)
        _, fi, c, cn = np.unique(k, axis=0, return_index=True, return_inverse=True,
                                 return_counts=True)
        fi = i[fi]
        MI.append(i)
        MC.append(c.ravel() + nv)
        sk = np.zeros((len(fi), 12), 'u1')
        ww = np.round(WT['Flesh|w'][fi]*255)
        ww[np.arange(len(ww)), ww.argmax(1)] += 255 - ww.sum(1)
        sk[:, :4] = WT['Flesh|i'][fi]
        sk[:, 4:8] = ww
        sk[:, 8] = np.round(WT['Flesh|u'][fi]*255)
        SK.append(sk)
        c = c.ravel()
        q = np.stack([np.bincount(c, q[:, z])/cn for z in range(7)], 1)
        ff = c[ff]
        ff = ff[(ff[:, 0] != ff[:, 1]) & (ff[:, 1] != ff[:, 2]) & (ff[:, 0] != ff[:, 2])]
        assert len(q) < 65536, (nm, len(q))
        n = q[:, 3:6]/(np.linalg.norm(q[:, 3:6], axis=1, keepdims=True) + 1e-9)
        ao = np.clip(q[:, 6]/.30, 0, 1)
        sd = {0: (' ซ้าย', ', left'), 1: (' ขวา', ', right'), None: ('', '')}[s]
        M.append(
            dict(t=TH[nm] + sd[0], e=nm + sd[1], v=nv, i=ni, n=int(ff.size),
                 c=[round(float(x), 4) for x in q[:, :3].mean(0)],
                 k=4 if nm in MU.PALE else 3, h=round(hue, 3)))
        V.append(np.round(np.c_[(q[:, :3] - LO)/(HI-LO), ao]*65535).astype('<u2'))
        NN.append(np.c_[np.round(n*127), np.zeros(len(n))].astype('i1'))
        I.append(ff.astype('<u2').ravel())
        nv += len(q)
        ni += ff.size
b = np.vstack(V).tobytes() + np.vstack(NN).tobytes() + np.concatenate(I).tobytes()
open('viewer/flesh.bin', 'wb').write(b)
json.dump(dict(nv=nv, ni=ni, lo=LO, hi=HI, bones=M), open('viewer/flesh.json', 'w'),
          ensure_ascii=False, separators=(',', ':'))
np.savez('flesh-map.npz', v=v, f=f, i=np.concatenate(MI), c=np.concatenate(MC))
open('viewer/fleshw.bin', 'wb').write(np.vstack(SK).tobytes())
print(len(M), 'parts', len({m['e'].split(', left')[0].split(', right')[0]
                            for m in M}), 'muscles', nv, 'points', round(len(b)/1e6, 2),
      'MB')
