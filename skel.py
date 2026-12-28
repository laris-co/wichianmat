"""skel.py: bones -> viewer/skel.bin + viewer/skel.json for the skeleton you can turn (viewer/skeleton.html). Also bakes how every bone moves in the walk and the gallop."""
import numpy as np, json, re
from layout import TAIL, spline
import gait, run, jump

B = np.load('adult-bones.npz')
sg = json.load(open('bone-seg.json'))
tl, _ = spline(TAIL)
LO, HI = -45., 45.
D = {
    'Skull': ('กะโหลก', 'Skull'),
    'Mandible': ('ขากรรไกรล่าง', 'Mandible'),
    'Teeth': ('ฟัน', 'Teeth'),
    'Sacrum': ('กระเบนเหน็บ', 'Sacrum'),
    'Scapula': ('สะบัก', 'Scapula'),
    'Clavicle': ('ไหปลาร้า', 'Clavicle'),
    'Humerus': ('กระดูกต้นแขน', 'Humerus'),
    'Radius': ('กระดูกปลายแขน เรเดียส', 'Radius'),
    'Ulna': ('กระดูกปลายแขน อัลนา', 'Ulna'),
    'Pelvis': ('เชิงกราน', 'Pelvis'),
    'Femur': ('กระดูกต้นขา', 'Femur'),
    'Patella': ('สะบ้า', 'Patella'),
    'Tibia': ('กระดูกหน้าแข้ง', 'Tibia'),
    'Fibula': ('กระดูกน่อง', 'Fibula'),
    'Calcaneus': ('กระดูกส้นเท้า', 'Calcaneus'),
    'Talus': ('กระดูกข้อเท้า ทาลัส', 'Talus'),
    'C': ('กระดูกคอ ข้อที่', 'Cervical vertebra'),
    'T': ('กระดูกสันหลังอก ข้อที่', 'Thoracic vertebra'),
    'L': ('กระดูกสันหลังเอว ข้อที่', 'Lumbar vertebra'),
    'Cd': ('กระดูกหาง ข้อที่', 'Tail vertebra'),
    'Chevron': ('กระดูกใต้หาง ชิ้นที่', 'Chevron bone'),
    'Sternum': ('กระดูกอก ชิ้นที่', 'Sternum, piece'),
    'Rib': ('ซี่โครง คู่ที่', 'Rib, pair'),
    'Cartilage': ('กระดูกอ่อนซี่โครง คู่ที่', 'Rib cartilage, pair'),
    'Metacarpal': ('กระดูกฝ่าเท้าหน้า ที่', 'Metacarpal'),
    'Metatarsal': ('กระดูกฝ่าเท้าหลัง ที่', 'Metatarsal'),
    'PhalanxF': ('กระดูกนิ้วเท้าหน้า นิ้วที่', 'Front toe bone, toe'),
    'PhalanxH': ('กระดูกนิ้วเท้าหลัง นิ้วที่', 'Hind toe bone, toe'),
    'ClawF': ('เล็บเท้าหน้า นิ้วที่', 'Front claw, toe'),
    'ClawH': ('เล็บเท้าหลัง นิ้วที่', 'Hind claw, toe')
}
CARP = 'Scapholunar CuneiformCarpal Pisiform Trapezium Trapezoid OsMagnum Unciform'.split()
TARS = 'Navicular Cuboid CuneiformMedial CuneiformIntermediate CuneiformLateral'.split()
sp = lambda s: re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', s).capitalize()

def name(n):
    side = {
        'L': (' ซ้าย', ', left'),
        'R': (' ขวา', ', right')
    }.get(n.split('.')[-1] if '.' in n else '', ('', ''))
    b = re.match(r'[A-Za-z]+', n)[0]
    num = re.findall(r'\d+', n)
    if b in D:
        t, e = D[b]
        k = ' ' + str(int(num[0])) if num else ''
        return t + k + side[0], e + k + side[1]
    if b in CARP:
        return 'กระดูกข้อมือ' + side[0], 'Wrist bone: ' + sp(b) + side[1]
    if b in TARS:
        return 'กระดูกข้อเท้า' + side[0], 'Ankle bone: ' + sp(b) + side[1]
    return 'กระดูกเม็ดเล็กในเอ็น' + side[0], 'Small bone in a tendon: ' + sp(
        re.sub(r'[FH]$', '', b)) + side[1]

def thin(v, f, g):
    if g <= 0:
        return v, f
    q = np.floor(v/g).astype(int)
    _, i, c = np.unique(q, axis=0, return_inverse=True, return_counts=True)
    i = i.ravel()
    w = np.stack([np.bincount(i, v[:, k])/c for k in range(3)], 1)
    f = i[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    return w, f

if __name__ == '__main__':
    V, N, I, M = [], [], [], []
    nv = ni = 0
    for n in sg:
        v, f = B[n + '|v'].astype(float), B[n + '|f']
        size = np.ptp(v, axis=0).max()
        v, f = thin(v, f, 0 if len(v) < 900 else min(.10, size/90))
        t = v[f]
        fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        vn = np.stack(
            [np.bincount(f.ravel(), np.repeat(fn[:, k], 3), len(v)) for k in range(3)], 1)
        vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-9
        assert len(v) < 65536
        c = v.mean(0)
        d = np.sqrt(((c[None, 1:] - tl)**2).sum(1))
        u = float(
            d.argmin()/
            (len(tl) - 1)) if sg[n] == 'body' and c[1] > 14.8 and d.min() < 2.6 else 0.
        mo = {}
        for k, G in (('walk', gait), ('run', run), ('jump', jump)):
            r = []
            for fr in range(52 if k == 'jump' else 26):
                P = G.move(np.array([c, c + [0, 1, 0]], 'f4'), c[None].astype('f4'),
                           np.array([[gait.IX[sg[n]]]]), np.ones((1, 1), 'f4'),
                           np.array([u]), fr, 2)
                e = P[1] - P[0]
                r += [round(float(x), 4) for x in (e[1], e[2], *P[0])]
            mo[k] = r
        th, en = name(n)
        col = 0 if not n.startswith(
            ('Cartilage', 'Claw', 'Teeth')) else 1 if n.startswith('Cartilage') else 2
        M.append(
            dict(t=th, e=en, v=nv, i=ni, n=f.size, c=[round(float(x), 4) for x in c], k=col,
                 **mo))
        V.append(np.round((v-LO)/(HI-LO)*65535).astype('<u2'))
        N.append(np.round(vn*127).astype('i1'))
        I.append(f.astype('<u2'))
        nv += len(v)
        ni += f.size
    V = np.c_[np.vstack(V), np.full(nv, 65535, '<u2')]
    N = np.c_[np.vstack(N), np.zeros(nv, 'i1')]
    b = V.astype('<u2').tobytes() + N.astype('i1').tobytes() + np.concatenate(
        [x.ravel() for x in I]).tobytes()
    open('viewer/skel.bin', 'wb').write(b)
    json.dump(dict(nv=nv, ni=ni, lo=LO, hi=HI, bones=M), open('viewer/skel.json', 'w'),
              ensure_ascii=False, separators=(',', ':'))
    print(len(M), 'bones', nv, 'points', ni // 3, 'faces', round(len(b)/1e6, 2), 'MB')
    print([m['e'] for m in M][::23])
