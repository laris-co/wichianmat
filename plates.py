"""plates.py: names on the bone and muscle pictures (Thai and English), four colours, real cat beside ours. Words are typeset, places are computed from the model."""
import numpy as np, subprocess, sys, os
from PIL import Image
from layout import *
import muscles as MU

B = np.load('adult-bones.npz')
W, H = 1600, 1100
cam = A(170, 0, 26.)
at = A(0, 2.0, 20.2)
fw = (at-cam)/np.linalg.norm(at - cam)
rt = np.cross(fw, A(0, 0, 1))
rt /= np.linalg.norm(rt)
up = np.cross(rt, fw)

def px(p):
    d = np.asarray(p, float) - cam
    z = d@fw
    k = 80/36*W
    return W/2 + d@rt/z*k, H/2 - d@up/z*k

c = lambda *n: np.mean([(B[k + '|v'].max(0) + B[k + '|v'].min(0))/2 for k in n], 0)
near = lambda n: A(*c(n))
j = J['L']
bones = [('กะโหลก', 'Skull', head(1.8, 2.6, 2.6), 1),
         ('ขากรรไกรล่าง', 'Mandible', head(1.2, 6.2, -1.3), 0),
         ('ไหปลาร้า', 'Clavicle', near('Clavicle.L'), 0),
         ('กระดูกอก 8 ชิ้น', 'Sternum · 8', near('Sternum.2'), 0),
         ('ต้นแขน', 'Humerus', near('Humerus.L'), 0),
         ('ปลายแขน', 'Radius and ulna', near('Radius.L'), 0),
         ('ข้อมือ 7 ชิ้น', 'Carpals · 7', near('Scapholunar.L'), 0),
         ('ฝ่าเท้าหน้าและนิ้ว', 'Metacarpals, toes', near('Metacarpal.03.L'), 0),
         ('กระดูกคอ 7 ข้อ', 'Cervical · 7', c('C4'), 1),
         ('สะบัก', 'Scapula', near('Scapula.L') + A(0, 0, 3), 1),
         ('สันหลังอก 13 ข้อ', 'Thoracic · 13', c('T9') + A(0, 0, 1), 1),
         ('สันหลังเอว 7 ข้อ', 'Lumbar · 7', c('L4') + A(0, 0, 1), 1),
         ('กระเบนเหน็บ', 'Sacrum · 3 fused', c('Sacrum') + A(0, 0, .6), 1),
         ('กระดูกหาง 22 ข้อ', 'Caudal · 22', c('Cd13'), 2),
         ('เชิงกราน', 'Pelvis', near('Pelvis.L') + A(0, 3, -2), 2),
         ('ต้นขา', 'Femur', near('Femur.L') + A(0, .8, 0), 2),
         ('หน้าแข้งและน่อง', 'Tibia and fibula', near('Fibula.L'), 2),
         ('ส้นเท้า', 'Calcaneus', near('Calcaneus.L'), 2),
         ('ฝ่าเท้าหลังและนิ้ว', 'Metatarsals, toes', near('Metatarsal.04.L'), 2),
         ('ซี่โครง 13 คู่', 'Ribs · 13 pairs', near('Rib.09.L') + A(0, 0, -3.6), 3),
         ('สะบ้า', 'Patella', near('Patella.L'), 3)]
F = np.load('flesh.npz')
fv, fw_, fg = F['v'], F['w'], F['g']

def mp(n):
    k = (fw_ == MU.NAMES.index(n)) & (fv[:, 0] > 0)
    v = fv[k]
    g = np.clip(fg[k], 0, .8) + .05*v[:, 0]
    m = np.average(v, axis=0, weights=np.exp(g*4))
    return v[np.argmin(np.linalg.norm(v - m, axis=1) - 1.0*g)]

mus = [('กล้ามเนื้อเคี้ยว', 'Masseter', mp('Masseter'), 0),
       ('กล้ามเนื้ออกถึงกกหู', 'Sternomastoid', mp('Sternomastoid'), 0),
       ('กล้ามเนื้อไหล่ถึงแขน', 'Clavobrachialis', mp('Clavobrachialis'), 0),
       ('ไตรเซปส์ หัวข้าง', 'Triceps, lateral head', mp('Triceps, lateral head'), 0),
       ('เหยียดข้อมือ', 'Extensor carpi radialis', mp('Extensor carpi radialis'), 0),
       ('เอ็นเท้าหน้า', 'Tendons', mp('Tendons of the forefoot'), 0),
       ('กล้ามเนื้อขมับ', 'Temporalis', mp('Temporalis'), 1),
       ('บ่า ส่วนคอ', 'Clavotrapezius', mp('Clavotrapezius'), 1),
       ('บ่า ส่วนสะบัก', 'Acromiotrapezius', mp('Acromiotrapezius'), 1),
       ('ปีกหลัง', 'Latissimus dorsi', mp('Latissimus dorsi'), 1),
       ('พังผืดหลัง', 'Lumbodorsal fascia', A(1.2, 8.2, 28.5), 1),
       ('สะโพก', 'Gluteus medius', mp('Gluteus medius'), 1),
       ('กล้ามเนื้อหาง', 'Muscles of the tail', A(.8, *TAIL[3]), 2),
       ('ต้นขาด้านหลัง', 'Biceps femoris', mp('Biceps femoris'), 2),
       ('ต้นขาหลัง ส่วนใน', 'Semitendinosus', mp('Semitendinosus'), 2),
       ('น่อง', 'Gastrocnemius', mp('Gastrocnemius'), 2),
       ('เอ็นร้อยหวาย', 'Achilles tendon', mp('Achilles tendon'), 2),
       ('เฉียงท้องด้านนอก', 'External oblique', mp('External oblique'), 3),
       ('ซาร์ทอเรียส', 'Sartorius', mp('Sartorius'), 3),
       ('หน้าแข้ง', 'Tibialis anterior', mp('Tibialis anterior'), 3)]

def plate(img, L, title, sub, note, out):
    q = []
    esc = lambda s: s.replace('"', '\\"')
    for side in range(4):
        g = [(t, e, *px(p)) for t, e, p, s in L if s == side]
        if side in (0, 2):
            g.sort(key=lambda r: r[3])
            lo, hi = (500, 1010) if side == 0 else (462, 1010)
            ys = np.linspace(lo, hi, len(g))
            tg = [(170 if side == 0 else W - 125, y) for y in ys]
        elif side == 1:
            g.sort(key=lambda r: r[2])
            xs = np.linspace(395, 1150, len(g))
            tg = [(x, 205 + (i%2)*0) for i, x in enumerate(xs)]
        else:
            g.sort(key=lambda r: r[2])
            xs = np.linspace(690, 925, len(g))
            tg = [(x, 985) for x in xs]
        for (t, e, x, y), (tx, ty) in zip(g, tg):
            ex, ey = (tx + 105, ty) if side == 0 else (tx - 105, ty) if side == 2 else (
                tx, ty + 30) if side == 1 else (tx, ty - 28)
            q.append(
                f'#place(top+left,line(start:({ex:.0f}pt,{ey:.0f}pt),end:({x:.0f}pt,{y:.0f}pt),stroke:1.3pt+rgb("#5b3f3acc")))\n#place(top+left,dx:{x-4:.0f}pt,dy:{y-4:.0f}pt,circle(radius:4pt,fill:rgb("#fff6ea"),stroke:1.3pt+rgb("#5b3f3a")))\n#place(top+left,dx:{tx-105:.0f}pt,dy:{ty-25:.0f}pt,box(width:210pt,height:50pt,align({"right" if side==0 else "left" if side==2 else "center"}+horizon,[#text(18pt,weight:"bold")[{t}]#linebreak()#text(13.5pt,fill:rgb("#7a5a54"))[{e}]])))'
            )
    s = f'#set page(width:{W}pt,height:{H}pt,margin:0pt,background:image("{img}",width:100%))\n#set text(font:FONT,fill:rgb("#3b2623"))\n#set par(leading:.38em)\n#place(top+left,dx:48pt,dy:36pt,[#text(38pt,weight:"bold",bottom-edge:"descender")[{title}]#v(-14pt)#text(17pt)[{sub}]])\n#place(bottom+left,dx:48pt,dy:-20pt,text(12pt,fill:rgb("#6d504b"))[{note}])\n'.replace(
        'FONT', FONT) + '\n'.join(q)
    open('final/_p.typ', 'w').write(s)
    subprocess.run(['typst', 'compile', '--ppi', '108', 'final/_p.typ', out], check=True)

FONT = sys.argv[1]
subprocess.run([
    sys.executable, 'ghost.py', 'final/acoat-side.png', 'final/abones-side.png',
    'final/xray-glow.png'
], check=True)
src = 'ชื่อและจำนวนตาม Reighard and Jennings, Anatomy of the Cat (1901) · ฟันแท้ 30 ซี่ · โมเดลสามมิติจาก Blender ปั้นโดย AI'
plate('xray-glow.png', bones, 'โครงกระดูกวิเชียรมาศ', 'The skeleton of a grown Siamese cat',
      src, 'final/plate-bones.png')
plate(
    'flesh-side.png', mus, 'กล้ามเนื้อใต้ขน',
    'The muscles under the coat of a grown Siamese cat',
    'ชื่อตาม Reighard and Jennings (1901) fig. 68 และ 90 · แสดงเฉพาะชั้นนอก ขอบเขตกล้ามเนื้อเป็นแบบย่อ · โมเดลสามมิติจาก Blender ปั้นโดย AI',
    'final/plate-muscles.png')
K = [('seal', 'ซีลพอยต์', 'Seal point'), ('chocolate', 'ช็อกโกแลตพอยต์', 'Chocolate point'),
     ('blue', 'บลูพอยต์', 'Blue point'), ('lilac', 'ไลแลคพอยต์', 'Lilac point')]
for k, _, _ in K:  # closer to the face: the same crop for all four
    a_ = Image.open(f'final/coat-portrait{"" if k=="seal" else "-"+k}.png').convert('RGB')
    w_, h_ = a_.size
    a_.crop(
        (int(.13*w_), int(.115*h_), w_, int(.115*h_ + .87*w_))).save(f'final/four-{k}.png')
cells = ''.join(
    f'[#image("four-{k}.png",width:100%)#v(2pt)#align(center)[#text(24pt,weight:"bold")[{t}]#v(-6pt)#text(16pt,fill:rgb("#7a5a54"))[{e}]]],'
    for k, t, e in K)
open('final/_p.typ', 'w').write(
    f'#set page(width:2000pt,height:640pt,margin:24pt,fill:rgb("#ece8e0"))\n#set text(font:{FONT},fill:rgb("#3b2623"))\n#set par(leading:.55em)\n#grid(columns:4,gutter:16pt,{cells})'
)
subprocess.run(
    ['typst', 'compile', '--ppi', '96', 'final/_p.typ', 'final/four-colours.png'],
    check=True)

# our cat beside a real one (a public domain photo, if it is there), and the scan film
import os
if os.path.exists('photos/p07.jpg'):  # the photo is not part of the folder; bring your own
    ph = Image.open('photos/p07.jpg').convert('RGB')
    a = Image.open('final/coat-side.png').convert('RGB')
    h = 800
    ph = ph.resize((int(ph.width*h/ph.height), h))
    a = a.resize((int(a.width*h/a.height), h))
    o = Image.new('RGB', (ph.width + a.width + 12, h), '#ece8e0')
    o.paste(ph, (0, 0))
    o.paste(a, (ph.width + 12, 0))
    o.save('final/real-and-ours.jpg', quality=92)
im = [
    np.asarray(Image.open('final/' + f).convert('RGB').resize((1280, 880))).astype('f4')
    for f in ('coat-side.png', 'flesh-side.png', 'xray-glow.png', 'coat-side.png')
]
f = subprocess.Popen([
    'ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s',
    '1280x880', '-r', '30', '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf',
    '18', '-movflags', '+faststart', 'final/scan.mp4'
], stdin=subprocess.PIPE)
X = np.arange(1280)
for k in range(3):
    for i in range(100):
        t = min(1, max(0, (i-22)/68))
        t = t*t*(3 - 2*t)
        x = -30 + t*1340
        m = np.clip((x-X)/3 + .5, 0, 1)[None, :, None]
        g = np.exp(-((X-x)/7)**2)[None, :, None]*(0 < t < 1)
        q = im[k]*(1-m) + im[k + 1]*m
        f.stdin.write(
            np.clip(q + (np.array([255, 226, 170]) - q)*g*.85, 0,
                    255).astype('u1').tobytes())
f.stdin.close()
f.wait()
