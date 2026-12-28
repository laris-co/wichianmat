"""grade.py <in.png> <out.png|jpg> [scale] [strength]: the last step of a picture, as in a darkroom: shrink (default one half), then a soft curve on lightness only:
dark fur a little darker, pale fur a little lighter, colours otherwise as rendered"""
import sys, numpy as np
from PIL import Image

i, o = sys.argv[1:3]
sc = float(sys.argv[3]) if len(sys.argv) > 3 else .5
k = float(sys.argv[4]) if len(sys.argv) > 4 else 1.
im = Image.open(i).convert('RGB')
a = np.asarray(im).astype('f8')/255
a = np.where(a > .04045, ((a+.055)/1.055)**2.4,
             a/12.92)  # shrink in linear light: fine pale hairs keep their brightness
if sc != 1:
    w, h = round(im.width*sc), round(im.height*sc)
    a = np.stack([
        np.asarray(
            Image.fromarray(a[..., c].astype('f4'), 'F').resize((w, h), Image.LANCZOS))
        for c in range(3)
    ], -1).clip(0, 1).astype('f8')
M = np.array([[.4124564, .3575761, .1804375], [.2126729, .7151522, .0721750],
              [.0193339, .1191920, .9503041]])
W = np.array([.95047, 1, 1.08883])
f = lambda t: np.where(t > 216/24389, np.cbrt(t), (24389/27*t + 16)/116)
g = lambda t: np.where(t**3 > 216/24389, t**3, (116*t - 16)/(24389/27))
X = f(a@M.T/W)
L = 116*X[..., 1] - 16
A = 500*(X[..., 0] - X[..., 1])
B = 200*(X[..., 1] - X[..., 2])
P = np.array([[0, 0], [8, 5.5], [16, 11.5], [25, 20.5], [36, 33], [50, 50.5], [65, 69],
              [76, 82], [84, 90], [92, 95.5], [100, 100]], float)
from scipy.interpolate import PchipInterpolator

L2 = L + k*(PchipInterpolator(*P.T)(L) - L)
Y = (L2+16)/116
r = np.clip(np.where(L > 1, L2/np.maximum(L, 1), 1), .75,
            1.12)**.5  # colour strength follows gently
q = np.stack([g(A*r/500 + Y), g(Y), g(Y - B*r/200)], -1)*W@np.linalg.inv(M).T
q = np.clip(q, 0, 1)
q = np.where(q > .0031308, 1.055*q**(1/2.4) - .055, 12.92*q)
Image.fromarray((q*255 + .5).astype('u1')).save(o, quality=94)
print(o, q.shape[1], q.shape[0])
