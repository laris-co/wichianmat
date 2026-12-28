"""ghost.py: the glowing X-ray in the look of ยายสาย's skeleton plate: lilac body, lit fur edge, golden bones, pink room.  ghost.py acoat.png abones.png out.png"""
import sys, numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter as G

c, b = [np.asarray(Image.open(f).convert('RGBA')).astype(float)/255 for f in sys.argv[1:3]]
H, W = c.shape[:2]
k = W/1536
a = c[..., 3]
rgb = c[..., :3]
y, x = np.mgrid[0:H, 0:W]
bg = np.array([.925, .840, .840])*(1 - .05*np.hypot((x - W/2)/W, (y - H/2)/H)[..., None]*2)
if len(sys.argv) > 4:
    foot = int(sys.argv[4])
    fl = np.exp(-((y-foot)/(26*k))**2)*G(
        (a[int(foot - 90*k):foot].max(0)
         > .5).astype(float), 45*k)[None]  # films: one floor line for all pictures
else:  # a soft shadow under every paw (or under the whole belly line of a lying cat), each at its own depth on the floor
    m = a > .5
    low = np.where(m.any(0), H - 1 - np.argmax(m[::-1], 0), 0).astype(float)
    fl = np.zeros((H, W))
    lo = np.nonzero(m.any(1))[0]
    tall = lo.max() - lo.min()
    floor = lo.max() - .22*tall
    X = np.arange(W)
    for s in range(0, W,
                   max(1, int(6*k))):  # every column whose lowest point is a local bottom
        w = int(26*k)
        r = low[max(0, s - w):s + w + 1]
        if low[s] > floor and low[s] >= r.max() - 7*k:
            fl = np.maximum(fl, np.exp(-((x-s)/(40*k))**2 - ((y - low[s] + 3*k)/(17*k))**2))
    fl = np.clip(G(fl, 7*k)*1.05, 0, 1)*.62
bg = bg*(1 - fl[..., None]*np.array([.30, .40, .42])*.9)
glow = G(a, 14*k)*(1-a)
bg = bg + (np.array([1, .90, .78]) - bg)*(glow*.75)[..., None]
inn = np.clip((G(a, 9*k) - .5)*2, 0, 1)**.8*np.clip((G(a, 24*k) - .42)/.58, 0, 1)
lum = rgb.mean(-1)
tex = np.clip(1 + (lum - G(lum*a, 4*k)/np.maximum(G(a, 4*k), .05))*2.2, .75, 1.35)
dark = np.clip(1 - lum/.55, 0, 1)
edge = np.array([1., .93, .83])*(1 - dark[..., None]*.55) + np.array([.62, .40, .30
                                                                      ])*dark[..., None]*.55
body = np.array([.735, .655, .665])*(1 - .10*dark[..., None])
t = (inn**.55)[..., None]
col = np.clip(edge*tex[..., None]*(1-t) + body*(1 + (tex[..., None] - 1)*.12)*t, 0, 1)
al = (a*(1 - .10*inn))[..., None]
o = bg*(1-al) + col*al
ba = b[..., 3:]
sh = G(b[..., 3], 5*k)[..., None]*al*.28
o = o*(1-sh)
bc = np.clip(b[..., :3]*np.array([1.10, 1.02, .86]), 0, 1)
o = o*(1-ba) + bc*ba
Image.fromarray((np.clip(o, 0, 1)*255).astype('u1')).save(sys.argv[3])
