"""skull.py: grown cat's skull and lower jaw with 30 permanent teeth (I 3/3, C 1/1, P 3/2, M 1/1 on each side), in head coordinates"""
import numpy as np
from sdf import *
from layout import head

FACE = .12

def build(h=.045):
    o = {}
    S = (1, -1)
    g = Clay((-3.7, -.9, -2.6), (3.7, 9.4, 3.9), h)
    g.ell((0, 2.35, 1.75), (1.88, 2.45, 1.7), .3)
    g.ell((0, 3.9, 2.05), (1.35, 1.9, 1.25), .5)
    g.ell((0, 5.2, 2.0), (1.25, 1.35, .95), .5)
    g.chain([(0, 5.2, 1.75, .95), (0, 6.5, 1.36, .68), (0, 7.5, .72, .42)], .35)
    g.chain([(0, .6, .1, .6), (0, 2.4, -.1, .62), (0, 4.4, -.1, .62), (0, 6.2, -.1, .72)],
            .4)
    g.chain([(0, .1, 2.05, .09), (0, .7, 2.95, .10), (0, 2.0, 3.42, .09),
             (0, 3.2, 3.38, .05)], .25)
    for s in S:
        g.chain([(s*.86, 8.03, -.30, .36), (s*1.03, 7.2, -.20, .54),
                 (s*1.45, 6.1, -.2, .55), (s*1.5, 5.0, -.25, .42)], .35)
        g.chain(
            [(s*.40, 7.40, .66, .31), (s*.49, 7.92, .06, .35)], .3
        )  # beside the nostrils the bone is slim: 9 mm to each side half way up the opening
        g.ell((s*1.64, 5.80, 1.22), (1.16, 1.12, 1.18), .10, cut=True)
        g.chain([(s*1.40, 6.45, -.05, .40), (s*2.02, 5.9, -.12, .32),
                 (s*2.50, 5.0, -.02, .28), (s*2.68, 4.0, .24, .25),
                 (s*2.56, 3.05, .48, .25), (s*1.92, 2.35, .55, .33)], .18,
                flat=((1, 0, 0), .62))
        g.chain([(s*2.56, 4.75, .05, .22), (s*2.50, 4.5, .75, .13),
                 (s*2.46, 4.42, 1.0, .06)], .15)
        g.chain([(s*1.0, 5.0, 2.35, .38), (s*1.70, 4.55, 2.2, .24),
                 (s*2.18, 4.3, 1.8, .07)], .22)
        g.ell((s*1.12, 1.45, -.42), (.68, 1.0, .70), .12)
        g.ell((s*1.75, 1.65, .15), (.22, .24, .24), .10, cut=True)
        g.ell((s*.5, .05, .12), (.33, .38, .42), .15)
        g.chain([(s*.3, .1, 2.0, .12), (s*1.3, .45, 1.75, .13), (s*1.85, 1.0, .95, .13),
                 (s*1.95, 1.4, .4, .12)], .2)
        g.ell((s*1.2, 6.75, .42), (.13, .16, .10), .05, cut=True)
    g.chain([(-.62, 7.95, -.30, .22), (-.34, 8.24, -.35, .21), (0, 8.33, -.35, .20),
             (.34, 8.24, -.35, .21), (.62, 7.95, -.30, .22)],
            .12)  # the bone that carries the front teeth
    g.ell((0, -.15, .62), (.55, 1.0, .5), .1, cut=True)
    g.ell((0, 8.25, .62), (.52, 1.1, .52), .1, cut=True)
    g.chain([(0, 7.0, .1, .05), (0, 7.75, .05, .05)], .05)
    v, f = g.mesh()
    o['Skull'] = (taubin(v, f, 6), f)
    g = Clay((-3.2, 1.6, -2.6), (3.2, 8.8, 2.2), h)
    for s in S:
        g.chain([(s*.17, 8.05, -1.42, .36), (s*.62, 7.78, -1.48, .38),
                 (s*1.13, 6.4, -1.52, .40), (s*1.7, 5.0, -1.42, .42),
                 (s*2.08, 4.05, -1.1, .42)], .28, flat=((1, 0, 0), .62))
        g.chain([(s*2.13, 3.95, -1.05, .55), (s*2.22, 3.85, 0., .48),
                 (s*2.16, 3.55, 1.10, .24)], .25, flat=((1, 0, 0), .36))
        g.chain([(s*2.18, 3.7, -.85, .3), (s*2.2, 3.05, -.35, .26)], .2)
        g.chain([(s*1.88, 2.92, -.32, .17), (s*2.55, 2.92, -.32, .17)], .12)
        g.chain([(s*2.08, 3.8, -1.25, .3), (s*2.02, 2.9, -1.22, .12)], .2)
    v, f = g.mesh()
    o['Mandible'] = (taubin(v, f, 6) + np.array([0, 0, .22]), f)
    for nm, up in (('Teeth.upper', -1), ('Teeth.lower', 1)):
        g = Clay((-2.3, 3.4, -2.2), (2.3, 9.2, .6), .03)

        def tooth(x, y, z, L, r, k=.02, lean=0., q=.7):
            g.chain([(x, y, z - up*.25, r*.8), (x, y, z, r),
                     (x*1.0, y - lean*.5, z + up*L*.55, r*.72),
                     (x, y - lean, z + up*L, .03)], k, sub=4, flat=((1, 0, 0), q))

        for s in S:
            if up < 0:
                for i, x in enumerate((.12, .33, .54)):
                    tooth(s*x, 8.46 - .05*i, -.52, .22 + .05*i, .10 + .012*i)
                tooth(s*.92, 7.78, -.50, 1.05, .235, lean=.18, q=.85)
                tooth(s*1.08, 7.12, -.60, .16,
                      .10)  # the upper canine closes behind the lower one
                for y, L, r in ((6.72, .42, .20), (6.45, .22, .15)):
                    tooth(s*1.25, y, -.62, L, r)
                for y, L, r in ((5.95, .36, .19), (5.62, .66, .25), (5.2, .42, .22)):
                    tooth(s*1.5, y, -.62, L, r)
                tooth(s*1.35, 4.85, -.6, .14, .12)
            else:
                for i, x in enumerate((.09, .25, .41)):
                    tooth(s*x, 8.32 - .05*i, -1.15, .2, .075)
                tooth(s*.66, 8.06, -1.12, .82, .20, lean=-.04, q=.85)
                for y, L, r in ((6.55, .38, .19), (6.25, .2, .13), (5.85, .46, .21),
                                (5.55, .24, .15)):
                    tooth(s*1.25, y, -1.15, L, r)
                for y, L, r in ((5.1, .52, .22), (4.72, .50, .21)):
                    tooth(s*1.55, y, -1.08, L, r)
        v, f = g.mesh()
        o[nm] = (taubin(v, f, 6) + np.array([0, 0, .22 if up > 0 else 0]), f)

    def longer(v):
        t = np.clip(v[:, 1]/5., 0, 1)
        return np.c_[
            v[:, 0]*.93, v[:, 1] + FACE*t*t*(3 - 2*t),
            v[:,
              2]]  # the face part of the skull reaches further forward: 6-7 mm of lip and chin in front of the front teeth, not 11-14

    return {
        n: (head(*longer(v).T).astype('f4'), f)
        for n, (v, f) in o.items()
    }  # measured: Siamese 6.1 to 6.6 cm across the cheekbones (Rev. Bras. Med. Vet. 38, 2016), braincase 4.3 cm (Vet Sci 2021, 8:161)
