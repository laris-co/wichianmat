"""soft_join.py: the same two balls joined with four values of k, cut through the middle -> tries/soft-join.png"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sdf import Clay

H = .05                                                     # cell size in cm
panels = []
for k in (.01, 1., 2., 3.):
    clay = Clay((-4.2, -2.6, -2.6), (4.2, 2.6, 2.6), H)
    clay.ell((-1.5, 0, 0), 1.5, k=.01)
    clay.ell((1.6, 0, 0), 1.2, k=k)
    mid = clay.D[:, :, clay.n[2]//2]                        # one slice: distance to the surface, below 0 = inside
    inside = mid < 0
    neck = inside[np.abs(clay.ax[0] - .2).argmin()].sum()*H
    print('k %.2f   neck between the balls %.2f cm   volume %.2f cm3' % (k, neck, (clay.D < 0).sum()*H**3))
    line = np.abs((mid + .25) % .5 - .25) < .022            # one line every half centimetre
    im = np.where(inside[..., None], (232, 178, 126), (244, 240, 234)).astype(float)
    im[line] *= .82
    im[np.abs(mid) < .045] = (120, 62, 24)
    p = Image.fromarray(im.astype('u1').transpose(1, 0, 2)[::-1]).resize((504, 312), Image.LANCZOS)
    ImageDraw.Draw(p).text((16, 12), 'k = %g' % k, fill=(60, 40, 30), font=ImageFont.load_default(26))
    panels.append(p)
sheet = Image.new('RGB', (504*2 + 8, 312*2 + 8), 'white')
for i, p in enumerate(panels):
    sheet.paste(p, (i % 2*512, i//2*320))
sheet.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'soft-join.png'))
