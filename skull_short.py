"""skull_short.py: the skull and the teeth of version one, made as short and as wide as the head of a Thai cat (run once: reads the bones of version one, writes adult-bones.npz here).
Version one had a skull 10.6 cm long and 6.2 wide, 1.70 to 1; skulls of real short-haired cats are 1.35 to 1.45 to 1. The map is one smooth curve along the length: the orbit goes where the new eye sits, the teeth end where the new lip is."""
import numpy as np, sys, os
from scipy.interpolate import PchipInterpolator as Pch
from layout import tohead, head

F = Pch([-1.5, -.33, 2.0, 5.95, 7.5, 8.70], [-1.5, -.33, 1.56, 4.70, 5.98, 6.98], extrapolate=True)

def short(v):
    """points of the old skull (cm) on the new one"""
    q = tohead(v.astype(float))
    q[:, 0] *= 1 + .05*np.clip((q[:, 1] - .3)/2., 0, 1)
    q[:, 1] = F(q[:, 1])
    return head(*q.T).astype('f4')

if __name__ == '__main__':
    B = dict(np.load(sys.argv[1]))
    for n in ('Skull', 'Mandible', 'Teeth.lower', 'Teeth.upper'):
        q = tohead(B[n + '|v'].astype(float))
        B[n + '|v'] = short(B[n + '|v'])
        p = tohead(B[n + '|v'].astype(float))
        print('%-12s length %.2f -> %.2f cm, width %.2f -> %.2f cm' % (n, *[x for i in (1, 0) for x in (np.ptp(q[:, i])*1.18, np.ptp(p[:, i])*1.18)]))
    np.savez_compressed(os.path.dirname(os.path.abspath(__file__)) + '/adult-bones.npz', **B)
