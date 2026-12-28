"""chest.py: does the breast of the lying cat stand further forward than on the standing cat, and is the upper arm buried deeper?"""
import numpy as np
from scipy.spatial import cKDTree

bones, skin = np.load('adult-bones.npz'), np.load('skin.npz')['v']
lying = np.load('lie.npz', allow_pickle=True)


def look(arm, breastbone, skin):
    along = arm - arm.mean(0)
    along = along@np.linalg.svd(along, full_matrices=False)[2][0]            # place along the bone
    ends = [arm[along <= np.quantile(along, .07)].mean(0), arm[along >= np.quantile(along, .93)].mean(0)]
    shoulder = min(ends, key=lambda p: p[1])                                 # the joint that lies further ahead; she looks along -y
    near = (np.abs(skin[:, 0]) < 1) & (np.abs(skin[:, 2] - shoulder[2]) < 1) & (skin[:, 1] > shoulder[1] - 4)
    outside = []
    for place in np.linspace(*np.quantile(along, [.1, .9]), 9):              # nine places between shoulder and elbow
        ring = arm[np.abs(along - place) < .25]
        outside.append(ring[ring[:, 0].argmax()])
    return shoulder[1] - skin[near, 1].min(), shoulder[1] - breastbone[:, 1].min(), cKDTree(skin).query(np.array(outside))[0].mean()


a = look(bones['Humerus.L|v'], bones['Sternum.1|v'], skin)
b = look(lying['b|Humerus.L'], lying['b|Sternum.1'], lying['pv'])
print('%-46s %8s %6s' % ('in cm', 'standing', 'lying'))
for name, x, y in zip(('breast ahead of the shoulder joint', 'breastbone ahead of the shoulder joint', 'skin over the upper arm'), a, b):
    print('%-46s %8.1f %6.1f' % (name, x, y))
print('lying down, the shoulder is %.1f cm further forward' % (a[1] - b[1]))
