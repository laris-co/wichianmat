"""walk_loop.py <folder>: <folder>/walk/coat-00..103.png -> <folder>/walk.mp4, which goes round without a jump, and walk.jpg, one picture of it
three strides ahead, the head turns to the camera, two strides of looking, the head turns back: the last picture leads into the first"""
import os, sys, subprocess
import numpy as np
from PIL import Image
O = sys.argv[1] + '/'
order = list(range(26))*3 + list(range(26, 78)) + list(range(52, 78)) + list(range(78, 104))
im = lambda f: Image.open(f'{O}walk/coat-{f:02}.png').convert('RGB')
F = {f: np.asarray(im(f)) for f in sorted(set(order))}
h, w = F[0].shape[:2]
e = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', '30', '-i', '-', '-vf', 'crop=trunc(iw/2)*2:trunc(ih/2)*2',
                      '-c:v', 'libx264', '-preset', 'slow', '-pix_fmt', 'yuv420p', '-crf', '20', '-movflags', '+faststart', O + 'walk.mp4'], stdin=subprocess.PIPE)
for f in order: e.stdin.write(F[f].tobytes())
e.stdin.close()
assert e.wait() == 0
i = im(60)
i.resize((round(w*880/h), 880) if h > 880 else (w, h), Image.LANCZOS).save(O + 'walk.jpg', quality=86, optimize=True, progressive=True)
# how much each picture differs from the next: a jump would stand out, above all where the film goes round
d = [float(np.abs(F[a].astype('i2') - F[b]).mean()) for a, b in zip(order, order[1:] + order[:1])]
print(f'{len(order)} pictures, {len(order)/30:.1f} s, {w}x{h}, {os.path.getsize(O + "walk.mp4")/1e6:.1f} MB; from one picture to the next: median {np.median(d):.2f}, largest {max(d):.2f}, where it goes round {d[-1]:.2f}')
