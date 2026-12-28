"""pack_live.py THIN OUT TWO [ONE]: the live cat, folded up for the page -> OUT/{1,2}.pack (standing), {1,2}-{sit,lie,sleep}.pack, moves.pack
  THIN  what thin_fur.mjs wrote: fewer triangles for the shells of fur
  TWO   the folder of cat.json, cat.bin, pose-*.bin (cat_pack.py writes them): the cat right of the line
  ONE   the same of an older cat, left of the line; without it she stands on both sides
A file is one deflate stream: how many parts, then kind, stride and count of each, then the parts.
  kind 0  as it is
  kind 1  records of <stride> bytes: every byte beside the same byte of the next record, only the differences
  kind 2  whole numbers of 4 bytes: zigzag differences, low bytes first, then the next ones ...
The ears of the model are inside out (their volume comes out negative, in both cats): here they are turned, so that they catch the light, their fur grows outward,
and the engine may leave out all fur that looks away. engine/stage.js unfolds the files in a worker."""
import json, os, struct, sys, zlib
import numpy as np

THIN, TO, TWO, *ONE = [a.rstrip('/') + '/' for a in sys.argv[1:]]
FROM = {**({1: ONE[0]} if ONE else {}), 2: TWO}
os.makedirs(TO, exist_ok=True)


def records(raw, stride):
    m = np.frombuffer(raw, np.uint8).reshape(-1, stride).T
    d = m.copy(); d[:, 1:] = m[:, 1:] - m[:, :-1]
    return 1, stride, m.shape[1], d.tobytes()


def numbers(raw):
    d = np.diff(np.frombuffer(raw, '<u4').astype(np.int64), prepend=0)
    z = ((d << 1) ^ (d >> 63)).astype('<u4')
    return 2, 4, len(z), z.view(np.uint8).reshape(-1, 4).T.tobytes()


def turned(index, ear):
    t = np.frombuffer(index, '<u4').reshape(-1, 3).copy(); e = ear[t[:, 0]]; t[e] = t[e][:, [0, 2, 1]]
    return t.tobytes()


def outward(raw, stride, ear, *at, grid=None):
    r = np.frombuffer(raw, np.uint8).reshape(-1, stride).copy()
    for a in at: r[ear, a:a + 3] = -r[ear, a:a + 3].view(np.int8)               # a normal: three signed bytes
    if grid is not None: r[ear, 18:20] = grid
    return r.tobytes()


# where a corner lies on its ear (headform.py, ear()): from the foot to the tip, from the inner edge to the outer. Two ears, each an outer sheet and the hollow
UP, OVER = 1 - (1 - np.linspace(0, 1, 80))**1.8, np.linspace(0, 1, 56)
GRID = np.tile(np.round(np.c_[np.repeat(UP, 56), np.tile(OVER, 80)] * 255).astype(np.uint8), (4, 1))


thin = lambda name, ear: numbers(turned(open(f'{THIN}{name}.idx', 'rb').read(), ear))
plain = lambda raw, stride: (0, stride, len(raw) // stride, raw)


def write(name, *parts):
    raw = struct.pack('<I', len(parts)) + b''.join(struct.pack('<3I', *p[:3]) for p in parts) + b''.join(p[3] for p in parts)
    z = zlib.compress(raw, 9)
    open(TO + name + '.pack', 'wb').write(z)
    print(f'{name:10} {len(raw) / 1e6:6.2f} MB -> {len(z) / 1e6:5.2f}')


moves = None
for v, d in FROM.items():
    J = json.load(open(d + 'cat.json')); raw = open(d + 'cat.bin', 'rb').read(); a, b = J['nv'] * 32, J['nv'] * 32 + J['nb'] * 4
    assert J['stride'] == 32 and len(raw) == b + J['ne'] * 4 and (J['lo'], J['hi'], J['ylo'], J['yhi'], J['nseg'], J['head']) == (-45, 45, -34, 40, 20, 1)
    hair = np.array(J['wh'], '<f4').tobytes(); ear = np.frombuffer(raw[:a], np.uint8).reshape(-1, 32)[:, 21] == 1
    write(f'{v}', records(outward(raw[:a], 32, ear, 8, grid=GRID), 32), numbers(turned(raw[a:b], ear)), numbers(raw[b:]), plain(hair, 12), thin(f'{v}', ear))
    for k, p in J['poses'].items():
        r = open(d + f'pose-{k}.bin', 'rb').read(); c = [0, J['nv'] * 16, len(hair), p[5] * 48, p[6] * 4]; e = np.cumsum(c); assert e[-1] == len(r)
        q = [r[e[i]:e[i + 1]] for i in range(4)]; fold = np.frombuffer(q[2], np.uint8).reshape(-1, 48)[:, 21] == 1
        write(f'{v}-{k}', records(outward(q[0], 16, ear, 8), 16), plain(q[1], 12), records(outward(q[2], 48, fold, 8, 40), 48), numbers(turned(q[3], fold)), thin(f'{v}-{k}', fold))
    m = np.concatenate([np.array(J[k], float).reshape(-1, 116, 5) for k in ('walk', 'run', 'jump')])
    assert moves is None or np.array_equal(m, moves); moves = m                     # both versions move alike
print('turns up to %.3f, shifts up to %.2f cm' % (abs(moves[:, :, :2]).max(), abs(moves[:, :, 2:]).max()), moves.shape)
i = np.round(moves * [16384, 16384, 512, 512, 512]); assert abs(i).max() < 32767
write('moves', records(i.astype('<i2').tobytes(), 1160))
print('to see her stand: %.2f MB, everything: %.2f MB' % ((os.path.getsize(TO + '2.pack') + os.path.getsize(TO + 'moves.pack')) / 1e6, sum(os.path.getsize(TO + f) for f in os.listdir(TO) if f.endswith('.pack')) / 1e6))
