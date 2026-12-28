/* thin_fur.mjs: fewer triangles for the shells of fur. The skin itself keeps all of its 245,000; the 22 shells around it take every fourth.
   No corner is new or moved: only another index over the same corners, chosen so that the shape stays in all four poses and the edges of the colours stay where they are.
     npm install --ignore-scripts meshoptimizer           (MIT, once, in a folder of its own: LIB)
     node thin_fur.mjs LIB OUT TWO [ONE]                  -> OUT/{1,2}.idx, {1,2}-{sit,lie,sleep}.idx, read by pack_live.py; TWO, ONE as there */
import { readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
const PART = .22, [lib, out, two, one] = process.argv.slice(2), { MeshoptSimplifier: M } = await import(resolve(lib) + '/node_modules/meshoptimizer/index.js'); await M.ready;
const POSES = ['sit', 'lie', 'sleep'], ab = f => { const b = readFileSync(f); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) };
/* corners: place / normal / hair / colours / pose places, everything about 0..1 */
function thin(index, n, base, stride, resting) {
  const v = new DataView(base), P = new Float32Array(n * 3), K = 3 + 3 + 3 + resting.length * 3, W = [.35, .35, .35, .25, .25, .25, .6, .6, .4, ...resting.flatMap(() => [.8, .8, .8])], T = new Float32Array(n * K);
  for (let i = 0; i < n; i++) {
    const o = i * stride; for (let k = 0; k < 3; k++) { P[i * 3 + k] = v.getUint16(o + k * 2, true) / 65535; T[i * K + k] = v.getInt8(o + 8 + k) / 127; T[i * K + 3 + k] = v.getInt8(o + 12 + k) / 127; T[i * K + 6 + k] = k < 2 ? v.getUint8(o + 16 + k) / 255 : v.getUint8(o + 22) / 255 }
    resting.forEach(([r, s, at], j) => { for (let k = 0; k < 3; k++) T[i * K + 9 + j * 3 + k] = r.getUint16(i * s + at + k * 2, true) / 65535 })
  }
  const want = Math.floor(index.length * PART / 3) * 3, [t, e] = M.simplifyWithAttributes(index, P, 3, T, K, W, null, want, .02, ['RegularizeLight']); return [t, e]
}
for (const [v, dir] of [[1, one], [2, two]]) if (dir) {
  const from = dir.replace(/\/*$/, '/');
  const J = JSON.parse(readFileSync(from + 'cat.json')), raw = ab(from + 'cat.bin'), n = J.nv, poses = POSES.map(k => ab(from + 'pose-' + k + '.bin')), show = (name, a, [t, e]) => { writeFileSync(`${out}/${name}.idx`, new Uint8Array(t.buffer, t.byteOffset, t.byteLength)); console.log(name.padEnd(8), a.length / 3, '->', t.length / 3, 'triangles, off by at most', (e * 90).toFixed(3), 'cm') };
  const fur = new Uint32Array(raw, n * 32, J.nb); show(String(v), fur, thin(fur, n, raw, 32, poses.map(p => [new DataView(p), 16, 0])));
  POSES.forEach((k, j) => { const [c, i] = J.poses[k].slice(5), at = n * 16 + J.wh.length * 4, own = poses[j].slice(at, at + c * 48), index = new Uint32Array(poses[j].slice(at + c * 48, at + c * 48 + i * 4)); show(v + '-' + k, index, thin(index, c, own, 48, [[new DataView(own), 48, 32]])) })
}
