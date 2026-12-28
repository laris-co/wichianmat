/* stage.js: the browser's side of stage.wasm (Rust, engine/src). The engine thinks and draws; here it gets WebGL 2, the pictures and the place of every cell.
   No WebGL 2, no WebAssembly, nothing to unfold her files with, or the graphics card gives up? Then this returns nothing (or calls gone) and the plain pictures of the page do the work. */
async function stage({ canvas: cv, wasm, cells, place, moved, ready: full, gone }) {
  const g = cv.getContext('webgl2', { alpha: true, premultipliedAlpha: true, antialias: false, depth: false, stencil: false, powerPreference: 'high-performance' });
  if (!g || !self.WebAssembly || !self.DecompressionStream) return null;
  let E, dead = false; const O = [null], put = o => o ? O.push(o) - 1 : 0, F = () => new Float32Array(E.memory.buffer), text = (p, n) => new TextDecoder().decode(new Uint8Array(E.memory.buffer, p, n));
  const T = g.TEXTURE_2D, tex = (min, mag) => { const t = g.createTexture(); g.bindTexture(T, t); for (const [k, v] of [[g.TEXTURE_MIN_FILTER, min], [g.TEXTURE_MAG_FILTER, mag], [g.TEXTURE_WRAP_S, g.CLAMP_TO_EDGE], [g.TEXTURE_WRAP_T, g.CLAMP_TO_EDGE]]) g.texParameteri(T, k, v); return t };
  const beside = g.getExtension('KHR_parallel_shader_compile'), program = (v, vn, f, fn, k, kn) => {
    const p = g.createProgram(); if (kn) g.transformFeedbackVaryings(p, text(k, kn).split(','), g.INTERLEAVED_ATTRIBS); for (const [k, s] of [[g.VERTEX_SHADER, text(v, vn)], [g.FRAGMENT_SHADER, text(f, fn)]]) { const h = g.createShader(k); g.shaderSource(h, s); g.compileShader(h); g.attachShader(p, h) } g.linkProgram(p); return p
  }, wrong = p => g.getProgramParameter(p, g.LINK_STATUS) ? '' : 'shader: ' + g.getAttachedShaders(p).map(h => g.getShaderInfoLog(h)).join('') + g.getProgramInfoLog(p);
  const gl = {
    program(...a) { const p = program(...a), w = wrong(p); if (w) throw Error(w); return put(p) }, begin_program: (...a) => put(program(...a)),
    program_ready(i) { const p = O[i]; if (beside && !g.getProgramParameter(p, beside.COMPLETION_STATUS_KHR)) return 0; const w = wrong(p); if (w) console.warn(w); return w ? 2 : 1 },
    uniform: (p, n, l) => put(g.getUniformLocation(O[p], text(n, l))), say: (p, l) => console.log(text(p, l)), use_program: p => g.useProgram(O[p]),
    u1i: (u, a) => g.uniform1i(O[u], a), u1f: (u, a) => g.uniform1f(O[u], a), u2f: (u, a, b) => g.uniform2f(O[u], a, b), u3f: (u, a, b, c) => g.uniform3f(O[u], a, b, c), u4f: (u, a, b, c, d) => g.uniform4f(O[u], a, b, c, d),
    u_mat4: (u, p) => g.uniformMatrix4fv(O[u], false, F(), p >> 2, 16),
    enable: c => g.enable(c), disable: c => g.disable(c), depth_mask: v => g.depthMask(!!v), color_mask: v => g.colorMask(!!v, !!v, !!v, !!v), blend: (a, b, c, d) => g.blendFuncSeparate(a, b, c, d),
    viewport: (x, y, w, h) => g.viewport(x, y, w, h), scissor: (x, y, w, h) => g.scissor(x, y, w, h), clear_color: (r, a, b, c) => g.clearColor(r, a, b, c), clear: m => g.clear(m),
    texture(u, t) { g.activeTexture(g.TEXTURE0 + u); g.bindTexture(T, O[t]) },
    new_texture: () => put(tex(g.NEAREST, g.NEAREST)), float_texture(t, w, h, p, n) { g.bindTexture(T, O[t]); g.texImage2D(T, 0, g.RGBA32F, w, h, 0, g.RGBA, g.FLOAT, F(), p >> 2) },
    points_into(b, n) { const F = g.TRANSFORM_FEEDBACK_BUFFER; g.bindBuffer(g.ARRAY_BUFFER, null); /* a buffer that is written must not be bound anywhere else */ g.bindBufferBase(F, 0, O[b]); g.enable(g.RASTERIZER_DISCARD); g.beginTransformFeedback(g.POINTS); g.drawArrays(g.POINTS, 0, n); g.endTransformFeedback(); g.disable(g.RASTERIZER_DISCARD); g.bindBufferBase(F, 0, null) },
    vao: v => g.bindVertexArray(O[v]), draw: (m, a, n) => g.drawArrays(m, a, n), draw_indexed: (m, n, b) => g.drawElements(m, n, g.UNSIGNED_INT, b),
    new_target: () => put({ f: g.createFramebuffer(), many: g.createFramebuffer(), c: g.createRenderbuffer(), d: g.createRenderbuffer(), t: tex(g.LINEAR, g.LINEAR), id: 0 }),
    size_target(i, w, h, n) {
      const t = O[i]; t.w = w; t.h = h; g.bindTexture(T, t.t); g.texImage2D(T, 0, g.RGBA8, w, h, 0, g.RGBA, g.UNSIGNED_BYTE, null);
      for (const [r, k, a] of [[t.c, g.RGBA8, g.COLOR_ATTACHMENT0], [t.d, g.DEPTH_COMPONENT24, g.DEPTH_ATTACHMENT]]) { g.bindRenderbuffer(g.RENDERBUFFER, r); g.renderbufferStorageMultisample(g.RENDERBUFFER, Math.min(n, g.getParameter(g.MAX_SAMPLES)), k, w, h); g.bindFramebuffer(g.FRAMEBUFFER, t.many); g.framebufferRenderbuffer(g.FRAMEBUFFER, a, g.RENDERBUFFER, r) }
      g.bindFramebuffer(g.FRAMEBUFFER, t.f); g.framebufferTexture2D(g.FRAMEBUFFER, g.COLOR_ATTACHMENT0, T, t.t, 0); g.bindFramebuffer(g.FRAMEBUFFER, null)
    },
    target_texture: i => O[i].id ||= put(O[i].t), into_target: i => g.bindFramebuffer(g.FRAMEBUFFER, O[i].many),
    finish_target(i) { const t = O[i]; g.disable(g.SCISSOR_TEST); g.bindFramebuffer(g.READ_FRAMEBUFFER, t.many); g.bindFramebuffer(g.DRAW_FRAMEBUFFER, t.f); g.blitFramebuffer(0, 0, t.w, t.h, 0, 0, t.w, t.h, g.COLOR_BUFFER_BIT, g.NEAREST); g.invalidateFramebuffer(g.READ_FRAMEBUFFER, [g.COLOR_ATTACHMENT0, g.DEPTH_ATTACHMENT]); g.bindFramebuffer(g.FRAMEBUFFER, null) }
  };
  const stop = why => { if (dead) return; dead = true; cv.remove(); gone && gone(why) };
  cv.addEventListener('webglcontextlost', e => { e.preventDefault(); stop('the graphics card gave the canvas back') });
  try {
    const r = fetch(wasm), i = await WebAssembly.instantiateStreaming(r, { gl }).catch(async () => WebAssembly.instantiate(await (await fetch(wasm)).arrayBuffer(), { gl })); E = i.instance.exports;
    g.pixelStorei(g.UNPACK_COLORSPACE_CONVERSION_WEBGL, g.NONE); E.start(cells.length)
  } catch (e) { console.warn('stage:', e); stop(String(e)); return null }
  /* pictures: read and unpacked beside the page's own work, then one a frame to the graphics card */
  const ready = [], asked = new Map();
  const picture = (i, k, img) => {
    const src = img.currentSrc || img.src, key = i + '.' + k; if (!src || asked.get(key) === src) return; asked.set(key, src);
    fetch(src).then(r => r.ok ? r.blob() : Promise.reject(r.status)).then(b => createImageBitmap(b, { premultiplyAlpha: 'none', colorSpaceConversion: 'none' })).then(b => ready.push([i, k, b, key, src]), () => asked.delete(key))
  }, had = new Map();
  const upload = () => {
    const [i, k, b, key, src] = ready.shift(); if (asked.get(key) !== src) return b.close();
    const t = tex(g.LINEAR_MIPMAP_LINEAR, g.LINEAR); g.texImage2D(T, 0, g.RGBA8, g.RGBA, g.UNSIGNED_BYTE, b); g.generateMipmap(T);
    const id = put(t); if (E.picture(i, k, id, b.width, b.height)) full(i); b.close(); if (had.has(key)) { g.deleteTexture(O[had.get(key)]); O[had.get(key)] = null } had.set(key, id)
  };
  /* the live cat: a worker fetches her folded files and unfolds them (pack_live.py), here they go to the graphics card, one buffer a frame */
  let hand, nr = 0, base = '', version = ''; const jobs = new Map(), bodies = [], there = [], poses = new Map(), next = () => new Promise(requestAnimationFrame), POSES = ['sit', 'lie', 'sleep'];
  let rolled = -1e9; addEventListener('scroll', () => { rolled = performance.now() }, { passive: true })
  const files = name => new Promise((ok, no) => {
    hand ||= Object.assign(new Worker(URL.createObjectURL(new Blob(['onmessage=' + unfold]))), { onmessage({ data: [n, parts] }) { const [ok, no] = jobs.get(n); jobs.delete(n); parts ? ok(parts) : no(Error('not loaded')) } });
    jobs.set(++nr, [ok, no]); hand.postMessage([nr, new URL(base + name + '.pack' + version, document.baseURI).href])
  });
  const A = g.ARRAY_BUFFER, I = g.ELEMENT_ARRAY_BUFFER, card = async (kind, ...parts) => {
    await next(); if (dead) throw Error('gone'); const b = g.createBuffer(); g.bindVertexArray(null); g.bindBuffer(kind, b); g.bufferData(kind, parts.reduce((n, p) => n + p.byteLength, 0), g.STATIC_DRAW); let at = 0; for (const p of parts) { g.bufferSubData(kind, at, p); at += p.byteLength } return b
  }, skin = (index, ...from) => {
    const v = g.createVertexArray(); g.bindVertexArray(v); if (index) g.bindBuffer(I, index);
    for (const [b, stride, list] of from) { g.bindBuffer(A, b); for (const [at, n, type, o] of list) { g.enableVertexAttribArray(at); if (at === 5 && type === U1) g.vertexAttribIPointer(at, n, type, stride, o); else g.vertexAttribPointer(at, n, type, type !== g.FLOAT, stride, o) } } g.bindVertexArray(null); return put(v)
  }, U2 = g.UNSIGNED_SHORT, S1 = g.BYTE, U1 = g.UNSIGNED_BYTE, STAND = [[0, 4, U2, 0], [1, 4, S1, 8], [2, 4, S1, 12], [3, 4, U1, 16], [4, 4, U1, 20], [5, 4, U1, 24], [6, 4, U1, 28]], REST = o => [[7, 4, U2, o], [8, 4, S1, o + 8], [9, 4, S1, o + 12]], HAIR = at => [[at, 3, g.FLOAT, 0]];
  /* what is worked out for a corner once a picture (place, normal, hair, grain, length: 14 numbers), and what is drawn from it */
  const worked = n => { const b = g.createBuffer(); g.bindBuffer(A, b); g.bufferData(A, n * 56, g.DYNAMIC_COPY); return b }, coat = (index, own, stride, now) => skin(index, [own, stride, [[0, 4, U2, 0], [3, 4, U1, 16], [4, 4, U1, 20]]], [now, 56, [[1, 3, g.FLOAT, 0], [2, 3, g.FLOAT, 12], [5, 3, g.FLOAT, 24], [6, 3, g.FLOAT, 36], [7, 2, g.FLOAT, 48]]]);
  const body = v => bodies[v] ||= (async () => {
    const [p, fur, bare, hair, few] = await files(v + 1), b = { p: await card(A, p), i: await card(I, fur, bare), h: await card(A, hair), f: await card(I, few) };
    const n = p.byteLength / 32, now = worked(n); while (performance.now() - rolled < 150) await next(); if (dead) throw Error('gone')  // the first picture of her makes the graphics card build its programs, 0.1 to 0.2 s: never in the middle of a scroll
    E.cat_body(v, skin(null, [b.p, 32, STAND]), n, put(now), coat(b.i, b.p, 32, now), coat(b.f, b.p, 32, now), skin(null, [b.h, 12, HAIR(0)]), (fur.byteLength + bare.byteLength) / 4, few.byteLength / 4, hair.byteLength / 12); there[v] = true; return b
  })().catch(e => { bodies[v] = null; throw e }), pose = (v, k, first) => {
    const key = v + '.' + k; if (!poses.has(key)) poses.set(key, (async () => {
      const b = await body(v), [p, hair, fold, index, few] = await files(v + 1 + '-' + POSES[k]), q = await card(A, p), h = await card(A, hair), f = await card(A, fold), i = await card(I, index), i2 = await card(I, few);
      const n = fold.byteLength / 48, now = worked(n); await first; E.cat_pose(v, k, skin(null, [b.p, 32, STAND], [q, 16, REST(0)]), skin(null, [b.h, 12, HAIR(0)], [h, 12, HAIR(7)]), skin(null, [f, 48, [...STAND, ...REST(32)]]), put(now), coat(i, f, 48, now), coat(i2, f, 48, now), n, index.byteLength / 4, few.byteLength / 4)
    })().catch(e => { poses.delete(key); throw e })); return poses.get(key)
  };
  const cat = {
    /* she comes to live in this cell: version two first, her older self when somebody asks for it */
    async wake(cell, folder, still) { [base, version = ''] = folder.split(/(?=\?)/); g.vertexAttribI4ui(5, 0, 0, 0, 0); const at = E.cat_wake(cell, still ? 1 : 0), [m] = await files('moves'); new Uint8Array(E.memory.buffer, at, m.byteLength).set(new Uint8Array(m)); await body(1); cat.awake = true },
    async old() { const k = E.cat_does() - 4; await body(0); if (k >= 0) await pose(0, k) },
    /* the pose is fetched when it is wanted; until then she stands and waits. She lies down as soon as version two's pose is told: with both versions in sight that one waits for the other */
    async act(what, both) { E.cat_act(what); if (what < 4) return; const k = what - 4, one = both && there[0] && pose(0, k).catch(() => {}); await pose(1, k, one); if (bodies[0]) pose(0, k).catch(() => {}) }, awake: false
  };
  /* where things are: read once after the layout changes, never while scrolling */
  let P = null, shown = true, H = 0, ratio = 0;
  const measure = () => {
    if (dead) return; const y = scrollY, x = scrollX, R = cells.map(c => { const r = c.getBoundingClientRect(); return [r.left + x, r.top + y, r.width, r.height] }), real = ratio = devicePixelRatio || 1;
    let step = 1; while (step < 8 && Math.abs(step * real - Math.round(step * real)) > .01) step++;
    const down = v => Math.floor(v / step) * step, up = v => Math.ceil(v / step) * step, l = Math.max(0, down(Math.min(...R.map(r => r[0])))), w = up(Math.max(...R.map(r => r[0] + r[2]))) - l, a = Math.max(0, down(Math.min(...R.map(r => r[1])))), b = up(Math.max(...R.map(r => r[1] + r[3]))), W = innerHeight;
    if (w < 2 || b - a < 2) return;
    /* a large window at two pixels a point: the canvas gets lower, not softer. The bar of a phone comes and goes: the canvas keeps its size */
    const p = Math.min(real, 3), most = down(16e6 / (w * p * p)); let h = Math.min(b - a, up(W + 2 * Math.max(240, W * .4)), Math.max(up(W + 480), most)); if (h < H && h > H * .75 && H <= Math.min(b - a, most)) h = H; H = h;
    const q = Math.min(p, Math.sqrt(16e6 / (w * h)), g.getParameter(g.MAX_TEXTURE_SIZE) / Math.max(w, h)), pw = Math.round(w * q), ph = Math.round(h * q);
    R.forEach((r, i) => E.cell(i, ...r, ...place(i, r))); const now = [l, w, h, q, W, a, b].join(); if (now === P) return; P = now;
    if (cv.width !== pw || cv.height !== ph) { cv.width = pw; cv.height = ph } cv.style.width = w + 'px'; cv.style.height = h + 'px'; E.view(l, h, pw, ph, pw / w, W, a, b, step)
  };
  const S = { E, g, picture, measure, cat, busy: 0, drew: 0, bytes: 0, get dead() { return dead }, get pixels() { return cv.width * cv.height },
    /* one step: called once a frame by the page */
    frame(t) {
      if (dead) return 0; if ((devicePixelRatio || 1) !== ratio) measure(); const t0 = performance.now(); if (ready.length) upload();
      const s = E.frame(t, scrollY); if (s & 64) { stop('this graphics card cannot draw her'); return 0 } if (s & 2) cv.style.transform = `translate3d(${E.left()}px,${E.top()}px,0)`; const on = !(s & 8); if (on !== shown) { shown = on; cv.style.visibility = on ? '' : 'hidden' }
      if (s & 4) moved(new Float32Array(E.memory.buffer, E.marks(), cells.length)); if (s & 1) { S.drew++; S.busy = S.busy * .9 + (performance.now() - t0) * .1 } return s
    } };
  document.addEventListener('visibilitychange', () => dead || E.again()); measure(); return S
}
/* runs in a worker: one deflate stream, first how many parts there are, then kind, stride and count of each */
async function unfold({ data: [n, url] }) {
  try {
    const r = await fetch(url); if (!r.ok) throw r.status; const b = new Uint8Array(await new Response(r.body.pipeThrough(new DecompressionStream('deflate'))).arrayBuffer()), parts = new DataView(b.buffer).getUint32(0, true), head = new Uint32Array(b.buffer, 4, parts * 3), out = [];
    for (let i = 0, a = 4 + parts * 12; i < parts; i++) {
      const kind = head[i * 3], s = head[i * 3 + 1], c = head[i * 3 + 2]; let o;
      if (kind === 1) { o = new Uint8Array(s * c); for (let p = 0, j = a; p < s; p++) for (let k = p, v = 0, e = s * c; k < e; k += s) o[k] = v = v + b[j++] & 255 }
      else if (kind === 2) { o = new Uint32Array(c); for (let k = 0, v = 0; k < c; k++) { const z = b[a + k] | b[a + c + k] << 8 | b[a + 2 * c + k] << 16 | b[a + 3 * c + k] << 24; o[k] = v = v + (z >>> 1 ^ -(z & 1)) } }
      else o = b.slice(a, a + s * c);
      a += s * c; out.push(o.buffer)
    } postMessage([n, out], out)
  } catch (e) { postMessage([n, null]) }
}
