// 喜马拉雅三维地形 —— 主程序。地形和影像切成瓦片，飞到哪里下载哪里；不依赖任何外部库。
(async function main() {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const lerp = (a, b, t) => a + (b - a) * t;
  const RAD = Math.PI / 180;
  const R_EARTH = 6371000, R_MERC = 6378137, MERC = 20037508.342789244;
  const splash = (t) => { const e = $('splash'); if (e) e.textContent = t; };
  const TILES = new URLSearchParams(location.search).get('tiles') || (window.SCENE && SCENE.tiles) || 'tiles/';   // ?tiles=目录/ 可以换一套瓦片（测试用）

  // ───────────── 瓦片约定（和 build/tiling.py 一致）─────────────
  const IDX = await (await fetch(new URLSearchParams(location.search).get('index') || TILES + 'index.json')).json();   // ?index=文件 可以换一份范围（测试用）
  const IMG = IDX.img, DEM = IDX.dem, P = 32;
  const ZN_MIN = DEM.zmin + 3, ZN_MAX = DEM.zmax + 3;   // 节点比它用的地形瓦片深 3 级：一块瓦片正好分给 8×8 个节点
  const K = (z, x, y) => (z * 32768 + x) * 32768 + y;
  const tileSize = (z) => (2 * MERC) / 2 ** z;
  const cover = new Set(IDX.cover.cells.map(([x, y]) => K(IDX.cover.z, x, y)));
  const back = new Set(IDX.back.cells.map(([x, y]) => K(IDX.back.z, x, y)));
  const CZ = IDX.cover.z, BZ = IDX.back.z;
  const backAnc = new Set(), cover9 = new Set();
  for (const [x, y] of IDX.back.cells) for (let z = 0; z < BZ; z++) backAnc.add(K(z, x >> (BZ - z), y >> (BZ - z)));
  for (const [x, y] of IDX.cover.cells) cover9.add(K(CZ - 1, x >> 1, y >> 1));
  const hasBack = (z, x, y) => (z >= BZ ? back.has(K(BZ, x >> (z - BZ), y >> (z - BZ))) : backAnc.has(K(z, x, y)));
  const inCover = (z, x, y) => z >= CZ && cover.has(K(CZ, x >> (z - CZ), y >> (z - CZ)));
  const hasImg = (z, x, y) => z >= IMG.zmin && z <= IMG.zmax && (z <= IMG.zback ? hasBack(z, x, y) : inCover(z, x, y));
  const hasDem = (z, x, y) => z >= DEM.zmin && z <= DEM.zmax && (z <= DEM.zback ? hasBack(z, x, y) : z === CZ - 1 ? cover9.has(K(z, x, y)) : inCover(z, x, y));

  // 经纬度 ↔ 墨卡托
  const toMerc = (lon, lat) => [R_MERC * lon * RAD, R_MERC * Math.asinh(Math.tan(lat * RAD))];
  const toLonLat = (mx, my) => [mx / R_MERC / RAD, Math.atan(Math.sinh(my / R_MERC)) / RAD];
  const cosLat = (my) => 1 / Math.cosh(my / R_MERC);

  // ───────────── WebGL ─────────────
  const canvas = $('gl');
  const gl = canvas.getContext('webgl2', { antialias: true, alpha: false, powerPreference: 'high-performance' });
  if (!gl) { splash('这个浏览器不支持 WebGL2，无法显示。'); return; }
  const aniso = gl.getExtension('EXT_texture_filter_anisotropic');
  const ANISO = aniso ? Math.min(8, gl.getParameter(aniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT)) : 0;

  function program(vs, fs) {
    const mk = (type, src) => {
      const s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    };
    const p = gl.createProgram();
    gl.attachShader(p, mk(gl.VERTEX_SHADER, vs));
    gl.attachShader(p, mk(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const cache = {};
    return { p, u: (name) => (name in cache ? cache[name] : (cache[name] = gl.getUniformLocation(p, name))) };
  }
  const progT = program(VS_TERRAIN, FS_TERRAIN);
  const progS = program(VS_SKY, FS_SKY);

  // 一块 32×32 格的网格，所有地形节点共用；外圈多一圈裙边遮住接缝
  const patch = (() => {
    const v = [], idx = [], id = (i, j) => j * (P + 1) + i;
    for (let j = 0; j <= P; j++) for (let i = 0; i <= P; i++) v.push(i, j, 0);
    for (let j = 0; j < P; j++) for (let i = 0; i < P; i++) idx.push(id(i, j), id(i, j + 1), id(i + 1, j), id(i + 1, j), id(i, j + 1), id(i + 1, j + 1));
    const per = [];
    for (let i = 0; i < P; i++) per.push([i, 0]);
    for (let j = 0; j < P; j++) per.push([P, j]);
    for (let i = P; i > 0; i--) per.push([i, P]);
    for (let j = P; j > 0; j--) per.push([0, j]);
    const base = v.length / 3;
    for (const [i, j] of per) v.push(i, j, 1);
    for (let k = 0; k < per.length; k++) {
      const k2 = (k + 1) % per.length, a = id(...per[k]), b = id(...per[k2]);
      idx.push(a, base + k, b, b, base + k, base + k2);
    }
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(v), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(idx), gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    return { vao, count: idx.length };
  })();

  // ───────────── 瓦片的下载、解码和缓存 ─────────────
  let frameNo = 0, dirty = true;
  async function inflate(buf) {
    const st = new Blob([buf]).stream().pipeThrough(new DecompressionStream('deflate'));
    return new Uint8Array(await new Response(st).arrayBuffer());
  }
  // 地形瓦片：量化后存平面预测的残差（之字形编码，低字节、高字节分开放），再 zlib
  async function decodeDem(buf) {
    const raw = await inflate(buf);
    if (raw[0] !== 1) throw new Error('地形瓦片版本不认识');
    const N = 257, n = N * N, q = raw[1] / 16, H = new Float32Array(n), lowp = raw.subarray(4, 4 + n), highp = raw.subarray(4 + n, 4 + 2 * n);
    let prev = new Int32Array(N), cur = new Int32Array(N);
    for (let j = 0, k = 0; j < N; j++) {
      for (let i = 0; i < N; i++, k++) {
        const u = lowp[k] | (highp[k] << 8), r = (u >>> 1) ^ -(u & 1);
        const p = j === 0 ? (i ? cur[i - 1] : 0) : i === 0 ? prev[0] : cur[i - 1] + prev[i] - prev[i - 1];
        cur[i] = p + r;
        H[k] = DEM.hmin + cur[i] * q;
      }
      const t = prev; prev = cur; cur = t;
    }
    // 瓦片分给 8×8 个节点，各记最低、最高海拔，用来裁剪和算距离
    const mn = new Float32Array(64), mx = new Float32Array(64);
    for (let b = 0; b < 8; b++) for (let a = 0; a < 8; a++) {
      let lo = Infinity, hi = -Infinity;
      for (let j = b * P; j <= b * P + P; j++) for (let i = a * P, k = j * N + i; i <= a * P + P; i++, k++) {
        const v = H[k];
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
      mn[b * 8 + a] = lo; mx[b * 8 + a] = hi;
    }
    return { H, mn, mx };
  }
  function demTexture(d) {
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, 257, 257, 0, gl.RED, gl.FLOAT, d.H);
    for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.NEAREST);
    for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, p, gl.CLAMP_TO_EDGE);
    return t;
  }
  function imgTexture(bmp) {
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB8, gl.RGB, gl.UNSIGNED_BYTE, bmp);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, p, gl.CLAMP_TO_EDGE);
    if (aniso) gl.texParameterf(gl.TEXTURE_2D, aniso.TEXTURE_MAX_ANISOTROPY_EXT, ANISO);
    return t;
  }

  const net = { active: 0, max: 12, ok: 0, fail: 0, bytes: 0 };
  const wanted = new Map();     // 这一帧想要但还没有的瓦片：entry → 优先级（小的先下）
  const uploads = [];           // 下载解码完、等着传给显卡的瓦片
  class Store {
    constructor(kind, budget) { this.kind = kind; this.budget = budget; this.map = new Map(); this.ready = 0; }
    entry(z, x, y) {
      const k = K(z, x, y);
      let e = this.map.get(k);
      if (!e) { e = { store: this, k, z, x, y, state: 0, tex: null, used: 0, tries: 0, retryAt: 0 }; this.map.set(k, e); }
      return e;
    }
    // 已经就绪就返回，否则 null
    get(z, x, y) {
      const e = this.map.get(K(z, x, y));
      if (e && e.state === 2) { e.used = frameNo; return e; }
      return null;
    }
    want(z, x, y, pri) {
      const e = this.entry(z, x, y);
      if (e.state === 0 && performance.now() >= e.retryAt) { const p = wanted.get(e); if (p === undefined || pri < p) wanted.set(e, pri); }
    }
    url(e) {
      // 瓦片可以分放在几个地方（SCENE.shards）：第一条匹配的规则给出根目录，都不匹配就用默认目录
      const hit = (window.SCENE && SCENE.shards || []).find((r) => r.kind === this.kind && e.z >= r.z[0] && e.z <= r.z[1]
        && (!r.x || (e.x >> (e.z - r.x[0]) >= r.x[1] && e.x >> (e.z - r.x[0]) <= r.x[2])));
      return `${hit ? hit.base : TILES}${this.kind}/${e.z}/${e.x}/${e.y}.${this.kind === 'dem' ? 'bin' : IMG.ext}`;
    }
    async load(e) {
      e.state = 1;
      net.active++;
      try {
        const r = await fetch(this.url(e));
        if (!r.ok) throw new Error('HTTP ' + r.status);
        if (this.kind === 'dem') {
          const buf = await r.arrayBuffer();
          net.bytes += buf.byteLength;
          e.data = await decodeDem(buf);
        } else {
          const blob = await r.blob();
          net.bytes += blob.size;
          e.data = await createImageBitmap(blob, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' }).catch(() => createImageBitmap(blob));
        }
        uploads.push(e);
        net.ok++;
      } catch (err) {
        net.fail++;
        e.state = 0;
        e.retryAt = performance.now() + (++e.tries > 3 ? 60000 : 1500 * e.tries);
      } finally {
        net.active--;
        dirty = true;
      }
    }
    finish(e) {
      if (this.kind === 'dem') { e.tex = demTexture(e.data); e.H = e.data.H; e.mn = e.data.mn; e.mx = e.data.mx; }
      else { e.tex = imgTexture(e.data); e.data.close(); }
      e.data = null;
      e.state = 2;
      e.used = frameNo;
      this.ready++;
    }
    // 超出预算时扔掉最久没用到的；最粗的几级一直留着垫底
    trim() {
      if (this.ready <= this.budget) return;
      const keepZ = (this.kind === 'dem' ? DEM.zmin : IMG.zmin) + 1;
      const old = [...this.map.values()].filter((e) => e.state === 2 && e.z > keepZ && e.used < frameNo - 30).sort((a, b) => a.used - b.used);
      for (const e of old) {
        if (this.ready <= this.budget * 0.85) break;
        gl.deleteTexture(e.tex);
        this.map.delete(e.k);
        this.ready--;
      }
    }
  }
  const dem = new Store('dem', 260), img = new Store('img', 240);
  function pump() {
    if (wanted.size && net.active < net.max) {
      const list = [...wanted.entries()].sort((a, b) => a[1] - b[1]);
      for (const [e] of list) {
        if (net.active >= net.max) break;
        if (e.state === 0) e.store.load(e);
      }
    }
    // 每帧只往显卡传几块，免得卡顿
    let budget = 6;
    while (uploads.length && budget > 0) {
      const e = uploads.shift();
      e.store.finish(e);
      budget -= e.store.kind === 'img' ? 2 : 1;
      dirty = true;
    }
    if (uploads.length) dirty = true;
  }

  // ───────────── 相机 ─────────────
  // 位置：墨卡托坐标 mx, my 和真实海拔 alt。画面以相机正下方为原点，东、北、上，单位是真实的米
  const cam = { mx: 0, my: 0, alt: 9000, yaw: 0, pitch: -0.2, fov: 52 * RAD };
  let kc = 1;   // 相机所在纬度的 cos：墨卡托米 × kc = 真实的米
  const basis = () => {
    const cp = Math.cos(cam.pitch), f = [Math.sin(cam.yaw) * cp, Math.cos(cam.yaw) * cp, Math.sin(cam.pitch)];
    const r = [Math.cos(cam.yaw), -Math.sin(cam.yaw), 0];
    const u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]];
    return { f, r, u };
  };
  // [经度, 纬度, 海拔] → [mx, my, alt]
  const toScene = (p) => { const m = toMerc(p[0], p[1]); return [m[0], m[1], p[2]]; };
  function aim(pos, tgt) {
    const k = cosLat(pos[1]), dx = (tgt[0] - pos[0]) * k, dy = (tgt[1] - pos[1]) * k;
    const dz = tgt[2] - (dx * dx + dy * dy) / (2 * R_EARTH) - pos[2];
    return { yaw: Math.atan2(dx, dy), pitch: Math.atan2(dz, Math.hypot(dx, dy)) };
  }
  function setCam(pos, tgt) {
    const a = aim(pos, tgt);
    Object.assign(cam, { mx: pos[0], my: pos[1], alt: pos[2], yaw: a.yaw, pitch: a.pitch });
    dirty = true;
  }

  // 任意点的地面海拔：用已经下载的最细的那块地形
  function groundAlt(mx, my) {
    for (let z = DEM.zmax; z >= DEM.zmin; z--) {
      const s = tileSize(z), fx = (mx + MERC) / s, fy = (MERC - my) / s, tx = Math.floor(fx), ty = Math.floor(fy);
      const e = dem.map.get(K(z, tx, ty));
      if (!e || e.state !== 2) continue;
      e.used = frameNo;
      const u0 = (fx - tx) * 256, v0 = (fy - ty) * 256, i = Math.min(255, u0 | 0), j = Math.min(255, v0 | 0), u = u0 - i, v = v0 - j, k = j * 257 + i, H = e.H;
      return (H[k] * (1 - u) + H[k + 1] * u) * (1 - v) + (H[k + 257] * (1 - u) + H[k + 258] * u) * v;
    }
    return NaN;
  }

  // ───────────── 选节点：四叉树，近处细、远处粗 ─────────────
  const view = { expo: 0.31, lodPx: 5, far: 1.2e6 };
  let W = 1, Hh = 1;
  function resize() {
    const dpr = window.devicePixelRatio || 1;
    const cw = canvas.clientWidth, ch = canvas.clientHeight;
    const scale = Math.min(1, Math.sqrt(8.5e6 / (cw * ch * dpr * dpr))) * dpr; // 总像素封顶，5K 屏上不掉帧
    const w = Math.max(2, Math.round(cw * scale)), h = Math.max(2, Math.round(ch * scale));
    if (w !== W || h !== Hh) { W = canvas.width = w; Hh = canvas.height = h; dirty = true; }
  }
  window.addEventListener('resize', () => (dirty = true));

  const PV = new Float32Array(16);
  const planes = Array.from({ length: 6 }, () => [0, 0, 0, 0]);
  function matrices() {
    const { f, r, u } = basis();
    const t = Math.tan(cam.fov / 2), asp = W / Hh, near = 1, far = view.far;
    const A = 1 / (t * asp), B = 1 / t, C = (far + near) / (near - far), D = (2 * far * near) / (near - far);
    const rows = [
      [A * r[0], A * r[1], A * r[2], 0],
      [B * u[0], B * u[1], B * u[2], 0],
      [-C * f[0], -C * f[1], -C * f[2], D],
      [f[0], f[1], f[2], 0],
    ];
    for (let c = 0; c < 4; c++) for (let rr = 0; rr < 4; rr++) PV[c * 4 + rr] = rows[rr][c];
    const pl = (i, a, s) => { for (let c = 0; c < 4; c++) planes[i][c] = rows[3][c] + s * rows[a][c]; };
    pl(0, 0, 1); pl(1, 0, -1); pl(2, 1, 1); pl(3, 1, -1); pl(4, 2, 1); pl(5, 2, -1);
    return { f, r, u, t, asp };
  }
  // 相机坐标系里的点 → 屏幕（CSS 像素）；在相机后面时返回 null
  function project(rx, ry, rz) {
    const cw = PV[3] * rx + PV[7] * ry + PV[11] * rz + PV[15];
    if (cw <= 1) return null;
    const cx = (PV[0] * rx + PV[4] * ry + PV[8] * rz + PV[12]) / cw, cy = (PV[1] * rx + PV[5] * ry + PV[9] * rz + PV[13]) / cw;
    return [(cx * 0.5 + 0.5) * canvas.clientWidth, (0.5 - cy * 0.5) * canvas.clientHeight, cw];
  }

  const ROOTS = [];
  for (const k of backAnc) { const z = Math.floor(k / 32768 / 32768); if (z === ZN_MIN) ROOTS.push([Math.floor(k / 32768) % 32768, k % 32768]); }
  const drawList = [];
  let pixAngle = 1e-3;
  const levelRange = (zn) => { const q = (tileSize(zn) * kc) / P; return Math.max(260 * q, q / (view.lodPx * pixAngle)); };
  function visit(zn, x, y) {
    if (!hasBack(zn, x, y)) return;
    const T = dem.get(zn - 3, x >> 3, y >> 3);
    if (!T) { dem.want(zn - 3, x >> 3, y >> 3, zn - 5); return; }
    const b = (y & 7) * 8 + (x & 7), S = tileSize(zn), q = (S * kc) / P;
    const xa = (x * S - MERC - cam.mx) * kc, xb = xa + S * kc, yb = (MERC - y * S - cam.my) * kc, ya = yb - S * kc;
    const fx = Math.max(Math.abs(xa), Math.abs(xb)), fy = Math.max(Math.abs(ya), Math.abs(yb));
    const nx = clamp(0, xa, xb), ny = clamp(0, ya, yb);
    const za = T.mn[b] - (fx * fx + fy * fy) / (2 * R_EARTH) - q * 3 - cam.alt;
    const zb = T.mx[b] - (nx * nx + ny * ny) / (2 * R_EARTH) - cam.alt;
    for (let i = 0; i < 6; i++) {
      const p = planes[i];
      if (p[0] * (p[0] > 0 ? xb : xa) + p[1] * (p[1] > 0 ? yb : ya) + p[2] * (p[2] > 0 ? zb : za) + p[3] < 0) return;
    }
    const dx = Math.max(xa, 0, -xb), dy = Math.max(ya, 0, -yb), dz = Math.max(za, 0, -zb), dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
    if (zn < ZN_MAX && dist < levelRange(zn + 1) && hasDem(zn - 2, x >> 2, y >> 2)) {
      if (dem.get(zn - 2, x >> 2, y >> 2)) {
        for (let c = 0; c < 4; c++) visit(zn + 1, x * 2 + (c & 1), y * 2 + (c >> 1));
        return;
      }
      dem.want(zn - 2, x >> 2, y >> 2, zn + 1 + Math.min(0.9, dist / levelRange(zn + 1)));   // 细一级的地形还没到，先用这一级画
    }
    // 影像：想要比节点浅一级的那块（每个节点约 256 像素）；没到就先用已有的更粗的
    let zi = clamp(zn - 1, IMG.zmin, IMG.zmax), sh = zn - zi;
    while (zi > IMG.zmin && !hasImg(zi, x >> sh, y >> sh)) { zi--; sh++; }
    let I = img.get(zi, x >> sh, y >> sh);
    if (!I) {
      img.want(zi, x >> sh, y >> sh, zn + 0.3 + Math.min(0.9, dist / levelRange(zn)));
      for (let z = zi - 1, s = sh + 1; z >= IMG.zmin; z--, s++) {
        I = img.get(z, x >> s, y >> s);
        if (I) { sh = s; break; }
      }
    }
    drawList.push({ zn, x, y, T, I, sh, dist, xa, yb, q });
  }
  function select() {
    drawList.length = 0;
    wanted.clear();
    for (const r of ROOTS) visit(ZN_MIN, r[0], r[1]);
    drawList.sort((a, b) => a.dist - b.dist);
  }

  // 覆盖范围贴图：back 的每个 7 级格子占 8×8 格，边缘模糊，地形在数据边界淡出到天空
  const mask = (() => {
    const xs = IDX.back.cells.map((c) => c[0]), ys = IDX.back.cells.map((c) => c[1]);
    const pad = 1, n = 8, x0 = Math.min(...xs) - pad, y0 = Math.min(...ys) - pad;
    const w = (Math.max(...xs) - x0 + 1 + pad) * n, h = (Math.max(...ys) - y0 + 1 + pad) * n;
    let a = new Float32Array(w * h);
    for (const [x, y] of IDX.back.cells) for (let j = 0; j < n; j++) a.fill(1, ((y - y0) * n + j) * w + (x - x0) * n, ((y - y0) * n + j) * w + (x - x0) * n + n);
    for (let pass = 0; pass < 3; pass++) {
      const o = new Float32Array(w * h);
      for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
        let s = 0;
        for (let dj = -1; dj <= 1; dj++) for (let di = -1; di <= 1; di++) {
          const jj = j + dj, ii = i + di;
          if (jj >= 0 && jj < h && ii >= 0 && ii < w) s += a[jj * w + ii];
        }
        o[j * w + i] = s / 9;
      }
      a = o;
    }
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, w, h, 0, gl.RED, gl.UNSIGNED_BYTE, Uint8Array.from(a, (v) => Math.round(v * 255)));
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.LINEAR);
    for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, p, gl.CLAMP_TO_EDGE);
    const S = tileSize(BZ);
    return { tex, west: x0 * S - MERC, north: MERC - y0 * S, sx: 1 / (w / n * S), sy: 1 / (h / n * S) };
  })();
  const texBlank = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, texBlank);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB8, 1, 1, 0, gl.RGB, gl.UNSIGNED_BYTE, new Uint8Array([96, 92, 88]));

  // ───────────── 绘制 ─────────────
  const SUN = (() => {
    const az = IDX.sun.az * RAD, el = IDX.sun.el * RAD;
    return [Math.sin(az) * Math.cos(el), Math.cos(az) * Math.cos(el), Math.sin(el)];
  })();
  const K_SCENE = (22 * Math.sin(IDX.sun.el * RAD)) / Math.PI; // 反射率 1 的水平面在这个太阳高度下的亮度
  const stats = { nodes: 0, ms: 0, fps: 0 };
  function render() {
    const m = matrices();
    pixAngle = cam.fov / Hh;
    select();
    gl.viewport(0, 0, W, Hh);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    // 天空
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.depthMask(false);
    gl.useProgram(progS.p);
    gl.uniform3fv(progS.u('uF'), m.f); gl.uniform3fv(progS.u('uR'), m.r); gl.uniform3fv(progS.u('uU'), m.u);
    gl.uniform3fv(progS.u('uSun'), SUN);
    gl.uniform2f(progS.u('uTan'), m.t * m.asp, m.t);
    gl.uniform1f(progS.u('uCamAlt'), cam.alt); gl.uniform1f(progS.u('uK'), K_SCENE); gl.uniform1f(progS.u('uExpo'), view.expo);
    gl.bindVertexArray(null);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    // 地形：由近到远
    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(true);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(progT.p);
    gl.bindVertexArray(patch.vao);
    gl.uniformMatrix4fv(progT.u('uPV'), false, PV);
    gl.uniform1f(progT.u('uKc'), kc);
    gl.uniform1f(progT.u('uCamAlt'), cam.alt);
    gl.uniform3fv(progT.u('uSun'), SUN);
    gl.uniform1f(progT.u('uK'), K_SCENE); gl.uniform1f(progT.u('uExpo'), view.expo);
    gl.uniform1f(progT.u('uLogFar'), 1 / Math.log2(1 + view.far));
    gl.uniform1f(progT.u('uEncMax'), IMG.encMax);
    gl.uniform4f(progT.u('uMaskA'), (cam.mx - mask.west) * mask.sx, (mask.north - cam.my) * mask.sy, mask.sx, mask.sy);
    gl.uniform1i(progT.u('uH'), 0); gl.uniform1i(progT.u('uImg'), 1); gl.uniform1i(progT.u('uMask'), 2);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, mask.tex);
    const uNode = progT.u('uNode'), uDemOff = progT.u('uDemOff'), uImgRect = progT.u('uImgRect'), uRange = progT.u('uRange');
    let lastT = null, lastI = 0, lastZ = -1;
    for (const d of drawList) {
      if (d.T !== lastT) { gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, d.T.tex); lastT = d.T; }
      if (d.I !== lastI) { gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, d.I ? d.I.tex : texBlank); lastI = d.I; }
      if (d.zn !== lastZ) { gl.uniform1f(uRange, levelRange(d.zn)); lastZ = d.zn; }
      const sc = 1 / (1 << d.sh), mk = (1 << d.sh) - 1;
      gl.uniform4f(uNode, d.xa / kc, d.yb / kc, d.q / kc, d.q * 3);
      gl.uniform2i(uDemOff, (d.x & 7) * P, (d.y & 7) * P);
      if (d.I) gl.uniform4f(uImgRect, (d.x & mk) * sc, (d.y & mk) * sc, sc / P, sc / P);
      else gl.uniform4f(uImgRect, 0.5, 0.5, 0, 0);
      gl.drawElements(gl.TRIANGLES, patch.count, gl.UNSIGNED_SHORT, 0);
    }
    gl.bindVertexArray(null);
    stats.nodes = drawList.length;
  }

  // ───────────── 标注 ─────────────
  const labelBox = $('labels');
  let labels = [], showLabels = true;
  const LCELL = 9, lgrid = new Map();   // 按 9 级格子分桶，每帧只看相机周围的
  const REACH = { peak: 1, pass: 0.5, lake: 0.6, glacier: 0.45, place: 0.4 };
  fetch(TILES + 'labels.json').then((r) => (r.ok ? r.json() : null)).then((d) => {
    if (!d) return;
    // 全分辨率范围之外（远景背景里）只留最重要的地名
    const sc = tileSize(CZ), far = (m) => !cover.has(K(CZ, Math.floor((m[0] + MERC) / sc), Math.floor((MERC - m[1]) / sc)));
    labels = d.labels.map((L) => ({ L, m: toMerc(L.lon, L.lat) })).filter(({ L, m }) => L.r >= 70 || !far(m)).map(({ L, m }, i) => {
      const s = tileSize(LCELL);
      const o = { ...L, i, mx: m[0], my: m[1], el: null, shown: false, reach: Math.min(300e3, 8000 * 2 ** (L.r / 16) * (REACH[L.k] || 0.5)) };
      const key = K(LCELL, Math.floor((m[0] + MERC) / s), Math.floor((MERC - m[1]) / s));
      if (!lgrid.has(key)) lgrid.set(key, []);
      lgrid.get(key).push(o);
      return o;
    });
    dirty = true;
  }).catch(() => {});
  function labelEl(L, ground) {
    const el = document.createElement('div');
    el.className = 'lb ' + L.k;
    const sub = L.k === 'peak' || L.k === 'pass' ? (L.ele ? `${L.ele} m` : '') : L.k === 'lake' && ground === ground ? `湖面 ${Math.round(ground)} m` : '';
    el.innerHTML = `<b></b>` + (sub ? `<span>${sub}</span>` : '');
    el.firstChild.textContent = L.n;
    labelBox.appendChild(el);
    el.style.display = 'block';
    L.w = el.offsetWidth; L.h = el.offsetHeight;
    el.style.display = 'none';
    L.el = el;
  }
  // 从相机到目标点之间有没有被山挡住
  function blocked(L, rx, ry, rz) {
    const n = 40, d2 = rx * rx + ry * ry;
    for (let i = 2; i < n; i++) {
      const t = i / n, g = groundAlt(lerp(cam.mx, L.mx, t), lerp(cam.my, L.my, t));
      if (g > cam.alt + rz * t + (d2 * t * t) / (2 * R_EARTH) + 20) return true;
    }
    return false;
  }
  const placed = [];
  let shownLabels = [];
  function updateLabels() {
    placed.length = 0;
    const cw = canvas.clientWidth, ch = canvas.clientHeight, next = [];
    if (showLabels && labels.length) {
      for (const id of ['panel', 'hud', 'flightbar']) { // 面板、状态栏、航线条占着的地方不放标注
        const el = $(id), st = getComputedStyle(el);
        if (st.display === 'none' || st.opacity === '0') continue;
        const r = el.getBoundingClientRect();
        placed.push([r.left - 4, r.right + 4, r.top - 4, r.bottom + 4]);
      }
      // 相机周围的候选，按重要程度排序，先到先得
      const s = tileSize(LCELL), cx = Math.floor((cam.mx + MERC) / s), cy = Math.floor((MERC - cam.my) / s), R = 5, cand = [];
      for (let y = cy - R; y <= cy + R; y++) for (let x = cx - R; x <= cx + R; x++) {
        const b = lgrid.get(K(LCELL, x, y));
        if (!b) continue;
        for (const L of b) {
          const rx = (L.mx - cam.mx) * kc, ry = (L.my - cam.my) * kc;
          if (rx * rx + ry * ry < L.reach * L.reach) cand.push(L);
        }
      }
      cand.sort((a, b) => a.i - b.i);
      for (const L of cand) {
        if (next.length >= 60) break;
        const rx = (L.mx - cam.mx) * kc, ry = (L.my - cam.my) * kc, g = groundAlt(L.mx, L.my);
        const top = Math.max(L.ele || 0, g === g ? g : 0), lift = L.k === 'peak' ? 90 : L.k === 'lake' ? 25 : 60;
        const rz = top + lift - (rx * rx + ry * ry) / (2 * R_EARTH) - cam.alt;
        const p = project(rx, ry, rz);
        if (!p || p[0] < 0 || p[1] < 0 || p[0] > cw || p[1] > ch || blocked(L, rx, ry, rz)) continue;
        if (!L.el) labelEl(L, g);
        const x0 = p[0] - L.w / 2 - 6, x1 = p[0] + L.w / 2 + 6, y0 = p[1] - L.h - 3, y1 = p[1] + 3;
        let ok = true;
        for (const r of placed) if (x0 < r[1] && x1 > r[0] && y0 < r[3] && y1 > r[2]) { ok = false; break; }
        if (!ok) continue;
        placed.push([x0, x1, y0, y1]);
        L.el.style.transform = `translate(${p[0].toFixed(1)}px,${p[1].toFixed(1)}px) translate(-50%,-100%)`;
        if (!L.shown) { L.el.style.display = 'block'; L.shown = true; }
        L.mark = frameNo;
        next.push(L);
      }
    }
    for (const L of shownLabels) if (L.mark !== frameNo) { L.el.style.display = 'none'; L.shown = false; }
    shownLabels = next;
  }

  // ───────────── 地点、航线 ─────────────
  const inData = (p) => { const s = tileSize(CZ); return cover.has(K(CZ, Math.floor((p[0] + MERC) / s), Math.floor((MERC - p[1]) / s))); };
  const GROUPS = SCENE.groups.map((g) => ({ title: g.title, views: g.views.map((v) => ({ name: v.name, p: toScene(v.p), l: toScene(v.l) })).filter((v) => inData(v.p)) })).filter((g) => g.views.length);
  const VIEWS = GROUPS.flatMap((g) => g.views);
  const START = { p: toScene(SCENE.start.p), l: toScene(SCENE.start.l) };
  const ROUTE = SCENE.route.map((w) => ({ p: toScene(w.p), l: toScene(w.l), s: w.s, cap: w.cap }));
  const rt = [0];
  for (let i = 0; i < ROUTE.length - 1; i++) rt.push(rt[i] + ROUTE[i].s);
  const ROUTE_LEN = rt[rt.length - 1];
  function spline(key, t) {
    let i = 0;
    while (i < rt.length - 2 && rt[i + 1] <= t) i++;
    const u = clamp((t - rt[i]) / (rt[i + 1] - rt[i]), 0, 1), u2 = u * u, u3 = u2 * u;
    const P0 = ROUTE[Math.max(0, i - 1)][key], P1 = ROUTE[i][key], P2 = ROUTE[i + 1][key], P3 = ROUTE[Math.min(ROUTE.length - 1, i + 2)][key];
    return [0, 1, 2].map((k) => 0.5 * (2 * P1[k] + (P2[k] - P0[k]) * u + (2 * P0[k] - 5 * P1[k] + 4 * P2[k] - P3[k]) * u2 + (3 * P1[k] - P0[k] - 3 * P2[k] + P3[k]) * u3));
  }
  let mode = 'free';
  const flight = { t: 0, playing: false };
  let glide = null; // 切换地点时的平滑过渡
  function applyFlight() {
    const t = clamp(flight.t, 0, ROUTE_LEN);
    setCam(spline('p', t), spline('l', t));
    $('flightSeek').value = Math.round((t / ROUTE_LEN) * 1000);
    let i = 0;
    while (i < rt.length - 1 && rt[i + 1] <= t) i++;
    $('flightCap').textContent = ROUTE[i].cap;
  }
  function setMode(m) {
    mode = m;
    glide = null;
    flight.playing = m === 'flight';
    document.body.classList.toggle('flying', m === 'flight');
    $('flightbar').classList.toggle('show', m === 'flight');
    dirty = true;
  }
  function goTo(v) {
    setMode('free');
    const a = aim(v.p, v.l), km = (Math.hypot(v.p[0] - cam.mx, v.p[1] - cam.my) * kc) / 1000;
    glide = { t: 0, dur: clamp(2.2 + km / 120, 2.2, 7), from: { ...cam }, to: { mx: v.p[0], my: v.p[1], alt: v.p[2], yaw: a.yaw, pitch: a.pitch } };
  }
  for (const g of GROUPS) {
    const h = document.createElement('h2'), box = document.createElement('div');
    h.textContent = g.title;
    box.className = 'grid';
    for (const v of g.views) {
      const b = document.createElement('button');
      b.textContent = v.name;
      b.onclick = () => goTo(v);
      box.appendChild(b);
    }
    $('views').append(h, box);
  }
  $('btnFlight').onclick = () => { flight.t = 0; setMode('flight'); applyFlight(); };
  $('btnLabels').onclick = () => { showLabels = !showLabels; $('btnLabels').classList.toggle('on', showLabels); dirty = true; };
  $('flightSeek').addEventListener('input', (e) => { flight.t = (e.target.value / 1000) * ROUTE_LEN; applyFlight(); });

  // ───────────── 操作 ─────────────
  const keys = new Set();
  window.addEventListener('keydown', (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.code === 'KeyH') document.body.classList.toggle('clean');
    else if (e.code === 'Escape') setMode('free');
    else if (e.code === 'Space') { if (mode === 'flight') flight.playing = !flight.playing; e.preventDefault(); }
    else { keys.add(e.code); if (e.code.startsWith('Arrow')) e.preventDefault(); }
  });
  window.addEventListener('keyup', (e) => keys.delete(e.code));
  window.addEventListener('blur', () => keys.clear());
  let drag = null;
  canvas.addEventListener('pointerdown', (e) => { if (mode === 'flight' && flight.playing) return; glide = null; drag = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener('pointerup', () => (drag = null));
  canvas.addEventListener('pointermove', (e) => {
    if (!drag) return;
    const k = cam.fov / canvas.clientHeight; // 拖多少像素，视线就转过这些像素对应的角度
    cam.yaw -= (e.clientX - drag[0]) * k;
    cam.pitch = clamp(cam.pitch + (e.clientY - drag[1]) * k, -1.55, 1.55);
    drag = [e.clientX, e.clientY];
    dirty = true;
  });
  // 沿视线到地面的距离（找不到就给个大数），滚轮每格前进它的一小部分
  function rayGround() {
    const { f } = basis(), fl2 = f[0] * f[0] + f[1] * f[1];
    let t = 20;
    for (let i = 0; i < 90; i++) {
      const g = groundAlt(cam.mx + (f[0] * t) / kc, cam.my + (f[1] * t) / kc);
      if (g > cam.alt + f[2] * t + (fl2 * t * t) / (2 * R_EARTH)) return t;
      t *= 1.12;
      if (t > 4e5) break;
    }
    return 4e5;
  }
  // 相机活动范围：全分辨率区域的外接矩形再放宽一些
  const LIMIT = (() => {
    const a = toMerc(IDX.bbox[0], IDX.bbox[1]), b = toMerc(IDX.bbox[2], IDX.bbox[3]), m = 90e3;
    return [a[0] - m, a[1] - m, b[0] + m, b[1] + m];
  })();
  function keepAbove() {
    cam.mx = clamp(cam.mx, LIMIT[0], LIMIT[2]); cam.my = clamp(cam.my, LIMIT[1], LIMIT[3]);
    const g = groundAlt(cam.mx, cam.my);
    if (g === g && cam.alt < g + 6) cam.alt = g + 6;
    if (cam.alt > 60000) cam.alt = 60000;
  }
  function move(v, step) { cam.mx += (v[0] * step) / kc; cam.my += (v[1] * step) / kc; cam.alt += v[2] * step; }
  canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    if (mode !== 'free') return;
    glide = null;
    move(basis().f, clamp(rayGround(), 80, 60000) * clamp(-e.deltaY * 0.0012, -0.3, 0.3));
    keepAbove();
    dirty = true;
  }, { passive: false });

  let speedShown = 0;
  function update(dt) {
    if (mode === 'flight') {
      if (flight.playing) {
        flight.t += dt;
        if (flight.t >= ROUTE_LEN) { flight.t = ROUTE_LEN; applyFlight(); setMode('free'); } else applyFlight();
      }
      return;
    }
    if (glide) {
      glide.t = Math.min(1, glide.t + dt / glide.dur);
      const e = glide.t * glide.t * (3 - 2 * glide.t), a = glide.from, b = glide.to;
      let dyaw = (b.yaw - a.yaw) % (2 * Math.PI);
      if (dyaw > Math.PI) dyaw -= 2 * Math.PI;
      if (dyaw < -Math.PI) dyaw += 2 * Math.PI;
      cam.mx = lerp(a.mx, b.mx, e); cam.my = lerp(a.my, b.my, e);
      cam.alt = lerp(a.alt, b.alt, e) + Math.sin(Math.PI * e) * Math.min(12000, Math.hypot(b.mx - a.mx, b.my - a.my) * kc * 0.08);
      cam.yaw = a.yaw + dyaw * e; cam.pitch = lerp(a.pitch, b.pitch, e);
      if (glide.t >= 1) glide = null;
      keepAbove();
      dirty = true;
      return;
    }
    const g = groundAlt(cam.mx, cam.my), agl = g === g ? cam.alt - g : 3000;
    const speed = clamp(agl * 0.5, 20, 6000) * (keys.has('ShiftLeft') || keys.has('ShiftRight') ? 4 : 1), step = speed * dt;
    const { f, r } = basis();
    const mv = [0, 0, 0];
    const add = (v, s) => { mv[0] += v[0] * s; mv[1] += v[1] * s; mv[2] += v[2] * s; };
    if (keys.has('KeyW')) add(f, 1);
    if (keys.has('KeyS')) add(f, -1);
    if (keys.has('KeyD')) add(r, 1);
    if (keys.has('KeyA')) add(r, -1);
    if (keys.has('KeyE')) add([0, 0, 1], 1);
    if (keys.has('KeyQ')) add([0, 0, 1], -1);
    const moved = mv[0] || mv[1] || mv[2];
    if (moved) { move(mv, step); keepAbove(); dirty = true; }
    const turn = (keys.has('ArrowRight') ? 1 : 0) - (keys.has('ArrowLeft') ? 1 : 0), nod = (keys.has('ArrowUp') ? 1 : 0) - (keys.has('ArrowDown') ? 1 : 0);
    if (turn || nod) { cam.yaw += turn * dt * 0.9; cam.pitch = clamp(cam.pitch + nod * dt * 0.7, -1.55, 1.55); dirty = true; }
    speedShown = moved ? speed : 0;
  }

  // ───────────── 状态栏 ─────────────
  function hud() {
    const [lon, lat] = toLonLat(cam.mx, cam.my), g = groundAlt(cam.mx, cam.my);
    let h = `<i><span>北纬</span>${lat.toFixed(4)}°</i><i><span>东经</span>${lon.toFixed(4)}°</i><i><span>海拔</span>${cam.alt.toFixed(0)} m</i>` +
      (g === g ? `<i><span>离地</span>${Math.max(0, cam.alt - g).toFixed(0)} m</i>` : '') + `<i><span>朝向</span>${((((cam.yaw / RAD) % 360) + 360) % 360).toFixed(0)}°</i>`;
    if (speedShown) h += `<i><span>速度</span>${speedShown.toFixed(0)} m/s</i>`;
    const left = wanted.size + net.active + uploads.length;
    if (left) h += `<i class="st">加载中 ${left}</i>`;
    $('hud').innerHTML = h;
  }
  setInterval(hud, 200);

  // ───────────── 启动：先把最粗的一层垫上，再开始画 ─────────────
  splash('正在加载地形…');
  setCam(START.p, START.l);
  kc = cosLat(cam.my);
  const first = [];
  for (const [x, y] of ROOTS) {
    first.push(dem.entry(DEM.zmin, x >> 3, y >> 3));
    if (hasImg(IMG.zmin, x, y)) first.push(img.entry(IMG.zmin, x, y));
  }
  await Promise.all([...new Set(first)].map((e) => e.store.load(e)));
  while (uploads.length) { const e = uploads.shift(); e.store.finish(e); }
  if (!dem.ready) { splash('加载失败：取不到地形数据'); return; }

  gl.clearColor(0, 0, 0, 1);
  let last = performance.now(), frames = 0, acc = 0;
  function frame(now) {
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    frameNo++;
    resize();
    update(dt);
    kc = cosLat(cam.my);
    if (dirty) {
      dirty = false;
      const t0 = performance.now();
      render();
      updateLabels();
      stats.ms = performance.now() - t0;
      frames++;
    }
    pump();
    if (frameNo % 90 === 0) { dem.trim(); img.trim(); }
    acc += dt;
    if (acc > 1) { stats.fps = frames / acc; frames = 0; acc = 0; }
    requestAnimationFrame(frame);
  }
  $('splash').remove();
  requestAnimationFrame(frame);

  // 调试接口
  stats.loadMs = Math.round(performance.now());
  window.scene = { IDX, cam, view, stats, net, dem, img, wanted, uploads, drawList, groundAlt, setCam, setMode, goTo, flight, applyFlight, toScene, toLonLat, VIEWS, ROUTE, gl, labels: () => labels, shown: () => shownLabels.length, redraw: () => (dirty = true) };
})().catch((e) => {
  console.error(e);
  const s = document.getElementById('splash');
  if (s) s.textContent = '加载失败：' + e.message;
});
