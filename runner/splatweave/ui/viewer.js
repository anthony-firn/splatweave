// A small WebGL2 viewer for .splat files (32 bytes per Gaussian: position and scale as float32 x 3, colour and
// opacity as uint8 x 4, rotation w x y z as uint8 x 4 mapped from -1..1). World y is up.
// Each Gaussian is one instanced quad; its data sits in a float texture; quads are drawn back to front in the order
// a counting sort by depth gives. Projection as in 3D Gaussian Splatting (EWA, 0.3 px blur added).
const FOV = 50 * Math.PI / 180; // across the shorter side of the canvas
const PER_ROW = 512, TEXELS = 4; // four RGBA32F texels per Gaussian: center+opacity, covariance (6), colour; 2048 wide

const VERTEX = `#version 300 es
precision highp float; precision highp int; precision highp sampler2D;
layout(location=0) in vec2 corner;
layout(location=1) in uint index;
uniform sampler2D data;
uniform vec3 eye, right, down, forward;
uniform vec2 viewport, focal;
out vec2 local; out vec4 color;
void main(){
  ivec2 at = ivec2(int(index % ${PER_ROW}u) * ${TEXELS}, int(index / ${PER_ROW}u));
  vec4 t0 = texelFetch(data, at, 0), t1 = texelFetch(data, at + ivec2(1, 0), 0);
  vec4 t2 = texelFetch(data, at + ivec2(2, 0), 0), t3 = texelFetch(data, at + ivec2(3, 0), 0);
  vec3 d = t0.xyz - eye; float z = dot(d, forward);
  if (z <= 0.05) { gl_Position = vec4(3., 3., 3., 1.); local = corner; color = vec4(0.); return; }
  float x = dot(d, right), y = dot(d, down);
  mat3 C = mat3(t1.x, t1.y, t1.z, t1.y, t1.w, t2.x, t1.z, t2.x, t2.y);
  vec2 lim = 1.3 * 0.5 * viewport / focal;
  float tx = clamp(x / z, -lim.x, lim.x), ty = clamp(y / z, -lim.y, lim.y);
  vec3 jx = (right - forward * tx) * focal.x / z, jy = (down - forward * ty) * focal.y / z;
  float a = dot(jx, C * jx) + 0.3, b = dot(jx, C * jy), c = dot(jy, C * jy) + 0.3;
  float mid = (a + c) * 0.5, rad = length(vec2((a - c) * 0.5, b));
  float major = max(0.1, mid + rad), minor = max(0.1, mid - rad);
  vec2 axis = abs(b) > 1e-6 ? normalize(vec2(b, major - a)) : (a >= c ? vec2(1., 0.) : vec2(0., 1.));
  vec2 radii = min(3. * sqrt(vec2(major, minor)), vec2(1024.));
  vec2 offset = axis * corner.x * radii.x + vec2(-axis.y, axis.x) * corner.y * radii.y;
  vec2 center = vec2(x, y) / z * focal + 0.5 * viewport;
  gl_Position = vec4((2. * (center + offset) / viewport - 1.) * vec2(1., -1.), 0., 1.);
  local = corner; color = vec4(t2.z, t2.w, t3.x, t0.w);
}`;

const FRAGMENT = `#version 300 es
precision highp float;
in vec2 local; in vec4 color; out vec4 outColor;
void main(){
  float r = dot(local, local); if (r > 1.) discard;
  float a = min(.99, color.a * exp(-4.5 * r)); if (a < 1. / 255.) discard;
  outColor = vec4(color.rgb * a, a);
}`;

export function parseSplat(buffer) {
  const n = Math.floor(buffer.byteLength / 32);
  if (!n || buffer.byteLength % 32) throw new Error('This is not a .splat file (its size is not a multiple of 32 bytes).');
  const f = new Float32Array(buffer, 0, n * 8), u = new Uint8Array(buffer);
  const rows = Math.ceil(n / PER_ROW), tex = new Float32Array(PER_ROW * TEXELS * 4 * rows);
  const pos = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const px = f[8 * i], py = f[8 * i + 1], pz = f[8 * i + 2], sx = f[8 * i + 3], sy = f[8 * i + 4], sz = f[8 * i + 5];
    const o = 32 * i;
    const r = u[o + 24] / 255, g = u[o + 25] / 255, bl = u[o + 26] / 255, al = u[o + 27] / 255;
    let w = (u[o + 28] - 128) / 128, x = (u[o + 29] - 128) / 128, y = (u[o + 30] - 128) / 128, z = (u[o + 31] - 128) / 128;
    const l = Math.hypot(w, x, y, z) || 1; w /= l; x /= l; y /= l; z /= l;
    // rotation matrix rows, then M = R S and the covariance M M^T
    const R = [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
      2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
      2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)];
    const M = [R[0] * sx, R[1] * sy, R[2] * sz, R[3] * sx, R[4] * sy, R[5] * sz, R[6] * sx, R[7] * sy, R[8] * sz];
    const c00 = M[0] * M[0] + M[1] * M[1] + M[2] * M[2], c01 = M[0] * M[3] + M[1] * M[4] + M[2] * M[5];
    const c02 = M[0] * M[6] + M[1] * M[7] + M[2] * M[8], c11 = M[3] * M[3] + M[4] * M[4] + M[5] * M[5];
    const c12 = M[3] * M[6] + M[4] * M[7] + M[5] * M[8], c22 = M[6] * M[6] + M[7] * M[7] + M[8] * M[8];
    const t = ((i / PER_ROW | 0) * PER_ROW * TEXELS + (i % PER_ROW) * TEXELS) * 4;
    tex.set([px, py, pz, al, c00, c01, c02, c11, c12, c22, r, g, bl], t);
    pos[3 * i] = px; pos[3 * i + 1] = py; pos[3 * i + 2] = pz;
  }
  return { n, rows, tex, pos };
}

export class SplatViewer {
  constructor(canvas, buffer) {
    const gl = canvas.getContext('webgl2', { alpha: false, antialias: false, depth: false });
    if (!gl) throw new Error('This browser has no WebGL2.');
    const data = parseSplat(buffer);
    this.gl = gl; this.canvas = canvas; this.count = data.n; this.pos = data.pos;
    const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; };
    const p = gl.createProgram();
    gl.attachShader(p, sh(gl.VERTEX_SHADER, VERTEX)); gl.attachShader(p, sh(gl.FRAGMENT_SHADER, FRAGMENT)); gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    this.program = p; this.u = {};
    for (const k of ['data', 'eye', 'right', 'down', 'forward', 'viewport', 'focal']) this.u[k] = gl.getUniformLocation(p, k);
    if (data.rows > gl.getParameter(gl.MAX_TEXTURE_SIZE)) throw new Error('Too many Gaussians for this device.');
    this.vao = gl.createVertexArray(); gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    this.order = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, this.order);
    gl.bufferData(gl.ARRAY_BUFFER, data.n * 4, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(1); gl.vertexAttribIPointer(1, 1, gl.UNSIGNED_INT, 0, 0); gl.vertexAttribDivisor(1, 1);
    gl.bindVertexArray(null);
    this.texture = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, this.texture);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.NEAREST], [gl.TEXTURE_MAG_FILTER, gl.NEAREST]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, PER_ROW * TEXELS, data.rows, 0, gl.RGBA, gl.FLOAT, data.tex);
    this.indices = new Uint32Array(data.n); this.depth = new Float32Array(data.n); this.counts = new Uint32Array(65536);
    // orbit around the middle of the Gaussians, far enough to see most of them
    const mid = [0, 1, 2].map((k) => (percentile(data.pos, k, data.n, 0.03) + percentile(data.pos, k, data.n, 0.97)) / 2);
    const dist = [];
    for (let i = 0; i < data.n; i += Math.max(1, data.n >> 14)) dist.push(Math.hypot(data.pos[3 * i] - mid[0], data.pos[3 * i + 1] - mid[1], data.pos[3 * i + 2] - mid[2]));
    dist.sort((a, b) => a - b);
    const spread = dist[Math.floor(0.97 * (dist.length - 1))] || 1; // (a few stray Gaussians far out do not shrink the view)
    this.target = mid; this.radius = Math.max(1e-3, spread / Math.sin(0.5 * FOV)); this.yaw = 0.6; this.pitch = 0.25;
    this.listen(); this.frame = 0; this.dirty = true; this.lastSort = null;
    const loop = () => { if (this.dirty) this.draw(); this.raf = requestAnimationFrame(loop); };
    this.raf = requestAnimationFrame(loop);
  }

  camera() {
    const cp = Math.cos(this.pitch), t = this.target;
    const eye = [t[0] + this.radius * cp * Math.sin(this.yaw), t[1] + this.radius * Math.sin(this.pitch), t[2] + this.radius * cp * Math.cos(this.yaw)];
    const fw = norm([t[0] - eye[0], t[1] - eye[1], t[2] - eye[2]]), right = norm(cross(fw, [0, 1, 0])), down = cross(fw, right);
    return { eye, forward: fw, right, down };
  }

  sort(cam) {
    const n = this.count, pos = this.pos, d = this.depth, f = cam.forward;
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < n; i++) { const z = (pos[3 * i] - cam.eye[0]) * f[0] + (pos[3 * i + 1] - cam.eye[1]) * f[1] + (pos[3 * i + 2] - cam.eye[2]) * f[2]; d[i] = z; if (z < lo) lo = z; if (z > hi) hi = z; }
    const counts = this.counts; counts.fill(0);
    const scale = 65535 / Math.max(hi - lo, 1e-9);
    for (let i = 0; i < n; i++) { const k = 65535 - ((d[i] - lo) * scale | 0); d[i] = k; counts[k]++; } // far first
    for (let k = 1; k < 65536; k++) counts[k] += counts[k - 1];
    for (let i = n - 1; i >= 0; i--) this.indices[--counts[d[i]]] = i;
    const gl = this.gl; gl.bindBuffer(gl.ARRAY_BUFFER, this.order); gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.indices);
  }

  draw() {
    this.dirty = false;
    const gl = this.gl, c = this.canvas, dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(c.clientWidth * dpr)), hgt = Math.max(1, Math.round(c.clientHeight * dpr));
    if (c.width !== w || c.height !== hgt) { c.width = w; c.height = hgt; }
    const cam = this.camera();
    this.sort(cam);
    const focal = 0.5 * Math.min(w, hgt) / Math.tan(0.5 * FOV);
    gl.viewport(0, 0, w, hgt); gl.clearColor(0.043, 0.051, 0.071, 1); gl.clear(gl.COLOR_BUFFER_BIT);
    gl.useProgram(this.program); gl.bindVertexArray(this.vao);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.texture); gl.uniform1i(this.u.data, 0);
    for (const k of ['eye', 'right', 'down', 'forward']) gl.uniform3fv(this.u[k], cam[k]);
    gl.uniform2f(this.u.viewport, w, hgt); gl.uniform2f(this.u.focal, focal, focal);
    gl.disable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.count);
    gl.bindVertexArray(null);
  }

  listen() {
    const c = this.canvas; let drag = null;
    this.handlers = {
      pointerdown: (e) => { drag = { x: e.clientX, y: e.clientY, pan: e.shiftKey || e.button === 2 }; c.setPointerCapture(e.pointerId); },
      pointermove: (e) => {
        if (!drag) return;
        const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.x = e.clientX; drag.y = e.clientY;
        if (drag.pan) {
          const cam = this.camera(), s = this.radius / c.clientHeight;
          for (let k = 0; k < 3; k++) this.target[k] -= (cam.right[k] * dx + cam.down[k] * dy) * s;
        } else {
          this.yaw -= dx * 0.008; this.pitch = Math.max(-1.5, Math.min(1.5, this.pitch + dy * 0.008));
        }
        this.dirty = true;
      },
      pointerup: () => { drag = null; },
      wheel: (e) => { e.preventDefault(); this.radius *= Math.exp(e.deltaY * 0.001); this.dirty = true; },
      contextmenu: (e) => e.preventDefault(),
      resize: () => { this.dirty = true; },
    };
    for (const [k, fn] of Object.entries(this.handlers)) (k === 'resize' ? window : c).addEventListener(k, fn, { passive: k !== 'wheel' });
  }

  dispose() {
    cancelAnimationFrame(this.raf);
    for (const [k, fn] of Object.entries(this.handlers)) (k === 'resize' ? window : this.canvas).removeEventListener(k, fn);
    const ext = this.gl.getExtension('WEBGL_lose_context'); if (ext) ext.loseContext();
  }
}

function percentile(pos, k, n, q) {
  const step = Math.max(1, Math.floor(n / 4096)), v = [];
  for (let i = 0; i < n; i += step) v.push(pos[3 * i + k]);
  v.sort((a, b) => a - b); return v[Math.floor(q * (v.length - 1))] || 0;
}
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
