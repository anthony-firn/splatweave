// WebGL2 view of a weave: a simple object, the cameras on their sphere, the links, and the clip at the current step.
// Draws only when something changes (or while turning).
import { shapeMesh } from "./shapes.js";

const R = 2.3; // sphere of cameras; the object fits in a ball of radius about 1.1
const VS_MESH = `#version 300 es
in vec3 a_pos; in vec3 a_nrm;
uniform mat4 u_mvp;
out vec3 v_nrm;
void main() { v_nrm = a_nrm; gl_Position = u_mvp * vec4(a_pos, 1.0); }`;
const FS_MESH = `#version 300 es
precision mediump float;
in vec3 v_nrm; uniform vec3 u_color; uniform vec3 u_light;
out vec4 o;
void main() { float l = 0.42 + 0.58 * abs(dot(normalize(v_nrm), u_light)); o = vec4(u_color * l, 1.0); }`; // (two-sided: faces are not all wound alike)
const VS_MARK = `#version 300 es
in vec3 a_pos; in vec4 a_col; in float a_size;
uniform mat4 u_mvp; uniform mat4 u_view; uniform float u_dpr; uniform vec2 u_fade;
out vec4 v_col; out float v_ring;
void main() {
  vec4 e = u_view * vec4(a_pos, 1.0);
  float f = 1.0 - 0.68 * smoothstep(u_fade.x, u_fade.y, -e.z);
  v_col = vec4(a_col.rgb, a_col.a * f);
  v_ring = a_size < 0.0 ? 1.0 : (a_size > 500.0 ? 2.0 : 0.0);
  gl_PointSize = (a_size > 500.0 ? a_size - 1000.0 : abs(a_size)) * u_dpr;
  gl_Position = u_mvp * vec4(a_pos, 1.0);
}`;
const FS_POINT = `#version 300 es
precision mediump float;
in vec4 v_col; in float v_ring; out vec4 o;
void main() {
  vec2 d = gl_PointCoord * 2.0 - 1.0; float r = dot(d, d);
  if (v_ring > 1.5) { float m = abs(d.x) + abs(d.y); if (m > 1.0) discard; o = vec4(v_col.rgb * v_col.a, v_col.a); return; }
  if (r > 1.0 || (v_ring > 0.5 && r < 0.42)) discard;
  o = vec4(v_col.rgb * v_col.a, v_col.a);
}`;
const FS_LINE = `#version 300 es
precision mediump float;
in vec4 v_col; in float v_ring; out vec4 o;
void main() { o = vec4(v_col.rgb * v_col.a, v_col.a); }`;

const FLAG = { made: 1, root: 2, added: 4, given: 8, made_now: 16, far: 32, exists: 64 };
const DIAMOND = 1000; // (a point size above this draws a diamond: a node added in a hole or at a crossing)

function compile(gl, vs, fs) {
  const p = gl.createProgram();
  for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    gl.attachShader(p, s);
  }
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  return p;
}

// Column-major 4x4 matrices.
function perspective(fov, aspect, near, far) {
  const f = 1 / Math.tan(fov / 2), nf = 1 / (near - far);
  return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0]);
}
function lookAt(eye, up) {
  const z = norm(eye), x = norm(cross(up, z)), y = cross(z, x);
  return new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, eye), -dot(y, eye), -dot(z, eye), 1]);
}
function mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    let s = 0;
    for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
    o[c * 4 + r] = s;
  }
  return o;
}
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a) => { const n = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / n, a[1] / n, a[2] / n]; };

function parseColor(text, fallback) {
  const t = (text || "").trim();
  let m = t.match(/^#([0-9a-f]{6})$/i);
  if (m) { const v = parseInt(m[1], 16); return [(v >> 16) / 255, ((v >> 8) & 255) / 255, (v & 255) / 255, 1]; }
  m = t.match(/^rgba?\(([^)]+)\)$/i);
  if (m) { const p = m[1].split(",").map(Number); return [p[0] / 255, p[1] / 255, p[2] / 255, p.length > 3 ? p[3] : 1]; }
  return fallback;
}

export function createView(canvas, { reducedMotion, shape = "chair" }) {
  const gl = canvas.getContext("webgl2", { antialias: true, premultipliedAlpha: true, alpha: true });
  if (!gl) return null;
  const pMesh = compile(gl, VS_MESH, FS_MESH), pPoint = compile(gl, VS_MARK, FS_POINT), pLine = compile(gl, VS_MARK, FS_LINE);
  const vaoMesh = gl.createVertexArray();
  gl.bindVertexArray(vaoMesh);
  const meshBuf = (loc) => {
    const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 0, 0);
    return b;
  };
  const meshPos = meshBuf(gl.getAttribLocation(pMesh, "a_pos")), meshNrm = meshBuf(gl.getAttribLocation(pMesh, "a_nrm"));
  let meshCount = 0;
  const loadShape = (name) => {
    const m = shapeMesh(name);
    gl.bindBuffer(gl.ARRAY_BUFFER, meshPos); gl.bufferData(gl.ARRAY_BUFFER, m.pos, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, meshNrm); gl.bufferData(gl.ARRAY_BUFFER, m.nrm, gl.STATIC_DRAW);
    meshCount = m.pos.length / 3;
  };
  loadShape(shape);
  // one interleaved stream for marks: x y z r g b a size
  const marks = (program) => {
    const vao = gl.createVertexArray(), buf = gl.createBuffer();
    gl.bindVertexArray(vao); gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    const at = (name, n, off) => { const l = gl.getAttribLocation(program, name); if (l < 0) return; gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, n, gl.FLOAT, false, 32, off); };
    at("a_pos", 3, 0); at("a_col", 4, 12); at("a_size", 1, 28);
    return { vao, buf, count: 0 };
  };
  const lines = marks(pLine), points = marks(pPoint);
  gl.bindVertexArray(null);

  let run = null, step = 0, mode = "depth", colors = {};
  let yaw = (58 * Math.PI) / 180, pitch = (20 * Math.PI) / 180, spin = !reducedMotion, visible = true, frame = 0, last = 0;

  function readColors() {
    const cs = getComputedStyle(document.documentElement);
    const c = (name, fb) => parseColor(cs.getPropertyValue(name), fb);
    colors = {
      root: c("--pl-root", [0.9, 0.3, 0.55, 1]), grow: c("--pl-grow", [0.56, 0.64, 0.75, 1]), cross: c("--pl-cross", [0.35, 0.83, 0.6, 1]),
      idle: c("--pl-idle", [1, 1, 1, 0.2]), cut: c("--pl-cut", [1, 0.42, 0.42, 1]), unmade: c("--pl-unmade", [0.4, 0.44, 0.52, 1]),
      obj: c("--pl-obj", [0.6, 0.65, 0.73, 1]), d0: c("--pl-d0", [0.48, 0.24, 0.08, 1]), d1: c("--pl-d1", [1, 0.86, 0.72, 1]),
      m0: c("--pl-m0", [0.34, 0.38, 0.46, 1]), m1: c("--pl-m1", [1, 0.42, 0.42, 1]), text: c("--text", [0.91, 0.93, 0.96, 1]),
    };
  }
  readColors();
  const ramp = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t, 1];

  function build() {
    if (!run) { lines.count = points.count = 0; return; }
    const M = run.stride, P = run.pos, o = step * M;
    const at = (i) => [P[(o + i) * 3], P[(o + i) * 3 + 1], P[(o + i) * 3 + 2]];
    // links along great-circle arcs, four segments each
    const L = [];
    const E = run.edges, S = run.edgeState, oe = step * run.edgeCount;
    const style = [null, [colors.cut, 0.5], [colors.idle, 1], [colors.grow, 0.8], [colors.cross, 0.95]];
    for (let e = 0; e < run.edgeCount; e++) {
      const st = S[oe + e];
      if (!st) continue;
      const [col, alpha] = style[st];
      const a = at(E[2 * e]), b = at(E[2 * e + 1]);
      let prev = null;
      for (let k = 0; k <= 4; k++) {
        const t = k / 4;
        const p = norm([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]);
        const q = [p[0] * R, p[1] * R, p[2] * R];
        if (prev) {
          if (st === 1 && k % 2 === 0) { prev = q; continue; } // (dashed: the picture would roll too far)
          L.push(...prev, col[0], col[1], col[2], col[3] * alpha, 0, ...q, col[0], col[1], col[2], col[3] * alpha, 0);
        }
        prev = q;
      }
    }
    lines.count = L.length / 8;
    gl.bindBuffer(gl.ARRAY_BUFFER, lines.buf); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(L), gl.DYNAMIC_DRAW);

    const Pt = [];
    const F = run.flags, D = run.depth, K = run.mark, maxD = Math.max(1, run.maxDepth);
    const add = (p, col, size, alpha = 1) => Pt.push(p[0] * R, p[1] * R, p[2] * R, col[0], col[1], col[2], (col[3] ?? 1) * alpha, size);
    for (let i = 0; i < M; i++) {
      const f = F[o + i];
      if (!(f & FLAG.exists)) continue;
      const p = at(i);
      if (f & FLAG.root) { add(p, colors.root, 11); continue; }
      const added = f & FLAG.added;
      if (!(f & FLAG.made)) { add(p, colors.unmade, added ? DIAMOND + 6 : 3.6, 0.9); continue; }
      let col;
      if (mode === "mark") col = ramp(colors.m0, colors.m1, Math.max(0, Math.min(1, (K[o + i] + 0.5) / 1.5)));
      else col = ramp(colors.d0, colors.d1, Math.min(1, (D[o + i] - 1) / Math.max(1, maxD - 1)));
      add(p, col, added ? DIAMOND + 10 : 7);
    }
    // the clip that made this step: its walk, its in-between frames (thrown away), the views it held and made
    const clip = step > 0 ? run.clips[step - 1] : null;
    if (clip) {
      const fr = clip.frames;
      for (let j = 0; j + 1 < fr.length; j++) {
        const a = at(fr[j].v), b = at(fr[j + 1].v);
        const n = 28;
        for (let k = 0; k <= n; k++) {
          const t = k / n, p = norm([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]);
          if (k && k % 7 === 0 && k < n) add(p, colors.text, -7, 0.9); // in-between frame
          else add(p, colors.text, 2.6, 0.85);
        }
      }
      for (const f of fr) {
        const p = at(f.v);
        if (f.given) add(p, colors.text, -16);
        else add(p, colors.text, 9.5);
      }
    }
    points.count = Pt.length / 8;
    gl.bindBuffer(gl.ARRAY_BUFFER, points.buf); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(Pt), gl.DYNAMIC_DRAW);
  }

  function resize() {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(1, Math.round(canvas.clientWidth * dpr)), h = Math.max(1, Math.round(canvas.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    return dpr;
  }

  function draw() {
    frame = 0;
    const dpr = resize();
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    const dist = 7.4;
    const eye = [dist * Math.cos(pitch) * Math.sin(yaw), dist * Math.sin(pitch), dist * Math.cos(pitch) * Math.cos(yaw)];
    const view = lookAt(eye, [0, 1, 0]);
    const proj = perspective((34 * Math.PI) / 180, canvas.width / canvas.height, 0.5, 40);
    const mvp = mul(proj, view);
    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(true);
    gl.disable(gl.BLEND);
    gl.useProgram(pMesh);
    gl.uniformMatrix4fv(gl.getUniformLocation(pMesh, "u_mvp"), false, mvp);
    gl.uniform3fv(gl.getUniformLocation(pMesh, "u_color"), colors.obj.slice(0, 3));
    gl.uniform3fv(gl.getUniformLocation(pMesh, "u_light"), norm([eye[0] + 2, eye[1] + 6, eye[2] + 1]));
    gl.disable(gl.CULL_FACE);
    gl.bindVertexArray(vaoMesh);
    gl.drawArrays(gl.TRIANGLES, 0, meshCount);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.depthMask(false);
    for (const [prog, item, kind] of [[pLine, lines, gl.LINES], [pPoint, points, gl.POINTS]]) {
      if (!item.count) continue;
      gl.useProgram(prog);
      gl.uniformMatrix4fv(gl.getUniformLocation(prog, "u_mvp"), false, mvp);
      gl.uniformMatrix4fv(gl.getUniformLocation(prog, "u_view"), false, view);
      gl.uniform1f(gl.getUniformLocation(prog, "u_dpr"), dpr);
      gl.uniform2f(gl.getUniformLocation(prog, "u_fade"), dist - 0.4 * R, dist + R);
      gl.bindVertexArray(item.vao);
      gl.drawArrays(kind, 0, item.count);
    }
    gl.bindVertexArray(null);
    if (spin && visible && !document.hidden) frame = requestAnimationFrame(tick);
  }
  function tick(t) {
    frame = 0;
    if (last) yaw += Math.min(50, t - last) * 0.00012;
    last = t;
    draw();
  }
  const redraw = () => { if (!frame) frame = requestAnimationFrame(() => { last = 0; draw(); }); };

  let drag = null;
  canvas.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY }; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("pointermove", (e) => {
    if (!drag) return;
    yaw -= (e.clientX - drag.x) * 0.008;
    pitch = Math.max(-1.45, Math.min(1.45, pitch + (e.clientY - drag.y) * 0.008));
    drag = { x: e.clientX, y: e.clientY };
    redraw();
  });
  const end = () => { drag = null; };
  canvas.addEventListener("pointerup", end);
  canvas.addEventListener("pointercancel", end);
  canvas.addEventListener("keydown", (e) => {
    const k = { ArrowLeft: [0.12, 0], ArrowRight: [-0.12, 0], ArrowUp: [0, 0.1], ArrowDown: [0, -0.1] }[e.key];
    if (!k) return;
    e.preventDefault();
    yaw += k[0];
    pitch = Math.max(-1.45, Math.min(1.45, pitch + k[1]));
    redraw();
  });
  new IntersectionObserver((entries) => { visible = entries[0].isIntersecting; if (visible) redraw(); }).observe(canvas);
  new ResizeObserver(() => redraw()).observe(canvas);
  document.addEventListener("visibilitychange", () => { if (!document.hidden) redraw(); });

  return {
    setRun(r) { run = r; step = Math.min(step, r.steps - 1); build(); redraw(); },
    setStep(k) { step = k; build(); redraw(); },
    setMode(m) { mode = m; build(); redraw(); },
    setSpin(on) { spin = on; redraw(); },
    setShape(name) { loadShape(name); redraw(); },
    themeChanged() { readColors(); build(); redraw(); },
    get drawing() { return { lines: lines.count, points: points.count }; },
  };
}
