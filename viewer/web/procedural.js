// Sample objects built by code from simple shapes covered in flat Gaussians, and a writer for the standard 3D Gaussian
// PLY layout. Nothing here comes from a model or a photograph. Y is up; sizes are in arbitrary units around 1.
// The light is baked into the base color, and a little color that changes with direction (degree 1) makes surfaces
// that face the camera brighter, so the samples also exercise that part of the viewer.

export const SAMPLES = ['mug', 'chair', 'lamp', 'plant', 'robot', 'vehicle'];
const C0 = 0.28209479177387814, Y1 = 0.4886025119029199;
const LIGHT = unit([0.45, 0.8, 0.4]);

function unit(a) { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }
function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
function mul(R, v) { return [R[0][0] * v[0] + R[0][1] * v[1] + R[0][2] * v[2], R[1][0] * v[0] + R[1][1] * v[1] + R[1][2] * v[2], R[2][0] * v[0] + R[2][1] * v[1] + R[2][2] * v[2]]; }
function rotX(a) { const c = Math.cos(a), s = Math.sin(a); return [[1, 0, 0], [0, c, -s], [0, s, c]]; }
function rotZ(a) { const c = Math.cos(a), s = Math.sin(a); return [[c, -s, 0], [s, c, 0], [0, 0, 1]]; }
function rotY(a) { const c = Math.cos(a), s = Math.sin(a); return [[c, 0, s], [0, 1, 0], [-s, 0, c]]; }
function matmul(A, B) { return A.map((row) => [0, 1, 2].map((j) => row[0] * B[0][j] + row[1] * B[1][j] + row[2] * B[2][j])); }
const I = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

function random(seed) { // mulberry32: the same object every time
  let a = seed >>> 0;
  return () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

function quat(m) { // rotation matrix (columns t1, t2, n) -> quaternion w x y z
  const t = m[0][0] + m[1][1] + m[2][2];
  let w, x, y, z;
  if (t > 0) { const s = Math.sqrt(t + 1) * 2; w = s / 4; x = (m[2][1] - m[1][2]) / s; y = (m[0][2] - m[2][0]) / s; z = (m[1][0] - m[0][1]) / s; }
  else if (m[0][0] > m[1][1] && m[0][0] > m[2][2]) { const s = Math.sqrt(1 + m[0][0] - m[1][1] - m[2][2]) * 2; w = (m[2][1] - m[1][2]) / s; x = s / 4; y = (m[0][1] + m[1][0]) / s; z = (m[0][2] + m[2][0]) / s; }
  else if (m[1][1] > m[2][2]) { const s = Math.sqrt(1 + m[1][1] - m[0][0] - m[2][2]) * 2; w = (m[0][2] - m[2][0]) / s; x = (m[0][1] + m[1][0]) / s; y = s / 4; z = (m[1][2] + m[2][1]) / s; }
  else { const s = Math.sqrt(1 + m[2][2] - m[0][0] - m[1][1]) * 2; w = (m[1][0] - m[0][1]) / s; x = (m[0][2] + m[2][0]) / s; y = (m[1][2] + m[2][1]) / s; z = s / 4; }
  return w < 0 ? [-w, -x, -y, -z] : [w, x, y, z];
}

class Builder {
  constructor(seed, density) { this.rand = random(seed); this.density = density; this.g = []; }

  // A surface given by f(u, v) -> {p, n} on the unit square, of the given area, in a frame (rotation R, offset o).
  surface(area, f, color, { R = I, o = [0, 0, 0], gloss = 0.12, twoSided = false, jitter = 0.06 } = {}) {
    const count = Math.max(8, Math.round(area * this.density)), size = Math.sqrt(area / count) * 1.1; // (random places: overlap to close gaps)
    for (let k = 0; k < count; k++) {
      const s = f(this.rand(), this.rand());
      const p = mul(R, s.p).map((v, i) => v + o[i]), n = unit(mul(R, s.n));
      const t1 = unit(cross(Math.abs(n[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0], n)), t2 = cross(n, t1);
      const light = 0.42 + 0.58 * Math.max(0, twoSided ? Math.abs(n[0] * LIGHT[0] + n[1] * LIGHT[1] + n[2] * LIGHT[2]) : n[0] * LIGHT[0] + n[1] * LIGHT[1] + n[2] * LIGHT[2]);
      const shade = light * (1 + jitter * (this.rand() - 0.5));
      this.g.push({ p, q: quat([[t1[0], t2[0], n[0]], [t1[1], t2[1], n[1]], [t1[2], t2[2], n[2]]]), s: [size, size, size * 0.15],
        c: color.map((v) => Math.min(1, v * shade)), a: 0.95, n, gloss: twoSided ? 0 : gloss });
    }
  }

  box(center, half, color, opts = {}) {
    const [a, b, c] = half;
    const faces = [[[1, 0, 0], b, c, (u, v) => [a, (2 * u - 1) * b, (2 * v - 1) * c]], [[-1, 0, 0], b, c, (u, v) => [-a, (2 * u - 1) * b, (2 * v - 1) * c]],
      [[0, 1, 0], a, c, (u, v) => [(2 * u - 1) * a, b, (2 * v - 1) * c]], [[0, -1, 0], a, c, (u, v) => [(2 * u - 1) * a, -b, (2 * v - 1) * c]],
      [[0, 0, 1], a, b, (u, v) => [(2 * u - 1) * a, (2 * v - 1) * b, c]], [[0, 0, -1], a, b, (u, v) => [(2 * u - 1) * a, (2 * v - 1) * b, -c]]];
    for (const [n, x, y, f] of faces) this.surface(4 * x * y, (u, v) => ({ p: f(u, v), n }), color, { ...opts, o: add(opts.o || [0, 0, 0], mul(opts.R || I, center)) });
  }

  // Along local y from y0 to y1, radius r0 at y0 and r1 at y1 (a cone or a cylinder), with optional caps.
  tube(r0, r1, y0, y1, color, { caps = [false, false], inside = false, ...opts } = {}) {
    const h = y1 - y0, slant = Math.hypot(h, r1 - r0), area = Math.PI * (r0 + r1) * slant, sign = inside ? -1 : 1;
    if (slant > 1e-9) this.surface(area, (u, v) => {
      const t = Math.PI * 2 * u, r = r0 + (r1 - r0) * v, c = Math.cos(t), s = Math.sin(t);
      return { p: [r * c, y0 + h * v, r * s], n: [sign * c * h / slant, sign * (r0 - r1) / slant, sign * s * h / slant] };
    }, color, opts);
    [[r0, y0, -1], [r1, y1, 1]].forEach(([r, y, ny], i) => {
      if (caps[i] && r > 0) this.surface(Math.PI * r * r, (u, v) => { const t = Math.PI * 2 * u, q = r * Math.sqrt(v); return { p: [q * Math.cos(t), y, q * Math.sin(t)], n: [0, ny, 0] }; }, color, opts);
    });
  }

  sphere(center, radii, color, opts = {}) {
    const area = 4 * Math.PI * Math.pow((Math.pow(radii[0] * radii[1], 1.6) + Math.pow(radii[0] * radii[2], 1.6) + Math.pow(radii[1] * radii[2], 1.6)) / 3, 1 / 1.6);
    this.surface(area, (u, v) => {
      const z = 2 * u - 1, t = Math.PI * 2 * v, r = Math.sqrt(1 - z * z), d = [r * Math.cos(t), z, r * Math.sin(t)];
      return { p: d.map((x, i) => center[i] + radii[i] * x), n: unit(d.map((x, i) => x / radii[i])) };
    }, color, opts);
  }

  torus(R0, r, color, { arc = Math.PI * 2, ...opts } = {}) { // in the local xy plane, around the local z axis
    this.surface(4 * Math.PI * Math.PI * R0 * r * arc / (Math.PI * 2), (u, v) => {
      const a = arc * u - arc / 2, b = Math.PI * 2 * v, n = [Math.cos(a) * Math.cos(b), Math.sin(a) * Math.cos(b), Math.sin(b)];
      return { p: [(R0 + r * Math.cos(b)) * Math.cos(a), (R0 + r * Math.cos(b)) * Math.sin(a), r * Math.sin(b)], n };
    }, color, opts);
  }

  leaf(o, R, length, width, color) { // a flat ellipse, seen from both sides
    this.surface(Math.PI * length * width / 4, (u, v) => {
      const t = Math.PI * 2 * u, q = Math.sqrt(v);
      return { p: [q * width / 2 * Math.cos(t), 0, length / 2 + q * length / 2 * Math.sin(t)], n: [0, 1, 0] };
    }, color, { R, o, twoSided: true });
  }
}
function add(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }

const BUILD = {
  mug(b) {
    const blue = [0.16, 0.45, 0.62], white = [0.92, 0.9, 0.86];
    b.tube(0.42, 0.45, 0, 1.0, blue, { caps: [true, false], gloss: 0.18 });
    b.tube(0.38, 0.41, 0.04, 1.0, white, { inside: true });
    b.tube(0.38, 0.38, 0.04, 0.04, white, { caps: [true, false] });
    b.torus(0.435, 0.025, blue, { R: rotX(Math.PI / 2), o: [0, 1.0, 0] });
    b.torus(0.26, 0.055, blue, { arc: Math.PI * 1.25, R: I, o: [0.47, 0.52, 0], gloss: 0.18 });
  },
  chair(b) {
    const wood = [0.55, 0.36, 0.2], cushion = [0.72, 0.18, 0.16];
    for (const [x, z] of [[-0.42, -0.42], [0.42, -0.42], [-0.42, 0.42], [0.42, 0.42]]) b.box([x, 0.42, z], [0.04, 0.42, 0.04], wood);
    b.box([0, 0.87, 0], [0.5, 0.04, 0.5], wood);
    b.box([0, 0.95, 0.02], [0.46, 0.04, 0.44], cushion, { gloss: 0.04 });
    for (const x of [-0.42, 0.42]) b.box([x, 1.35, -0.46], [0.04, 0.46, 0.04], wood);
    for (const y of [1.25, 1.55, 1.78]) b.box([0, y, -0.46], [0.42, 0.05, 0.025], wood);
  },
  lamp(b) {
    const metal = [0.2, 0.21, 0.24], shade = [0.95, 0.86, 0.62];
    b.tube(0.4, 0.36, 0, 0.06, metal, { caps: [true, true], gloss: 0.25 });
    b.tube(0.03, 0.03, 0.06, 1.35, metal, { gloss: 0.25 });
    b.tube(0.5, 0.26, 1.05, 1.6, shade, { twoSided: true });
    b.sphere([0, 1.28, 0], [0.11, 0.13, 0.11], [1, 0.95, 0.7], { gloss: 0 });
  },
  plant(b) {
    const pot = [0.72, 0.38, 0.24], soil = [0.22, 0.15, 0.1], stem = [0.3, 0.5, 0.22];
    b.tube(0.3, 0.4, 0, 0.6, pot, { caps: [true, false], gloss: 0.06 });
    b.tube(0.37, 0.37, 0.55, 0.55, soil, { caps: [false, true] });
    const rand = random(7);
    for (let k = 0; k < 9; k++) {
      const yaw = k * 2.4 + rand() * 0.5, tilt = 0.35 + 0.5 * rand(), h = 0.9 + 0.7 * rand();
      b.tube(0.018, 0.012, 0.55, 0.55 + h, stem, { R: matmul(rotY(yaw), rotZ(tilt * 0.5)), o: [0, 0, 0] });
      const R = matmul(rotY(yaw), matmul(rotZ(tilt * 0.5), rotX(-0.9 - 0.5 * rand())));
      const top = mul(matmul(rotY(yaw), rotZ(tilt * 0.5)), [0, 0.55 + h, 0]);
      b.leaf(top, R, 0.55 + 0.25 * rand(), 0.24, [0.2 + 0.1 * rand(), 0.55 + 0.15 * rand(), 0.2]);
    }
  },
  robot(b) {
    const body = [0.78, 0.8, 0.84], dark = [0.25, 0.27, 0.3], eye = [0.2, 0.85, 0.95], accent = [0.95, 0.55, 0.1];
    b.box([0, 1.05, 0], [0.42, 0.45, 0.3], body, { gloss: 0.2 });
    b.box([0, 1.25, 0.31], [0.22, 0.12, 0.01], accent);
    b.box([0, 1.78, 0], [0.3, 0.24, 0.26], body, { gloss: 0.2 });
    for (const x of [-0.12, 0.12]) b.sphere([x, 1.82, 0.26], [0.06, 0.06, 0.03], eye, { gloss: 0 });
    b.tube(0.02, 0.02, 2.02, 2.25, dark);
    b.sphere([0, 2.29, 0], [0.05, 0.05, 0.05], accent);
    for (const s of [-1, 1]) {
      b.tube(0.07, 0.06, 0, 0.62, dark, { R: rotZ(s * 0.25 + Math.PI), o: [s * 0.5, 1.45, 0], caps: [false, true] });
      b.box([s * 0.2, 0.32, 0], [0.11, 0.3, 0.13], dark);
      b.box([s * 0.2, 0.03, 0.05], [0.14, 0.03, 0.2], body);
    }
  },
  vehicle(b) {
    const paint = [0.86, 0.62, 0.12], glass = [0.18, 0.24, 0.3], tyre = [0.08, 0.08, 0.09], hub = [0.7, 0.7, 0.72];
    b.box([0, 0.5, 0], [0.62, 0.2, 1.3], paint, { gloss: 0.22 });
    b.box([0, 0.86, -0.15], [0.55, 0.17, 0.62], glass, { gloss: 0.3 });
    b.box([0, 1.04, -0.15], [0.56, 0.02, 0.63], paint, { gloss: 0.22 });
    for (const [x, z] of [[-0.62, -0.82], [0.62, -0.82], [-0.62, 0.82], [0.62, 0.82]]) {
      const R = rotZ(Math.PI / 2), side = Math.sign(x);
      b.tube(0.3, 0.3, -0.12, 0.12, tyre, { R, o: [x, 0.3, z], gloss: 0.05 });
      b.tube(0.3, 0.3, side > 0 ? 0.12 : -0.12, side > 0 ? 0.12 : -0.12, hub, { R, o: [x, 0.3, z], caps: side > 0 ? [false, true] : [true, false] });
    }
    for (const x of [-0.42, 0.42]) {
      b.sphere([x, 0.55, 1.3], [0.09, 0.07, 0.02], [1, 0.97, 0.85], { gloss: 0 });
      b.sphere([x, 0.55, -1.3], [0.09, 0.07, 0.02], [0.85, 0.08, 0.06], { gloss: 0 });
    }
  },
};

// -> { count, pos, scale, quat (w x y z), color (base, 0..1), alpha, sh (degree 1: 9 per Gaussian, coefficient-major) }
export function sample(kind, density = 9000) {
  if (!BUILD[kind]) throw new Error(`Unknown sample ${kind}.`);
  const b = new Builder(SAMPLES.indexOf(kind) + 1, density);
  BUILD[kind](b);
  const n = b.g.length, out = { count: n, pos: new Float32Array(3 * n), scale: new Float32Array(3 * n), quat: new Float32Array(4 * n),
    color: new Float32Array(3 * n), alpha: new Float32Array(n), sh: new Float32Array(9 * n) };
  b.g.forEach((g, i) => {
    out.pos.set(g.p, 3 * i); out.scale.set(g.s, 3 * i); out.quat.set(g.q, 4 * i); out.color.set(g.c, 3 * i); out.alpha[i] = g.a;
    // brighter where the surface faces the camera: color += gloss * dot(view direction, -normal)
    const k = g.gloss / Y1, c = [k * g.n[1], -k * g.n[2], k * g.n[0]];
    for (let j = 0; j < 3; j++) for (let ch = 0; ch < 3; ch++) out.sh[9 * i + 3 * j + ch] = c[j];
  });
  return out;
}

// The standard 3D Gaussian PLY layout (binary little-endian floats). set.sh, when present, holds 3, 8 or 15
// coefficients per Gaussian (degree 1, 2 or 3), each as red, green, blue; the file stores all red ones first.
export function toPly(set) {
  const n = set.count, K = set.sh ? set.sh.length / n / 3 : 0, rest = 3 * K;
  if (![0, 3, 8, 15].includes(K)) throw new Error('set.sh must hold 3, 8 or 15 coefficients per Gaussian.');
  const names = ['x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0', 'f_dc_1', 'f_dc_2', ...Array.from({ length: rest }, (_, k) => `f_rest_${k}`),
    'opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3'];
  const header = `ply\nformat binary_little_endian 1.0\ncomment Splatweave sample, made by code\nelement vertex ${n}\n${names.map((p) => `property float ${p}`).join('\n')}\nend_header\n`;
  const head = new TextEncoder().encode(header), stride = names.length;
  const buffer = new ArrayBuffer(head.length + 4 * stride * n), body = new DataView(buffer, head.length);
  new Uint8Array(buffer).set(head);
  for (let i = 0; i < n; i++) {
    const v = [set.pos[3 * i], set.pos[3 * i + 1], set.pos[3 * i + 2], 0, 0, 0,
      (set.color[3 * i] - 0.5) / C0, (set.color[3 * i + 1] - 0.5) / C0, (set.color[3 * i + 2] - 0.5) / C0];
    for (let ch = 0; ch < 3; ch++) for (let j = 0; j < K; j++) v.push(set.sh[3 * K * i + 3 * j + ch]); // red coefficients first
    const a = Math.min(Math.max(set.alpha[i], 1e-6), 1 - 1e-6);
    v.push(Math.log(a / (1 - a)), Math.log(set.scale[3 * i]), Math.log(set.scale[3 * i + 1]), Math.log(set.scale[3 * i + 2]),
      set.quat[4 * i], set.quat[4 * i + 1], set.quat[4 * i + 2], set.quat[4 * i + 3]);
    for (let k = 0; k < stride; k++) body.setFloat32(4 * (i * stride + k), v[k], true);
  }
  return buffer;
}
