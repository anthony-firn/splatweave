// Reading 3D Gaussian files into the textures the renderer draws from. Runs in the worker (and in Node for tests).
//
// .ply  : the standard 3D Gaussian splatting layout (as written by the original 3DGS code, gsplat, nerfstudio and most
//         editors): binary little-endian, one "vertex" element with x y z, f_dc_0..2, opacity (before the sigmoid),
//         scale_0..2 (logarithms), rot_0..3 (quaternion w x y z, any length) and optionally f_rest_* (0, 9, 24 or 45
//         values: color that changes with direction, degree 1 to 3, all red coefficients first, then green, then blue).
//         Other properties (normals and the like) are skipped.
// .splat: 32 bytes per Gaussian: position 3 x float32, scale 3 x float32 (not logarithms), color and opacity 4 x uint8,
//         rotation 4 x uint8 ((byte - 128) / 128, w x y z). Base color only.

export const PER_ROW = 512; // Gaussians per data-texture row: 4 RGBA32F texels each, so rows are 2048 texels wide
export const TEXELS = 4;
export const SH_PER_ROW = 256; // Gaussians per color-texture row: 12 RGBA16F texels each (45 values + 3 unused)
export const SH_TEXELS = 12;
const C0 = 0.28209479177387814;
const NEED = ['x', 'y', 'z', 'f_dc_0', 'f_dc_1', 'f_dc_2', 'opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3'];

const TYPES = {
  char: ['getInt8', 1], int8: ['getInt8', 1], uchar: ['getUint8', 1], uint8: ['getUint8', 1],
  short: ['getInt16', 2], int16: ['getInt16', 2], ushort: ['getUint16', 2], uint16: ['getUint16', 2],
  int: ['getInt32', 4], int32: ['getInt32', 4], uint: ['getUint32', 4], uint32: ['getUint32', 4],
  float: ['getFloat32', 4], float32: ['getFloat32', 4], double: ['getFloat64', 8], float64: ['getFloat64', 8],
};

function kindOf(name, head) {
  const lower = String(name).toLowerCase();
  if (lower.endsWith('.splat')) return 'splat';
  if (lower.endsWith('.ply') || new TextDecoder().decode(new Uint8Array(head, 0, Math.min(3, head.byteLength))) === 'ply') return 'ply';
  throw new Error('Open a .ply or .splat file.');
}

// What a file holds, from its first 64 kB (head) and its size, before the whole file is read.
export function inspect(name, head, size) {
  const kind = kindOf(name, head);
  if (kind === 'splat') {
    if (size % 32) throw new Error('A .splat file is a whole number of 32-byte records; this one is not.');
    return { kind, count: size / 32, degree: 0 };
  }
  const h = plyHeader(head);
  const need = h.offset + h.count * h.stride;
  if (need > size) throw new Error(`The file is cut short: ${h.count.toLocaleString('en-US')} Gaussians need ${need.toLocaleString('en-US')} bytes and it has ${size.toLocaleString('en-US')}.`);
  return { kind, count: h.count, degree: h.degree };
}

// color: false skips the direction-dependent color (the base color stays).
export function readFile(name, buffer, { color = true } = {}) {
  return kindOf(name, buffer) === 'splat' ? readSplat(buffer) : readPly(buffer, { color });
}

function plyHeader(buffer) {
  const bytes = new Uint8Array(buffer, 0, Math.min(buffer.byteLength, 1 << 16));
  const text = new TextDecoder('latin1').decode(bytes);
  const end = text.indexOf('end_header');
  if (!text.startsWith('ply') || end < 0) throw new Error('This is not a PLY file, or its header is longer than 64 kB.');
  let offset = end + 'end_header'.length;
  offset += text[offset] === '\r' ? 2 : 1;
  const lines = text.slice(0, end).split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  const elements = [];
  let format = null;
  for (const line of lines) {
    const w = line.split(/\s+/);
    if (w[0] === 'format') format = w[1];
    else if (w[0] === 'element') elements.push({ name: w[1], count: Number(w[2]), props: [] });
    else if (w[0] === 'property') {
      if (!elements.length) throw new Error('The PLY header has a property before any element.');
      if (w[1] === 'list') elements[elements.length - 1].list = true;
      else elements[elements.length - 1].props.push({ type: w[1], name: w[2] });
    }
  }
  if (format !== 'binary_little_endian') throw new Error(`Only binary little-endian PLY files are read (this one is ${format || 'unknown'}).`);
  const vertex = elements[0];
  if (!vertex || vertex.name !== 'vertex') throw new Error('The PLY file must start with its vertex element.');
  if (vertex.list) throw new Error('The vertex element has list properties; a Gaussian file has none.');
  let stride = 0;
  const at = {};
  for (const p of vertex.props) {
    const t = TYPES[p.type];
    if (!t) throw new Error(`Unknown PLY property type ${p.type}.`);
    at[p.name] = { offset: stride, get: t[0] };
    stride += t[1];
  }
  const missing = NEED.filter((k) => !(k in at));
  if (missing.length) throw new Error(`Not a 3D Gaussian PLY: it has no ${missing.join(', ')}.`);
  if (!Number.isInteger(vertex.count) || vertex.count < 1) throw new Error('The file holds no Gaussians.');
  let rest = 0;
  while (`f_rest_${rest}` in at) rest++;
  const degree = { 0: 0, 9: 1, 24: 2, 45: 3 }[rest];
  if (degree === undefined) throw new Error(`The file has ${rest} f_rest values; 0, 9, 24 or 45 are expected.`);
  return { count: vertex.count, stride, at, offset, rest, degree };
}

export function readPly(buffer, { color = true } = {}) {
  const h = plyHeader(buffer), n = h.count, rest = h.rest, K = rest / 3, degree = color ? h.degree : 0, need = NEED;
  if (h.offset + n * h.stride > buffer.byteLength) throw new Error(`The file is cut short: ${n.toLocaleString('en-US')} Gaussians need ${(h.offset + n * h.stride).toLocaleString('en-US')} bytes.`);
  const view = new DataView(buffer);
  const fields = need.map((k) => h.at[k]);
  const restFields = Array.from({ length: rest }, (_, k) => h.at[`f_rest_${k}`]);
  const out = allocate(n, degree > 0);
  const v = new Float64Array(need.length);
  for (let i = 0; i < n; i++) {
    const base = h.offset + i * h.stride;
    for (let k = 0; k < fields.length; k++) v[k] = view[fields[k].get](base + fields[k].offset, true);
    pack(out, i, v[0], v[1], v[2], Math.exp(v[7]), Math.exp(v[8]), Math.exp(v[9]), v[10], v[11], v[12], v[13],
      0.5 + C0 * v[3], 0.5 + C0 * v[4], 0.5 + C0 * v[5], 1 / (1 + Math.exp(-v[6])));
    if (degree) {
      const o = i * SH_TEXELS * 4;
      for (let c = 0; c < 3; c++) for (let k = 0; k < K; k++) {
        const f = restFields[c * K + k];
        out.sh[o + 3 * k + c] = toHalf(view[f.get](base + f.offset, true));
      }
    }
  }
  return finish(out, degree);
}

export function readSplat(buffer) {
  if (buffer.byteLength % 32) throw new Error('A .splat file is a whole number of 32-byte records; this one is not.');
  const n = buffer.byteLength / 32, view = new DataView(buffer), bytes = new Uint8Array(buffer);
  const out = allocate(n, false);
  for (let i = 0; i < n; i++) {
    const o = 32 * i;
    pack(out, i, view.getFloat32(o, true), view.getFloat32(o + 4, true), view.getFloat32(o + 8, true),
      view.getFloat32(o + 12, true), view.getFloat32(o + 16, true), view.getFloat32(o + 20, true),
      (bytes[o + 28] - 128) / 128, (bytes[o + 29] - 128) / 128, (bytes[o + 30] - 128) / 128, (bytes[o + 31] - 128) / 128,
      bytes[o + 24] / 255, bytes[o + 25] / 255, bytes[o + 26] / 255, bytes[o + 27] / 255);
  }
  return finish(out, 0);
}

function allocate(n, withSh) {
  if (!(n > 0)) throw new Error('The file holds no Gaussians.');
  const rows = Math.ceil(n / PER_ROW), shRows = Math.ceil(n / SH_PER_ROW);
  return {
    n, positions: new Float32Array(3 * n),
    tex: new Float32Array(PER_ROW * TEXELS * 4 * rows), width: PER_ROW * TEXELS, height: rows,
    sh: withSh ? new Uint16Array(SH_PER_ROW * SH_TEXELS * 4 * shRows) : null, shWidth: SH_PER_ROW * SH_TEXELS, shHeight: shRows,
  };
}

// One Gaussian into the data texture: [x y z opacity] [xx xy xz yy] [yz zz r g] [b row 0 0], covariance R S S R^T.
function pack(out, i, x, y, z, sx, sy, sz, qw, qx, qy, qz, r, g, b, a) {
  const l = Math.hypot(qw, qx, qy, qz) || 1;
  const w = qw / l, X = qx / l, Y = qy / l, Z = qz / l;
  const r00 = 1 - 2 * (Y * Y + Z * Z), r01 = 2 * (X * Y - w * Z), r02 = 2 * (X * Z + w * Y);
  const r10 = 2 * (X * Y + w * Z), r11 = 1 - 2 * (X * X + Z * Z), r12 = 2 * (Y * Z - w * X);
  const r20 = 2 * (X * Z - w * Y), r21 = 2 * (Y * Z + w * X), r22 = 1 - 2 * (X * X + Y * Y);
  const A = sx * sx, B = sy * sy, C = sz * sz, t = out.tex, d = 16 * i;
  t[d] = x; t[d + 1] = y; t[d + 2] = z; t[d + 3] = a;
  t[d + 4] = r00 * r00 * A + r01 * r01 * B + r02 * r02 * C;
  t[d + 5] = r00 * r10 * A + r01 * r11 * B + r02 * r12 * C;
  t[d + 6] = r00 * r20 * A + r01 * r21 * B + r02 * r22 * C;
  t[d + 7] = r10 * r10 * A + r11 * r11 * B + r12 * r12 * C;
  t[d + 8] = r10 * r20 * A + r11 * r21 * B + r12 * r22 * C;
  t[d + 9] = r20 * r20 * A + r21 * r21 * B + r22 * r22 * C;
  t[d + 10] = r; t[d + 11] = g; t[d + 12] = b; t[d + 13] = i;
  out.positions[3 * i] = x; out.positions[3 * i + 1] = y; out.positions[3 * i + 2] = z;
}

function finish(out, degree) {
  const { n, positions } = out;
  if (!positions.every(Number.isFinite)) throw new Error('Some positions are not numbers.');
  // Middle and size from up to 65,536 Gaussians: the 2nd and 98th percentile on each axis, so stray ones do not count.
  const step = Math.max(1, Math.floor(n / 65536)), lo = [], hi = [];
  for (let k = 0; k < 3; k++) {
    const s = [];
    for (let i = 0; i < n; i += step) s.push(positions[3 * i + k]);
    s.sort((p, q) => p - q);
    lo.push(s[Math.floor(0.02 * (s.length - 1))]); hi.push(s[Math.ceil(0.98 * (s.length - 1))]);
  }
  return {
    count: n, degree, positions,
    data: { tex: out.tex, width: out.width, height: out.height },
    sh: out.sh ? { tex: out.sh, width: out.shWidth, height: out.shHeight } : null,
    center: lo.map((v, k) => (v + hi[k]) / 2), size: Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) || 1,
  };
}

// float32 -> IEEE half, rounded to nearest, ties to even (as numpy and the GPU do)
const f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);
export function toHalf(value) {
  f32[0] = value;
  const x = u32[0], sign = (x >>> 16) & 0x8000, e = ((x >>> 23) & 0xff) - 112, m = x & 0x7fffff;
  if (e === 143 && m) return sign | 0x7e00; // not a number
  if (e >= 31) return sign | 0x7c00;
  let h, r, half;
  if (e > 0) { h = (e << 10) | (m >>> 13); r = m & 0x1fff; half = 0x1000; } else {
    if (e < -10) return sign;
    const M = m | 0x800000, shift = 14 - e;
    h = M >>> shift; r = M & ((1 << shift) - 1); half = 1 << (shift - 1);
  }
  if (r > half || (r === half && (h & 1))) h++; // (a carry into the exponent is still the right half)
  return sign | h;
}

// Back-to-front order by a counting sort on 16-bit depth keys. Gaussians behind the eye go first; the shader drops them.
export function backToFront(positions, eye, forward, order, keys, counts) {
  const n = positions.length / 3;
  let lo = Infinity, hi = -Infinity;
  const depth = keys.depth;
  for (let i = 0; i < n; i++) {
    const d = (positions[3 * i] - eye[0]) * forward[0] + (positions[3 * i + 1] - eye[1]) * forward[1] + (positions[3 * i + 2] - eye[2]) * forward[2];
    depth[i] = d; if (d < lo) lo = d; if (d > hi) hi = d;
  }
  const B = 65536, scale = (B - 1) / Math.max(hi - lo, 1e-9), key = keys.key;
  counts.fill(0);
  for (let i = 0; i < n; i++) { const k = ((hi - depth[i]) * scale) | 0; key[i] = k; counts[k]++; }
  for (let k = 0, sum = 0; k < B; k++) { const c = counts[k]; counts[k] = sum; sum += c; }
  for (let i = 0; i < n; i++) order[counts[key[i]]++] = i;
  return order;
}
