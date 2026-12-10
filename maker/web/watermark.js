// A watermark in a picture's pixels: the short form of its disclosure, kept when the file's metadata is stripped.
// Tested (tools/test_splatweave_browser.py): it survives JPEG at quality 50 to 95 and WebP at 80; not resizing, cropping or WebP at 60, rotating either.
//
// 64 bits: a version (4 bits), created or altered (1), the system (3, 1 = the Splatweave maker), the day it was made
// (16, days since 2026-01-01), the first 24 bits of its unique ID, and a CRC-16 of those 48 bits. Each bit is spread
// over many 8 x 8 blocks of the brightness: in each block, four pairs of middle-frequency DCT coefficients are pushed
// apart, one way for a 1 and the other for a 0, in an order and with signs fixed by a seeded generator. JPEG and WebP
// keep those frequencies, and a reader adds up every block's vote for each bit.

export const WATERMARK_ALG = 'dev.evolvetech.splatweave.dct-pairs.1';
const PAIRS = [[[1, 2], [2, 1]], [[0, 3], [3, 0]], [[1, 3], [3, 1]], [[2, 3], [3, 2]]];
const STRENGTH = 14, MOST = 40, DAY0 = Date.UTC(2026, 0, 1);

const C = Array.from({ length: 8 }, (_, u) => Array.from({ length: 8 }, (_, x) => (u ? Math.sqrt(2 / 8) : Math.sqrt(1 / 8)) * Math.cos(((2 * x + 1) * u * Math.PI) / 16)));
const BASIS = PAIRS.map((pair) => pair.map(([u, v]) => Float32Array.from({ length: 64 }, (_, k) => C[u][k >> 3] * C[v][k & 7])));

function* slots() {
  let s = 0x53504c57;
  for (;;) {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    const r = (t ^ (t >>> 14)) >>> 0;
    yield [r & 63, (r >>> 6) & 1 ? 1 : -1];
  }
}

function crc16(bytes) {
  let c = 0xffff;
  for (const b of bytes) { c ^= b << 8; for (let k = 0; k < 8; k++) c = c & 0x8000 ? ((c << 1) ^ 0x1021) & 0xffff : (c << 1) & 0xffff; }
  return c;
}

function payload({ made, id, time }) {
  const day = Math.max(0, Math.min(65535, Math.floor((Date.parse(time) - DAY0) / 86400e3)));
  const b = new Uint8Array(8);
  b[0] = (1 << 4) | ((made === 'altered' ? 1 : 0) << 3) | 1;
  b[1] = day >> 8; b[2] = day & 255;
  const idBytes = id.replace(/-/g, '').slice(0, 6);
  for (let k = 0; k < 3; k++) b[3 + k] = parseInt(idBytes.slice(2 * k, 2 * k + 2), 16);
  const crc = crc16(b.subarray(0, 6));
  b[6] = crc >> 8; b[7] = crc & 255;
  return b;
}
const bitOf = (bytes, k) => (bytes[k >> 3] >> (7 - (k & 7))) & 1;
const hex = (bytes) => Array.from(bytes, (x) => x.toString(16).padStart(2, '0')).join('');

function luma(data, width, bx, by, out) {
  for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) {
    const i = ((by + y) * width + bx + x) * 4;
    out[y * 8 + x] = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
  }
}
const dot = (a, b) => { let s = 0; for (let k = 0; k < 64; k++) s += a[k] * b[k]; return s; };

/** Writes the watermark into `image` (ImageData, changed in place). Returns { value (hex), blocks }. */
export function embedWatermark(image, facts) {
  const bits = payload(facts), { width, height, data } = image, next = slots();
  const y = new Float32Array(64), change = new Float32Array(64);
  let blocks = 0;
  for (let by = 0; by + 8 <= height; by += 8) for (let bx = 0; bx + 8 <= width; bx += 8) {
    const plan = PAIRS.map(() => next.next().value);
    let opaque = true;
    for (let r = 0; r < 8 && opaque; r++) for (let x = 0; x < 8; x++) if (data[((by + r) * width + bx + x) * 4 + 3] < 250) { opaque = false; break; }
    if (!opaque) continue;
    luma(data, width, bx, by, y);
    change.fill(0);
    let moved = false;
    plan.forEach(([bit, sign], p) => {
      const want = (bitOf(bits, bit) ? 1 : -1) * sign, d = dot(y, BASIS[p][0]) - dot(y, BASIS[p][1]);
      const need = STRENGTH - want * d;
      if (need <= 0 || need > MOST) return;
      for (let k = 0; k < 64; k++) change[k] += (want * need / 2) * (BASIS[p][0][k] - BASIS[p][1][k]);
      moved = true;
    });
    if (!moved) continue;
    let fits = true;
    for (let k = 0; k < 64 && fits; k++) {
      const i = ((by + (k >> 3)) * width + bx + (k & 7)) * 4, c = Math.round(change[k]);
      for (let ch = 0; ch < 3; ch++) if (data[i + ch] + c < 0 || data[i + ch] + c > 255) { fits = false; break; }
    }
    if (!fits) continue;
    for (let k = 0; k < 64; k++) {
      const i = ((by + (k >> 3)) * width + bx + (k & 7)) * 4, c = Math.round(change[k]);
      data[i] += c; data[i + 1] += c; data[i + 2] += c;
    }
    blocks++;
  }
  return { value: hex(bits), blocks };
}

/** Reads the watermark from `image` (ImageData): null, or { made, date, idStart, system, confidence }. */
export function readWatermark(image) {
  const { width, height, data } = image, next = slots();
  const votes = new Float32Array(64), counts = new Uint32Array(64), y = new Float32Array(64);
  for (let by = 0; by + 8 <= height; by += 8) for (let bx = 0; bx + 8 <= width; bx += 8) {
    const plan = PAIRS.map(() => next.next().value);
    luma(data, width, bx, by, y);
    plan.forEach(([bit, sign], p) => {
      const d = dot(y, BASIS[p][0]) - dot(y, BASIS[p][1]);
      votes[bit] += Math.max(-1, Math.min(1, d / STRENGTH)) * sign;
      counts[bit]++;
    });
  }
  const bits = new Uint8Array(8);
  for (let k = 0; k < 64; k++) if (votes[k] > 0) bits[k >> 3] |= 1 << (7 - (k & 7));
  if (crc16(bits.subarray(0, 6)) !== ((bits[6] << 8) | bits[7]) || bits[0] >> 4 !== 1 || (bits[0] & 7) !== 1) return null;
  const day = (bits[1] << 8) | bits[2];
  const margin = Math.min(...Array.from(votes, (v, k) => Math.abs(v) / Math.max(1, counts[k])));
  return {
    system: 'Splatweave maker', made: bits[0] & 8 ? 'altered' : 'created',
    date: new Date(DAY0 + day * 86400e3).toISOString().slice(0, 10), idStart: hex(bits.subarray(3, 6)),
    value: hex(bits), confidence: Math.round(margin * 1000) / 1000,
  };
}
