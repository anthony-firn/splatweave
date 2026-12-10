// SIFT on WebGPU: sift.rs step for step in WGSL compute shaders, for the session's frames. The CPU makes each frame's
// job (gpusift.rs: the picture's box and the pyramid's blur kernels); this builds the pyramid, finds and refines the
// extrema, gives them orientations and describes them, and hands back the described keypoints (records), which the
// CPU turns into features as its own SIFT does. The arithmetic is the CPU's, in f32 and in the same order; libm's
// expf and atan2f are ported bit for bit. The CPU's few f64 steps (refining the extrema, the orientation histogram)
// are f32 here, and sin and cos are close but not libm's. Only keypoints on the job's mask (widened by a pixel) are
// described.
//
//   const sift = await GpuSift.create();
//   const records = await sift.run(job);  // job: the bytes of cam_gpu_next; null if a frame overflows the buffers
//
// With create({ timing: true }) and the adapter's timestamp-query, each frame's dispatches go in one compute pass per
// phase (pyramid, detect, gradient, orient, describe) and each pass is timed on the GPU; timing() gives the means a
// frame. (Chrome rounds timestamps to 100 us; the difference of two is unbiased over many passes.) Without it the frame
// is one pass, untimed, and timing() has the CPU's side only.

const KP_WORDS = 8; // x, y, sigma (f32), level s, octave, the detection's y and x
const JOB_WORDS = 4; // keypoint, rank, angle (f32)
export const REC_WORDS = 138; // as gpusift.rs
const SLOT = 256; // bytes per dispatch's parameters (the uniform offset alignment)
const SLOTS = 1024;
const QUERIES = 1024; // timestamps a frame (two a pass); past them the passes go untimed
// each kernel's phase (args: the indirect arguments of the step after it; mode 2 is describe's)
const PHASE = { upsample: "pyramid", downsample: "pyramid", blur_h: "pyramid", blur_v: "pyramid", dog: "pyramid",
  detect: "detect", gradient: "gradient", orient: "orient", describe: "describe" };

const PRELUDE = /* wgsl */ `
struct P {
  w: u32, h: u32, w2: u32, h2: u32,
  koff: u32, klen: u32, oct: u32, s: u32,
  peak: f32, edge: f32, sigma0: f32, levels: u32,
  maxor: u32, kcap: u32, jcap: u32, mode: u32,
  bw: u32, bh: u32, first: i32, masked: u32,
}
@group(0) @binding(0) var<uniform> p: P;
`;

// libm (FreeBSD's e_expf.c, s_atanf.c, e_atan2f.c, via the libm crate) in f32, bit for bit; constants as hex floats.
const MATH = /* wgsl */ `
const P1: f32 = 0x1.55551ep-3f;
const P2: f32 = -0x1.6aa42ap-9f;
const LN2_HI: f32 = 0x1.62e4p-1f;
const LN2_LO: f32 = 0x1.7f7d1cp-20f;
const INV_LN2: f32 = 0x1.715476p+0f;
const AT0: f32 = 0x1.555552p-2f;
const AT1: f32 = -0x1.99953p-3f;
const AT2: f32 = 0x1.23ea1ap-3f;
const AT3: f32 = -0x1.b4248ep-4f;
const AT4: f32 = 0x1.f9584ap-5f;
const PI: f32 = 0x1.921fb6p+1f;
const PI_LO: f32 = -0x1.777a5cp-24f;
const PIO2: f32 = 0x1.921fb6p+0f;
const TAU: f32 = 0x1.921fb6p+2f;
const EPS: f32 = 0x1p-23f;
const SQRT2: f32 = 0x1.6a09e6p+0f;
const S1: f32 = -0x1.555546p-3f;
const S2: f32 = 0x1.11073cp-7f;
const S3: f32 = -0x1.9943f2p-13f;
const C1: f32 = 0x1.55554ap-5f;
const C2: f32 = -0x1.6c0c34p-10f;
const C3: f32 = 0x1.99eb9cp-16f;
const DP1: f32 = 0x1.92p+0f;
const DP2: f32 = 0x1.fb4p-12f;
const DP3: f32 = 0x1.4442d2p-24f;
const TWO_OVER_PI: f32 = 0x1.45f306p-1f;
const LN2F: f32 = 0x1.62e43p-1f;

fn expf(x_in: f32) -> f32 {
  var x = x_in;
  var hx = bitcast<u32>(x);
  let sign = hx >> 31u;
  hx = hx & 0x7fffffffu;
  if (hx >= 0x42aeac50u) {
    if (hx > 0x7f800000u) { return x; }
    if (hx >= 0x42b17218u && sign == 0u) { return x * 0x1p127f; }
    if (sign != 0u && hx >= 0x42cff1b5u) { return 0.0f; }
  }
  var k: i32 = 0;
  var hi: f32 = 0.0f;
  var lo: f32 = 0.0f;
  if (hx > 0x3eb17218u) {
    if (hx > 0x3f851592u) {
      k = i32(INV_LN2 * x + select(0.5f, -0.5f, sign != 0u));
    } else {
      k = 1 - i32(sign) - i32(sign);
    }
    let kf = f32(k);
    hi = x - kf * LN2_HI;
    lo = kf * LN2_LO;
    x = hi - lo;
  } else if (hx > 0x39000000u) {
    k = 0;
    hi = x;
    lo = 0.0f;
  } else {
    return 1.0f + x;
  }
  let xx = x * x;
  let c = x - xx * (P1 + xx * P2);
  let y = 1.0f + (x * c / (2.0f - c) - lo + hi);
  if (k == 0) { return y; }
  return ldexp(y, k);
}

fn atan_hi(id: i32) -> f32 {
  if (id == 0) { return 0x1.dac67p-2f; }
  if (id == 1) { return 0x1.921fb4p-1f; }
  if (id == 2) { return 0x1.f730bcp-1f; }
  return 0x1.921fb4p+0f;
}

fn atan_lo(id: i32) -> f32 {
  if (id == 0) { return 0x1.586ed2p-28f; }
  if (id == 1) { return 0x1.4442dp-25f; }
  if (id == 2) { return 0x1.281f68p-25f; }
  return 0x1.4442dp-24f;
}

fn atanf(x_in: f32) -> f32 {
  var x = x_in;
  var ix = bitcast<u32>(x);
  let sign = (ix >> 31u) != 0u;
  ix = ix & 0x7fffffffu;
  if (ix >= 0x4c800000u) {
    let z = atan_hi(3) + 0x1p-120f;
    return select(z, -z, sign);
  }
  var id: i32 = -1;
  if (ix < 0x3ee00000u) {
    if (ix < 0x39800000u) { return x; }
  } else {
    x = abs(x);
    if (ix < 0x3f980000u) {
      if (ix < 0x3f300000u) {
        x = (2.0f * x - 1.0f) / (2.0f + x);
        id = 0;
      } else {
        x = (x - 1.0f) / (x + 1.0f);
        id = 1;
      }
    } else if (ix < 0x401c0000u) {
      x = (x - 1.5f) / (1.0f + 1.5f * x);
      id = 2;
    } else {
      x = -1.0f / x;
      id = 3;
    }
  }
  let z = x * x;
  let w = z * z;
  let s1 = z * (AT0 + w * (AT2 + w * AT4));
  let s2 = w * (AT1 + w * AT3);
  if (id < 0) { return x - x * (s1 + s2); }
  let r = atan_hi(id) - ((x * (s1 + s2) - atan_lo(id)) - x);
  return select(r, -r, sign);
}

fn atan2f(y: f32, x: f32) -> f32 {
  var ix = bitcast<u32>(x);
  var iy = bitcast<u32>(y);
  if (ix == 0x3f800000u) { return atanf(y); }
  let m = ((iy >> 31u) & 1u) | ((ix >> 30u) & 2u);
  ix = ix & 0x7fffffffu;
  iy = iy & 0x7fffffffu;
  if (iy == 0u) {
    if (m <= 1u) { return y; }
    if (m == 2u) { return PI; }
    return -PI;
  }
  if (ix == 0u || ix + (26u << 23u) < iy) { return select(PIO2, -PIO2, (m & 1u) != 0u); }
  var z = 0.0f;
  if (!((m & 2u) != 0u && iy + (26u << 23u) < ix)) { z = atanf(abs(y / x)); }
  if (m == 0u) { return z; }
  if (m == 1u) { return -z; }
  if (m == 2u) { return PI - (z - PI_LO); }
  return (z - PI_LO) - PI;
}

// sin and cos of 0 .. 2 pi (not libm's: quadrant, Cody and Waite's reduction, Cephes' polynomials)
fn sincosf(x: f32) -> vec2f {
  let n = floor(x * TWO_OVER_PI + 0.5f);
  let r = ((x - n * DP1) - n * DP2) - n * DP3;
  let z = r * r;
  let s = ((S3 * z + S2) * z + S1) * z * r + r;
  let c = ((C3 * z + C2) * z + C1) * z * z - 0.5f * z + 1.0f;
  let q = i32(n) & 3;
  if (q == 0) { return vec2f(s, c); }
  if (q == 1) { return vec2f(c, -s); }
  if (q == 2) { return vec2f(-s, -c); }
  return vec2f(-c, s);
}

// 2^t, t >= 0 (powf(2, t) to a few ulp)
fn pow2f(t: f32) -> f32 {
  let n = floor(t);
  return ldexp(expf((t - n) * LN2F), i32(n));
}
`;

const KERNELS = {
  // VLFeat's upsampling by 2 (sift.rs upsample): rows first, then columns, the last repeated
  upsample: /* wgsl */ `
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
fn row(x2: u32, y: u32) -> f32 {
  let x = x2 / 2u;
  let a = src[y * p.w + x];
  if (x2 % 2u == 0u || x + 1u >= p.w) { return a; }
  return 0.5f * (a + src[y * p.w + x + 1u]);
}
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let w2 = 2u * p.w;
  if (g.x >= w2 || g.y >= 2u * p.h) { return; }
  let y = g.y / 2u;
  let a = row(g.x, y);
  var v = a;
  if (g.y % 2u == 1u && y + 1u < p.h) { v = 0.5f * (a + row(g.x, y + 1u)); }
  dst[g.y * w2 + g.x] = v;
}`,
  downsample: /* wgsl */ `
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= p.w2 || g.y >= p.h2) { return; }
  dst[g.y * p.w2 + g.x] = src[2u * g.y * p.w + 2u * g.x];
}`,
  // the separable blur's two passes (sift.rs blur): the borders continued, the sum in the kernel's order from 0
  blur_h: /* wgsl */ `
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<storage, read> k: array<f32>;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= p.w || g.y >= p.h) { return; }
  let r = i32(p.klen / 2u);
  var acc = 0.0f;
  for (var i = 0; i < i32(p.klen); i++) {
    let xx = clamp(i32(g.x) + i - r, 0, i32(p.w) - 1);
    acc = acc + k[p.koff + u32(i)] * src[g.y * p.w + u32(xx)];
  }
  dst[g.y * p.w + g.x] = acc;
}`,
  blur_v: /* wgsl */ `
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<storage, read> k: array<f32>;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= p.w || g.y >= p.h) { return; }
  let r = i32(p.klen / 2u);
  var acc = 0.0f;
  for (var i = 0; i < i32(p.klen); i++) {
    let yy = clamp(i32(g.y) + i - r, 0, i32(p.h) - 1);
    acc = acc + k[p.koff + u32(i)] * src[u32(yy) * p.w + g.x];
  }
  dst[g.y * p.w + g.x] = acc;
}`,
  dog: /* wgsl */ `
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= p.w || g.y >= p.h) { return; }
  let i = g.y * p.w + g.x;
  dst[i] = b[i] - a[i];
}`,
  // gradient modulus and angle in [0, 2 pi) (sift.rs gradient)
  gradient: /* wgsl */ `
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> gm: array<f32>;
@group(0) @binding(3) var<storage, read_write> ga: array<f32>;
fn at(x: u32, y: u32) -> f32 { return src[y * p.w + x]; }
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let x = g.x;
  let y = g.y;
  if (x >= p.w || y >= p.h) { return; }
  var gx = 0.0f;
  if (p.w >= 2u) {
    if (x == 0u) { gx = at(1u, y) - at(0u, y); }
    else if (x == p.w - 1u) { gx = at(x, y) - at(x - 1u, y); }
    else { gx = 0.5f * (at(x + 1u, y) - at(x - 1u, y)); }
  }
  var gy = 0.0f;
  if (p.h >= 2u) {
    if (y == 0u) { gy = at(x, 1u) - at(x, 0u); }
    else if (y == p.h - 1u) { gy = at(x, y) - at(x, y - 1u); }
    else { gy = 0.5f * (at(x, y + 1u) - at(x, y - 1u)); }
  }
  gm[y * p.w + x] = sqrt(gx * gx + gy * gy);
  var t = atan2f(gy, gx);
  if (t < 0.0f) { t = t + TAU; }
  if (t >= TAU) { t = t - TAU; }
  ga[y * p.w + x] = t;
}`,
  // one counter step, on one thread: 0, the level's first keypoint; 1, the orientation pass's size and the level's
  // first job; 2, the descriptor pass's size
  args: /* wgsl */ `
@group(0) @binding(1) var<storage, read_write> cnt: array<u32>;
@group(0) @binding(2) var<storage, read_write> args: array<u32>;
@compute @workgroup_size(1)
fn main() {
  let nk = min(cnt[0], p.kcap);
  let nj = min(cnt[1], p.jcap);
  if (p.mode == 0u) {
    cnt[3] = nk;
  } else if (p.mode == 1u) {
    args[0] = (nk - cnt[3] + 63u) / 64u;
    args[1] = 1u;
    args[2] = 1u;
    cnt[4] = nj;
  } else {
    args[3] = (nj - cnt[4] + 63u) / 64u;
    args[4] = 1u;
    args[5] = 1u;
  }
}`,
  // extrema of DoG level s against its 26 neighbours, refined (VLFeat: up to 5 moves of a pixel), kept as sift.rs
  // keeps them (f32 where the CPU has f64)
  detect: /* wgsl */ `
@group(0) @binding(1) var<storage, read> dm: array<f32>;
@group(0) @binding(2) var<storage, read> dc: array<f32>;
@group(0) @binding(3) var<storage, read> dp: array<f32>;
@group(0) @binding(4) var<storage, read_write> kps: array<u32>;
@group(0) @binding(5) var<storage, read_write> cnt: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read> mask: array<u32>;
fn m_(x: i32, y: i32) -> f32 { return dm[u32(y) * p.w + u32(x)]; }
fn c_(x: i32, y: i32) -> f32 { return dc[u32(y) * p.w + u32(x)]; }
fn q_(x: i32, y: i32) -> f32 { return dp[u32(y) * p.w + u32(x)]; }
fn extremum(v: f32, x: i32, y: i32, high: bool) -> bool {
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      let a = m_(x + dx, y + dy);
      let b = q_(x + dx, y + dy);
      let c = c_(x + dx, y + dy);
      let centre = dx == 0 && dy == 0;
      if (high) {
        if (!(v > a) || !(v > b) || (!centre && !(v > c))) { return false; }
      } else {
        if (!(v < a) || !(v < b) || (!centre && !(v < c))) { return false; }
      }
    }
  }
  return true;
}
fn solve3(a_in: array<array<f32, 3>, 3>, b_in: array<f32, 3>) -> vec4f {
  var a = a_in;
  var b = b_in;
  for (var j = 0; j < 3; j++) {
    var pv = j;
    for (var i = j + 1; i < 3; i++) {
      if (abs(a[i][j]) > abs(a[pv][j])) { pv = i; }
    }
    if (abs(a[pv][j]) < 1e-10f) { return vec4f(0.0f); }
    let ta = a[j];
    a[j] = a[pv];
    a[pv] = ta;
    let tb = b[j];
    b[j] = b[pv];
    b[pv] = tb;
    for (var i = j + 1; i < 3; i++) {
      let t = a[i][j] / a[j][j];
      for (var k = j; k < 3; k++) { a[i][k] = a[i][k] - t * a[j][k]; }
      b[i] = b[i] - t * b[j];
    }
  }
  var x: array<f32, 3>;
  for (var i = 2; i >= 0; i--) {
    var s = b[i];
    for (var k = i + 1; k < 3; k++) { s = s - a[i][k] * x[k]; }
    x[i] = s / a[i][i];
  }
  return vec4f(x[0], x[1], x[2], 1.0f);
}
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let w = i32(p.w);
  let h = i32(p.h);
  let x = i32(g.x) + 1;
  let y = i32(g.y) + 1;
  if (x >= w - 1 || y >= h - 1) { return; }
  let v = c_(x, y);
  let tp = p.peak;
  let is_max = v >= 0.8f * tp && extremum(v, x, y, true);
  let is_min = !is_max && v <= -0.8f * tp && extremum(v, x, y, false);
  if (!(is_max || is_min)) { return; }
  var xi = x;
  var yi = y;
  var b = vec3f(0.0f);
  var dxx = 0.0f;
  var dyy = 0.0f;
  var dxy = 0.0f;
  var grad = vec3f(0.0f);
  var d0 = 0.0f;
  for (var it = 0; it < 5; it++) {
    d0 = c_(xi, yi);
    let gx = 0.5f * (c_(xi + 1, yi) - c_(xi - 1, yi));
    let gy = 0.5f * (c_(xi, yi + 1) - c_(xi, yi - 1));
    let gs = 0.5f * (q_(xi, yi) - m_(xi, yi));
    dxx = c_(xi + 1, yi) + c_(xi - 1, yi) - 2.0f * d0;
    dyy = c_(xi, yi + 1) + c_(xi, yi - 1) - 2.0f * d0;
    let dss = q_(xi, yi) + m_(xi, yi) - 2.0f * d0;
    dxy = 0.25f * (c_(xi + 1, yi + 1) + c_(xi - 1, yi - 1) - c_(xi - 1, yi + 1) - c_(xi + 1, yi - 1));
    let dxs = 0.25f * (q_(xi + 1, yi) + m_(xi - 1, yi) - m_(xi + 1, yi) - q_(xi - 1, yi));
    let dys = 0.25f * (q_(xi, yi + 1) + m_(xi, yi - 1) - m_(xi, yi + 1) - q_(xi, yi - 1));
    grad = vec3f(gx, gy, gs);
    let r = solve3(array<array<f32, 3>, 3>(array<f32, 3>(dxx, dxy, dxs), array<f32, 3>(dxy, dyy, dys), array<f32, 3>(dxs, dys, dss)),
                   array<f32, 3>(-gx, -gy, -gs));
    b = r.xyz;
    let mdx = select(0, 1, b.x > 0.6f && xi < w - 2) + select(0, -1, b.x < -0.6f && xi > 1);
    let mdy = select(0, 1, b.y > 0.6f && yi < h - 2) + select(0, -1, b.y < -0.6f && yi > 1);
    if (mdx == 0 && mdy == 0) { break; }
    xi += mdx;
    yi += mdy;
  }
  let val = d0 + 0.5f * (grad.x * b.x + grad.y * b.y + grad.z * b.z);
  let num = (dxx + dyy) * (dxx + dyy);
  let den = dxx * dyy - dxy * dxy;
  let te = p.edge;
  var edge_ok = false;
  if (den != 0.0f) {
    let score = num / den;
    edge_ok = score < (te + 1.0f) * (te + 1.0f) / te && score >= 0.0f;
  }
  let xn = f32(xi) + b.x;
  let yn = f32(yi) + b.y;
  let sn = f32(p.s) + b.z;
  let good = abs(val) > tp && edge_ok && abs(b.x) < 1.5f && abs(b.y) < 1.5f && abs(b.z) < 1.5f
    && xn >= 0.0f && xn <= f32(w - 1) && yn >= 0.0f && yn <= f32(h - 1) && sn >= 0.0f && sn <= f32(p.levels + 2u);
  if (!good) { return; }
  // only on the mask widened by a pixel (the job's): the CPU's exact test comes after (gpusift.rs finish)
  if (p.masked != 0u) {
    let xper = ldexp(1.0f, p.first + i32(p.oct));
    let px = i32(floor(xn * xper + 0.5f));
    let py = i32(floor(yn * xper + 0.5f));
    if (px < 0 || py < 0 || px >= i32(p.bw) || py >= i32(p.bh)) { return; }
    let i = u32(py) * p.bw + u32(px);
    if (((mask[i >> 2u] >> ((i & 3u) * 8u)) & 0xffu) == 0u) { return; }
  }
  let idx = atomicAdd(&cnt[0], 1u);
  if (idx >= p.kcap) { return; }
  let o = idx * ${KP_WORDS}u;
  kps[o] = bitcast<u32>(xn);
  kps[o + 1u] = bitcast<u32>(yn);
  kps[o + 2u] = bitcast<u32>(p.sigma0 * pow2f(sn / f32(p.levels)));
  kps[o + 3u] = p.s;
  kps[o + 4u] = p.oct;
  kps[o + 5u] = u32(y);
  kps[o + 6u] = u32(x);
  kps[o + 7u] = 0u;
}`,
  // the level's keypoints' orientations (sift.rs orientations; the histogram in f32), the strongest first, as jobs
  orient: /* wgsl */ `
@group(0) @binding(1) var<storage, read> gm: array<f32>;
@group(0) @binding(2) var<storage, read> ga: array<f32>;
@group(0) @binding(3) var<storage, read> kps: array<u32>;
@group(0) @binding(4) var<storage, read_write> cnt: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> jobs: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let idx = atomicLoad(&cnt[3]) + g.x;
  if (idx >= min(atomicLoad(&cnt[0]), p.kcap)) { return; }
  let o = idx * ${KP_WORDS}u;
  let kx = bitcast<f32>(kps[o]);
  let ky = bitcast<f32>(kps[o + 1u]);
  let sigma = bitcast<f32>(kps[o + 2u]);
  let w = i32(p.w);
  let h = i32(p.h);
  let xi = i32(kx + 0.5f);
  let yi = i32(ky + 0.5f);
  let sigmaw = 1.5f * sigma;
  let wr = max(i32(floor(3.0f * sigmaw)), 1);
  if (xi < 0 || xi > w - 1 || yi < 0 || yi > h - 1) { return; }
  var hist: array<f32, 36>;
  for (var ys = max(-wr, -yi); ys <= min(wr, h - 1 - yi); ys++) {
    for (var xs = max(-wr, -xi); xs <= min(wr, w - 1 - xi); xs++) {
      let dx = f32(xi + xs) - kx;
      let dy = f32(yi + ys) - ky;
      let r2 = dx * dx + dy * dy;
      if (r2 >= f32(wr * wr) + 0.6f) { continue; }
      let wgt = expf(-r2 / (2.0f * sigmaw * sigmaw));
      let i = u32(yi + ys) * p.w + u32(xi + xs);
      let fbin = 36.0f * ga[i] / TAU;
      var bin = i32(floor(fbin)) % 36;
      if (bin < 0) { bin += 36; }
      hist[bin] = hist[bin] + gm[i] * wgt;
    }
  }
  for (var it = 0; it < 6; it++) {
    var prev = hist[35];
    let first = hist[0];
    for (var i = 0; i < 35; i++) {
      let nh = (prev + hist[i] + hist[i + 1]) / 3.0f;
      prev = hist[i];
      hist[i] = nh;
    }
    hist[35] = (prev + hist[35] + first) / 3.0f;
  }
  var maxh = 0.0f;
  for (var i = 0; i < 36; i++) { maxh = max(maxh, hist[i]); }
  // the four strongest peaks, ties in bin order (a stable sort)
  var pv: array<f32, 4>;
  var pt: array<f32, 4>;
  var np = 0;
  for (var i = 0; i < 36; i++) {
    let h0 = hist[i];
    let hm = hist[(i + 35) % 36];
    let hp = hist[(i + 1) % 36];
    if (h0 > 0.8f * maxh && h0 > hm && h0 > hp) {
      let di = -0.5f * (hp - hm) / (hp + hm - 2.0f * h0);
      let th = TAU * (f32(i) + di + 0.5f) / 36.0f;
      var at = np;
      while (at > 0 && pv[at - 1] < h0) { at -= 1; }
      if (at < 4) {
        for (var j = min(np, 3); j > at; j--) {
          pv[j] = pv[j - 1];
          pt[j] = pt[j - 1];
        }
        pv[at] = h0;
        pt[at] = th;
        np = min(np + 1, 4);
      }
    }
  }
  for (var r = 0; r < min(np, i32(p.maxor)); r++) {
    let j = atomicAdd(&cnt[1], 1u);
    if (j < p.jcap) {
      jobs[j * ${JOB_WORDS}u] = idx;
      jobs[j * ${JOB_WORDS}u + 1u] = u32(r);
      jobs[j * ${JOB_WORDS}u + 2u] = bitcast<u32>(pt[r]);
      jobs[j * ${JOB_WORDS}u + 3u] = 0u;
    }
  }
}`,
  // one descriptor a job (sift.rs descriptor, all f32 there too), into its record
  describe: /* wgsl */ `
@group(0) @binding(1) var<storage, read> gm: array<f32>;
@group(0) @binding(2) var<storage, read> ga: array<f32>;
@group(0) @binding(3) var<storage, read> kps: array<u32>;
@group(0) @binding(4) var<storage, read> cnt: array<u32>;
@group(0) @binding(5) var<storage, read> jobs: array<u32>;
@group(0) @binding(6) var<storage, read_write> recs: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let j = cnt[4] + g.x;
  if (j >= min(cnt[1], p.jcap)) { return; }
  let idx = jobs[j * ${JOB_WORDS}u];
  let angle0 = bitcast<f32>(jobs[j * ${JOB_WORDS}u + 2u]);
  let o = idx * ${KP_WORDS}u;
  let kx = bitcast<f32>(kps[o]);
  let ky = bitcast<f32>(kps[o + 1u]);
  let sigma = bitcast<f32>(kps[o + 2u]);
  let ro = j * ${REC_WORDS}u;
  recs[ro] = kps[o + 4u];
  recs[ro + 1u] = kps[o + 3u];
  recs[ro + 2u] = kps[o + 5u];
  recs[ro + 3u] = kps[o + 6u];
  recs[ro + 4u] = jobs[j * ${JOB_WORDS}u + 1u];
  recs[ro + 6u] = kps[o];
  recs[ro + 7u] = kps[o + 1u];
  recs[ro + 8u] = kps[o + 2u];
  recs[ro + 9u] = bitcast<u32>(angle0);
  let w = i32(p.w);
  let h = i32(p.h);
  let xi = i32(kx + 0.5f);
  let yi = i32(ky + 0.5f);
  var d: array<f32, 128>;
  var ok = !(xi < 0 || xi >= w || yi < 0 || yi >= h - 1);
  if (ok) {
    let sc = sincosf(angle0);
    let st0 = sc.x;
    let ct0 = sc.y;
    let sbp = 3.0f * sigma + EPS;
    let wr = i32(floor(SQRT2 * sbp * 5.0f / 2.0f + 0.5f));
    let wsigma = 2.0f;
    for (var dyi = max(-wr, 1 - yi); dyi <= min(wr, h - yi - 2); dyi++) {
      for (var dxi = max(-wr, 1 - xi); dxi <= min(wr, w - xi - 2); dxi++) {
        let i = u32(yi + dyi) * p.w + u32(xi + dxi);
        let m = gm[i];
        var theta = ga[i] - angle0;
        if (theta < 0.0f) { theta = theta + TAU; }
        let dx = f32(xi + dxi) - kx;
        let dy = f32(yi + dyi) - ky;
        let nx = (ct0 * dx + st0 * dy) / sbp;
        let ny = (-st0 * dx + ct0 * dy) / sbp;
        let nt = 8.0f * theta / TAU;
        let win = expf(-(nx * nx + ny * ny) / (2.0f * wsigma * wsigma));
        let binx = i32(floor(nx - 0.5f));
        let biny = i32(floor(ny - 0.5f));
        let bint = i32(floor(nt));
        let rbinx = nx - (f32(binx) + 0.5f);
        let rbiny = ny - (f32(biny) + 0.5f);
        let rbint = nt - f32(bint);
        for (var dbx = 0; dbx < 2; dbx++) {
          for (var dby = 0; dby < 2; dby++) {
            let bx = binx + dbx;
            let by = biny + dby;
            if (bx < -2 || bx >= 2 || by < -2 || by >= 2) { continue; }
            for (var dbt = 0; dbt < 2; dbt++) {
              let wgt = win * m * abs(1.0f - f32(dbx) - rbinx) * abs(1.0f - f32(dby) - rbiny) * abs(1.0f - f32(dbt) - rbint);
              var bt = (bint + dbt) % 8;
              if (bt < 0) { bt += 8; }
              let k = (by + 2) * 32 + (bx + 2) * 8 + bt;
              d[k] = d[k] + wgt;
            }
          }
        }
      }
    }
    var n = 0.0f;
    for (var i = 0; i < 128; i++) { n = n + d[i] * d[i]; }
    n = sqrt(n);
    if (n <= 0.0f) {
      ok = false;
    } else {
      for (var i = 0; i < 128; i++) { d[i] = min(d[i] / n, 0.2f); }
      var n2 = 0.0f;
      for (var i = 0; i < 128; i++) { n2 = n2 + d[i] * d[i]; }
      n2 = sqrt(n2);
      if (n2 > 0.0f) {
        for (var i = 0; i < 128; i++) { d[i] = d[i] / n2; }
      }
    }
  }
  recs[ro + 5u] = select(0u, 1u, ok);
  for (var i = 0u; i < 128u; i++) { recs[ro + 10u + i] = bitcast<u32>(d[i]); }
}`,
};

const MATH_USERS = new Set(["gradient", "detect", "orient", "describe"]);

/// The adapter, asked for up to 4 times 3 s apart (null can mean the GPU process is still starting; the platform
/// lane's recipe, platform/NOTES.md). -> { adapter (or null), asked: { attempts, ms } }
export async function askAdapter() {
  if (!navigator.gpu) return { adapter: null, asked: null };
  let adapter = null, attempts = 0;
  const t0 = performance.now();
  for (; attempts < 4 && !adapter; attempts++) {
    if (attempts) await new Promise((r) => setTimeout(r, 3000));
    adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  }
  return { adapter, asked: { attempts, ms: Math.round(performance.now() - t0) } };
}

export class GpuSift {
  /// A device on the browser's adapter, the kernels compiled. kcap: keypoints a frame; jcap: descriptors.
  static async create({ kcap = 65536, jcap = 16384, timing = false } = {}) {
    if (!navigator.gpu) throw new Error("no WebGPU (navigator.gpu)");
    const { adapter, asked } = await askAdapter();
    if (!adapter) throw new Error(`no WebGPU adapter (asked ${asked.attempts} times in ${asked.ms} ms)`);
    const stamps = timing && adapter.features.has("timestamp-query");
    const device = await adapter.requestDevice({
      requiredFeatures: stamps ? ["timestamp-query"] : [],
      requiredLimits: {
        maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
        maxBufferSize: adapter.limits.maxBufferSize,
        maxStorageBuffersPerShaderStage: Math.min(8, adapter.limits.maxStorageBuffersPerShaderStage),
      },
    });
    const errors = [];
    device.addEventListener("uncapturederror", (e) => errors.push(e.error.message));
    const pipes = {};
    for (const [name, body] of Object.entries(KERNELS)) {
      const module = device.createShaderModule({ code: PRELUDE + (MATH_USERS.has(name) ? MATH : "") + body });
      const info = await module.getCompilationInfo();
      const bad = info.messages.filter((m) => m.type === "error");
      if (bad.length) throw new Error(`${name}: ${bad.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join("; ")}`);
      pipes[name] = await device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint: "main" } });
    }
    const i = adapter.info || {};
    const info = { vendor: i.vendor, architecture: i.architecture, device: i.device, description: i.description, asked };
    if (timing) info.timestamps = stamps;
    return new GpuSift(device, pipes, info, kcap, jcap, errors, stamps);
  }

  constructor(device, pipes, info, kcap, jcap, errors, stamps = false) {
    Object.assign(this, { device, pipes, info, kcap, jcap, errors });
    const U = GPUBufferUsage;
    const buf = (size, usage) => device.createBuffer({ size, usage });
    // sums over the frames: the CPU's side of run (encode: up to the submit; wait: until the counters are read;
    // read: the records), and with timestamps each phase's passes on the GPU, the span from the first pass's start
    // to the last's end, the passes, those past QUERIES, and any pass whose end read before its start
    this.tm = { frames: 0, encode: 0, wait: 0, read: 0, phase: {}, span: 0, passes: 0, untimed: 0, backwards: 0 };
    this.ts = stamps
      ? { set: device.createQuerySet({ type: "timestamp", count: QUERIES }), resolve: buf(QUERIES * 8, U.QUERY_RESOLVE | U.COPY_SRC),
          read: buf(QUERIES * 8, U.MAP_READ | U.COPY_DST) }
      : null;
    this.params = buf(SLOTS * SLOT, U.UNIFORM | U.COPY_DST);
    this.paramData = new ArrayBuffer(SLOTS * SLOT);
    this.pu = new Uint32Array(this.paramData);
    this.pf = new Float32Array(this.paramData);
    this.cnt = buf(32, U.STORAGE | U.COPY_SRC | U.COPY_DST);
    this.args = buf(32, U.STORAGE | U.INDIRECT);
    this.kps = buf(kcap * KP_WORDS * 4, U.STORAGE);
    this.jobs = buf(jcap * JOB_WORDS * 4, U.STORAGE);
    this.recs = buf(jcap * REC_WORDS * 4, U.STORAGE | U.COPY_SRC);
    this.readCnt = buf(32, U.MAP_READ | U.COPY_DST);
    this.readRecs = buf(jcap * REC_WORDS * 4, U.MAP_READ | U.COPY_DST);
    this.cap = 0; // floats an image buffer holds
    this.free = [];
    this.base = null;
    this.baseCap = 0;
    this.weights = null;
    this.weightsCap = 0;
  }

  // buffers for images of up to `floats`, the box of `baseFloats` and `nweights` kernel weights
  ensure(floats, baseFloats, nweights) {
    const U = GPUBufferUsage;
    if (floats > this.cap) {
      for (const b of this.free) b.destroy();
      this.free = [];
      this.cap = Math.ceil(floats * 1.1);
    }
    if (baseFloats > this.baseCap) {
      this.base?.destroy();
      this.mask?.destroy();
      this.baseCap = Math.ceil(baseFloats * 1.1);
      this.base = this.device.createBuffer({ size: this.baseCap * 4, usage: U.STORAGE | U.COPY_DST });
      this.mask = this.device.createBuffer({ size: Math.ceil(this.baseCap / 4) * 4, usage: U.STORAGE | U.COPY_DST });
    }
    if (nweights > this.weightsCap) {
      this.weights?.destroy();
      this.weightsCap = Math.max(256, nweights);
      this.weights = this.device.createBuffer({ size: this.weightsCap * 4, usage: U.STORAGE | U.COPY_DST });
    }
  }

  img(w, h) {
    const buf = this.free.pop() || this.device.createBuffer({ size: this.cap * 4, usage: GPUBufferUsage.STORAGE });
    return { buf, w, h, pooled: true };
  }

  rel(im) {
    if (im && im.pooled) this.free.push(im.buf);
  }

  // with timestamps, the open pass if it is `phase`'s, else a new one, timed while there are queries left
  phasePass(phase) {
    const t = this.ts;
    if (t.pass && t.phase === phase) return t.pass;
    t.pass?.end();
    const k = t.n;
    const timed = k + 2 <= QUERIES;
    t.pass = this.enc.beginComputePass(timed ? { timestampWrites: { querySet: t.set, beginningOfPassWriteIndex: k, endOfPassWriteIndex: k + 1 } } : {});
    if (timed) {
      t.phases.push(phase);
      t.n += 2;
    } else this.tm.untimed++;
    t.phase = phase;
    return t.pass;
  }

  /// The means a frame (ms) of what run timed (see this.tm), or undefined before any frame.
  timing() {
    const t = this.tm;
    if (!t.frames) return undefined;
    const per = (x) => Math.round((x / t.frames) * 1000) / 1000;
    const out = { frames: t.frames, cpu_ms: { encode: per(t.encode), wait: per(t.wait), read: per(t.read) } };
    if (this.ts) {
      out.gpu_ms = Object.fromEntries(Object.entries(t.phase).map(([k, v]) => [k, per(v)]));
      out.gpu_ms.passes_sum = per(Object.values(t.phase).reduce((a, b) => a + b, 0));
      out.gpu_ms.span = per(t.span);
      Object.assign(out, { passes: per(t.passes), untimed: t.untimed, backwards: t.backwards });
    }
    return out;
  }

  // one dispatch: its parameters in the next slot, its buffers at bindings 1 .. (pass null: the phase's, timed)
  go(pass, name, q, buffers, size) {
    if (this.slot >= SLOTS) throw new Error("too many dispatches for one frame");
    pass ||= this.phasePass(PHASE[name] ?? (q.mode === 2 ? "describe" : "detect"));
    const b = (this.slot * SLOT) / 4;
    const u = this.pu;
    const f = this.pf;
    u.fill(0, b, b + 20);
    u[b] = q.w ?? 0;
    u[b + 1] = q.h ?? 0;
    u[b + 2] = q.w2 ?? 0;
    u[b + 3] = q.h2 ?? 0;
    u[b + 4] = q.koff ?? 0;
    u[b + 5] = q.klen ?? 0;
    u[b + 6] = q.oct ?? 0;
    u[b + 7] = q.s ?? 0;
    f[b + 8] = q.peak ?? 0;
    f[b + 9] = q.edge ?? 0;
    f[b + 10] = q.sigma0 ?? 0;
    u[b + 11] = q.levels ?? 0;
    u[b + 12] = q.maxor ?? 0;
    u[b + 13] = this.kcap;
    u[b + 14] = this.jcap;
    u[b + 15] = q.mode ?? 0;
    u[b + 16] = q.bw ?? 0;
    u[b + 17] = q.bh ?? 0;
    new Int32Array(this.paramData)[b + 18] = q.first ?? 0;
    u[b + 19] = q.masked ?? 0;
    const pipe = this.pipes[name];
    const entries = [{ binding: 0, resource: { buffer: this.params, offset: this.slot * SLOT, size: 80 } }];
    buffers.forEach((buffer, i) => entries.push({ binding: i + 1, resource: { buffer } }));
    pass.setPipeline(pipe);
    pass.setBindGroup(0, this.device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries }));
    if (size.indirect !== undefined) pass.dispatchWorkgroupsIndirect(this.args, size.indirect);
    else pass.dispatchWorkgroups(size[0], size[1] ?? 1);
    this.slot++;
  }

  /// The described keypoints of one job (the bytes of cam_gpu_next): their count, then the records (gpusift.rs), as
  /// bytes for cam_gpu_done. null when the frame had more keypoints or descriptors than the buffers hold.
  async run(jobBytes) {
    const t0 = performance.now();
    const job = jobBytes.slice(); // aligned, and the module's memory may move
    const J = new Uint32Array(job.buffer, 0, job.byteLength >> 2);
    const F = new Float32Array(job.buffer, 0, job.byteLength >> 2);
    if (J[0] !== 1) throw new Error(`job version ${J[0]}`);
    const [cw, ch] = [J[3], J[4]];
    const first = J[5] | 0;
    const [nOct, S, maxor] = [J[6], J[7], J[8]];
    const common = { peak: F[9], edge: F[10], sigma0: F[11], levels: S, maxor, bw: cw, bh: ch, first, masked: J[17] ? 1 : 0 };
    const [firstBlur, wAt, nW, picAt, maskAt] = [J[12], J[14], J[15], J[16], J[17]];
    const kernel = (j) => ({ koff: J[32 + 2 * j], klen: J[33 + 2 * j] });
    let [w0, h0] = [cw, ch];
    for (let i = first; i < 0; i++) [w0, h0] = [2 * w0, 2 * h0];
    for (let i = 0; i < first; i++) [w0, h0] = [Math.ceil(w0 / 2), Math.ceil(h0 / 2)];
    this.ensure(Math.max(w0 * h0, cw * ch), cw * ch, nW);
    const maskWords = Math.ceil((cw * ch) / 4);
    const dev = this.device;
    dev.pushErrorScope("validation");
    dev.pushErrorScope("out-of-memory");
    dev.queue.writeBuffer(this.weights, 0, J, wAt, nW);
    dev.queue.writeBuffer(this.base, 0, F, picAt, cw * ch);
    // (no mask: the buffer is bound all the same, and not read)
    if (maskAt) dev.queue.writeBuffer(this.mask, 0, J, maskAt, maskWords);
    dev.queue.writeBuffer(this.cnt, 0, new Uint32Array(8));
    this.slot = 0;
    const enc = dev.createCommandEncoder();
    this.enc = enc;
    if (this.ts) Object.assign(this.ts, { pass: null, phase: null, n: 0, phases: [] });
    const pass = this.ts ? null : enc.beginComputePass();
    const wg = (w, h) => [Math.ceil(w / 16), Math.ceil(h / 16)];
    const blur = (src, j) => {
      const t = this.img(src.w, src.h);
      this.go(pass, "blur_h", { w: src.w, h: src.h, ...kernel(j) }, [src.buf, t.buf, this.weights], wg(src.w, src.h));
      const d = this.img(src.w, src.h);
      this.go(pass, "blur_v", { w: src.w, h: src.h, ...kernel(j) }, [t.buf, d.buf, this.weights], wg(src.w, src.h));
      this.rel(t);
      return d;
    };
    const dog = (a, b) => {
      const d = this.img(a.w, a.h);
      this.go(pass, "dog", { w: a.w, h: a.h }, [a.buf, b.buf, d.buf], wg(a.w, a.h));
      return d;
    };
    const down = (src) => {
      const d = this.img(Math.ceil(src.w / 2), Math.ceil(src.h / 2));
      this.go(pass, "downsample", { w: src.w, h: src.h, w2: d.w, h2: d.h }, [src.buf, d.buf], wg(d.w, d.h));
      return d;
    };
    let cur = { buf: this.base, w: cw, h: ch, pooled: false };
    for (let i = first; i < 0; i++) {
      const d = this.img(2 * cur.w, 2 * cur.h);
      this.go(pass, "upsample", { w: cur.w, h: cur.h }, [cur.buf, d.buf], wg(d.w, d.h));
      this.rel(cur);
      cur = d;
    }
    for (let i = 0; i < first; i++) {
      const d = down(cur);
      this.rel(cur);
      cur = d;
    }
    let g0 = cur;
    if (firstBlur) {
      g0 = blur(cur, 0);
      this.rel(cur);
    }
    for (let oct = 0; oct < nOct && g0; oct++) {
      const { w, h } = g0;
      if (w < 8 || h < 8) break;
      const g1 = blur(g0, 1);
      let dm = dog(g0, g1);
      this.rel(g0);
      g0 = null;
      let gcur = g1;
      let gnext = blur(gcur, 2);
      let dc = dog(gcur, gnext);
      for (let s = 1; s <= S; s++) {
        const gnn = blur(gnext, s + 2);
        const dp = dog(gnext, gnn);
        const q = { w, h, oct, s, ...common };
        this.go(pass, "args", { ...q, mode: 0 }, [this.cnt, this.args], [1]);
        this.go(pass, "detect", q, [dm.buf, dc.buf, dp.buf, this.kps, this.cnt, this.mask], wg(w - 2, h - 2));
        this.go(pass, "args", { ...q, mode: 1 }, [this.cnt, this.args], [1]);
        const gm = this.img(w, h);
        const ga = this.img(w, h);
        this.go(pass, "gradient", q, [gcur.buf, gm.buf, ga.buf], wg(w, h));
        this.go(pass, "orient", q, [gm.buf, ga.buf, this.kps, this.cnt, this.jobs], { indirect: 0 });
        this.go(pass, "args", { ...q, mode: 2 }, [this.cnt, this.args], [1]);
        this.go(pass, "describe", q, [gm.buf, ga.buf, this.kps, this.cnt, this.jobs, this.recs], { indirect: 12 });
        this.rel(gm);
        this.rel(ga);
        if (s === S) g0 = down(gcur);
        this.rel(gcur);
        this.rel(dm);
        [gcur, gnext, dm, dc] = [gnext, gnn, dc, dp];
      }
      this.rel(gcur);
      this.rel(gnext);
      this.rel(dm);
      this.rel(dc);
    }
    this.rel(g0);
    const ts = this.ts;
    if (ts) {
      ts.pass?.end();
      if (ts.n) {
        enc.resolveQuerySet(ts.set, 0, ts.n, ts.resolve, 0);
        enc.copyBufferToBuffer(ts.resolve, 0, ts.read, 0, ts.n * 8);
      }
    } else pass.end();
    enc.copyBufferToBuffer(this.cnt, 0, this.readCnt, 0, 32);
    dev.queue.writeBuffer(this.params, 0, this.paramData, 0, this.slot * SLOT);
    dev.queue.submit([enc.finish()]);
    const t1 = performance.now();
    const oom = await dev.popErrorScope();
    const invalid = await dev.popErrorScope();
    if (oom || invalid) throw new Error(`webgpu: ${(oom || invalid).message}`);
    await this.readCnt.mapAsync(GPUMapMode.READ);
    const c = new Uint32Array(this.readCnt.getMappedRange().slice(0));
    this.readCnt.unmap();
    if (this.errors.length) throw new Error(`webgpu: ${this.errors.join("; ")}`);
    const t2 = performance.now();
    const tm = this.tm;
    tm.frames += 1;
    tm.encode += t1 - t0;
    tm.wait += t2 - t1;
    if (ts && ts.n) {
      await ts.read.mapAsync(GPUMapMode.READ, 0, ts.n * 8);
      const v = new BigUint64Array(ts.read.getMappedRange(0, ts.n * 8).slice(0));
      ts.read.unmap();
      ts.phases.forEach((ph, k) => {
        const d = v[2 * k + 1] >= v[2 * k] ? Number(v[2 * k + 1] - v[2 * k]) / 1e6 : (tm.backwards++, 0);
        tm.phase[ph] = (tm.phase[ph] || 0) + d;
      });
      if (v[ts.n - 1] >= v[0]) tm.span += Number(v[ts.n - 1] - v[0]) / 1e6;
      tm.passes += ts.phases.length;
    }
    const t3 = performance.now();
    const [nk, nj] = [c[0], c[1]];
    this.last = { keypoints: nk, descriptors: nj, dispatches: this.slot };
    if (nk > this.kcap || nj > this.jcap) return null;
    const bytes = nj * REC_WORDS * 4;
    const out = new Uint8Array(4 + bytes);
    new DataView(out.buffer).setUint32(0, nj, true);
    if (nj > 0) {
      const e2 = dev.createCommandEncoder();
      e2.copyBufferToBuffer(this.recs, 0, this.readRecs, 0, bytes);
      dev.queue.submit([e2.finish()]);
      await this.readRecs.mapAsync(GPUMapMode.READ, 0, bytes);
      out.set(new Uint8Array(this.readRecs.getMappedRange(0, bytes)), 4);
      this.readRecs.unmap();
    }
    tm.read += performance.now() - t3;
    return out;
  }
}
