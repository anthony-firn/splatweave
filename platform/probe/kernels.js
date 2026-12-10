// WGSL kernels for the phase 0 spike: the matrix products and the attention tile the video model is made of.
//
//   matmul(cfg)     C[M x N] = A[M x K] . B[N x K]^T (B row-major by output, as a linear layer's weight), f32 or f16
//                   inputs, f32 accumulation. Tiled: a workgroup makes TM x TN outputs, each thread RM x RN, K in
//                   steps of TK through workgroup memory. M, N, K must be multiples of TM, TN, TK (no edge checks).
//   q6kMatmul(cfg)  the same with B in Q6_K (ggml's 6-bit k-quant, 256 weights a block), repacked on arrival into
//                   aligned planes: 52 u32 a block (ql 32 words, qh 16, scales 4) and one f32 scale d a block.
//                   Weights are dequantized while a tile is loaded; nothing is expanded in memory. K multiple of 256.
//   attention(cfg)  one flash-attention pass (online softmax): O = softmax(Q K^T / sqrt(D)) V per head, D = 128,
//                   16 queries a workgroup, keys in tiles of 32. S (sequence) multiple of 32 (queries 16).
//   copy            a plain read+write stream, for memory bandwidth.
//   fill            device-side pseudo-random inputs (no upload) for the timing runs.

export const DH = 128; // attention head width (Wan 2.1: 40 heads x 128 = 5120)

export function matmul({ TM = 64, TN = 64, RM = 4, RN = 4, TK = 16, f16 = false } = {}) {
  const WX = TN / RN, WY = TM / RM, threads = WX * WY;
  if (threads > 256 || TM % RM || TN % RN) throw new Error('bad matmul tile');
  const T = f16 ? 'f16' : 'f32';
  const loadsA = (TM * TK) / threads, loadsB = (TN * TK) / threads;
  if (!Number.isInteger(loadsA) || !Number.isInteger(loadsB)) throw new Error('tile loads do not divide');
  return `${f16 ? 'enable f16;\n' : ''}
struct Dims { M: u32, N: u32, K: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> A: array<${T}>;
@group(0) @binding(1) var<storage, read> B: array<${T}>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;
@group(0) @binding(3) var<uniform> dims: Dims;
var<workgroup> As: array<${T}, ${TK * TM}>;   // [k][m]
var<workgroup> Bs: array<${T}, ${TK * TN}>;   // [k][n]
@compute @workgroup_size(${WX}, ${WY})
fn main(@builtin(local_invocation_id) lid: vec3u, @builtin(workgroup_id) wid: vec3u) {
  let tx = lid.x; let ty = lid.y; let t = ty * ${WX}u + tx;
  let m0 = wid.y * ${TM}u; let n0 = wid.x * ${TN}u;
  var acc: array<f32, ${RM * RN}>;
  for (var k0 = 0u; k0 < dims.K; k0 += ${TK}u) {
    for (var i = 0u; i < ${loadsA}u; i++) {
      let e = t + i * ${threads}u; let mm = e / ${TK}u; let kk = e % ${TK}u;
      As[kk * ${TM}u + mm] = A[(m0 + mm) * dims.K + k0 + kk];
    }
    for (var i = 0u; i < ${loadsB}u; i++) {
      let e = t + i * ${threads}u; let nn = e / ${TK}u; let kk = e % ${TK}u;
      Bs[kk * ${TN}u + nn] = B[(n0 + nn) * dims.K + k0 + kk];
    }
    workgroupBarrier();
    for (var kk = 0u; kk < ${TK}u; kk++) {
      var a: array<f32, ${RM}>; var b: array<f32, ${RN}>;
      for (var r = 0u; r < ${RM}u; r++) { a[r] = f32(As[kk * ${TM}u + ty * ${RM}u + r]); }
      for (var c = 0u; c < ${RN}u; c++) { b[c] = f32(Bs[kk * ${TN}u + tx * ${RN}u + c]); }
      for (var r = 0u; r < ${RM}u; r++) { for (var c = 0u; c < ${RN}u; c++) { acc[r * ${RN}u + c] = fma(a[r], b[c], acc[r * ${RN}u + c]); } }
    }
    workgroupBarrier();
  }
  for (var r = 0u; r < ${RM}u; r++) { for (var c = 0u; c < ${RN}u; c++) {
    C[(m0 + ty * ${RM}u + r) * dims.N + n0 + tx * ${RN}u + c] = acc[r * ${RN}u + c];
  } }
}`;
}

// Q6_K: per 256-weight block, 210 bytes in ggml (ql[128] low nibbles, qh[64] high 2 bits, scales[16] int8, d f16).
// Weight j of a block, j = 128 h + 32 q + l (h half, q 0..3, l 0..31):
//   low  = ql[64 h + l + 32 (q & 1)] >> (4 (q >> 1)) & 15,  high = qh[32 h + l] >> (2 q) & 3
//   w    = d * scales[8 h + l / 16 + 2 q] * ((low | high << 4) - 32)
// A K-tile of 32 is one (h, q) run, so each thread dequantizes 8 consecutive l of one row from two words of each plane.
export function q6kMatmul({ TM = 64, TN = 64, RM = 4, RN = 4 } = {}) {
  const TK = 32, WX = TN / RN, WY = TM / RM, threads = WX * WY;
  const loadsA = (TM * TK) / threads, chunksB = (TN * TK) / 8 / threads;
  if (!Number.isInteger(loadsA) || !Number.isInteger(chunksB)) throw new Error('bad q6k tile');
  return `
struct Dims { M: u32, N: u32, K: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> Q: array<u32>;   // [N][K/256][52]
@group(0) @binding(2) var<storage, read> D: array<f32>;   // [N][K/256]
@group(0) @binding(3) var<storage, read_write> C: array<f32>;
@group(0) @binding(4) var<uniform> dims: Dims;
var<workgroup> As: array<f32, ${TK * TM}>;
var<workgroup> Bs: array<f32, ${TK * TN}>;
fn byte(w: u32, i: u32) -> u32 { return (w >> (8u * (i & 3u))) & 255u; }
@compute @workgroup_size(${WX}, ${WY})
fn main(@builtin(local_invocation_id) lid: vec3u, @builtin(workgroup_id) wid: vec3u) {
  let tx = lid.x; let ty = lid.y; let t = ty * ${WX}u + tx;
  let m0 = wid.y * ${TM}u; let n0 = wid.x * ${TN}u;
  let nb = dims.K / 256u;
  var acc: array<f32, ${RM * RN}>;
  for (var k0 = 0u; k0 < dims.K; k0 += ${TK}u) {
    for (var i = 0u; i < ${loadsA}u; i++) {
      let e = t + i * ${threads}u; let mm = e / ${TK}u; let kk = e % ${TK}u;
      As[kk * ${TM}u + mm] = A[(m0 + mm) * dims.K + k0 + kk];
    }
    let blk = k0 / 256u; let run = (k0 % 256u) / 32u; let h = run / 4u; let q = run % 4u;
    for (var i = 0u; i < ${chunksB}u; i++) {
      let e = t + i * ${threads}u; let nn = e / 4u; let l0 = (e % 4u) * 8u;
      let base = ((n0 + nn) * nb + blk) * 52u;
      let d = D[(n0 + nn) * nb + blk];
      let qlb = 64u * h + l0 + 32u * (q & 1u);          // byte offset in ql, multiple of 8
      let qhb = 32u * h + l0;                            // byte offset in qh
      let ql0 = Q[base + qlb / 4u]; let ql1 = Q[base + qlb / 4u + 1u];
      let qh0 = Q[base + 32u + qhb / 4u]; let qh1 = Q[base + 32u + qhb / 4u + 1u];
      let sb = 8u * h + l0 / 16u + 2u * q;               // the scale, the same for these 8
      let sw = Q[base + 48u + sb / 4u];
      let s = f32(i32(byte(sw, sb) << 24u) >> 24u) * d;
      for (var j = 0u; j < 8u; j++) {
        let lw = select(ql1, ql0, j < 4u); let hw = select(qh1, qh0, j < 4u);
        let lo = (byte(lw, j) >> (4u * (q >> 1u))) & 15u;
        let hi = (byte(hw, j) >> (2u * q)) & 3u;
        Bs[(l0 + j) * ${TN}u + nn] = s * f32(i32(lo | (hi << 4u)) - 32);
      }
    }
    workgroupBarrier();
    for (var kk = 0u; kk < ${TK}u; kk++) {
      var a: array<f32, ${RM}>; var b: array<f32, ${RN}>;
      for (var r = 0u; r < ${RM}u; r++) { a[r] = As[kk * ${TM}u + ty * ${RM}u + r]; }
      for (var c = 0u; c < ${RN}u; c++) { b[c] = Bs[kk * ${TN}u + tx * ${RN}u + c]; }
      for (var r = 0u; r < ${RM}u; r++) { for (var c = 0u; c < ${RN}u; c++) { acc[r * ${RN}u + c] = fma(a[r], b[c], acc[r * ${RN}u + c]); } }
    }
    workgroupBarrier();
  }
  for (var r = 0u; r < ${RM}u; r++) { for (var c = 0u; c < ${RN}u; c++) {
    C[(m0 + ty * ${RM}u + r) * dims.N + n0 + tx * ${RN}u + c] = acc[r * ${RN}u + c];
  } }
}`;
}

// Flash attention, one pass. Q, K, V, O: [H][S][128] f32. Workgroup (128 threads) = 16 queries of one head; thread
// (r = t / 8, p = t % 8) scores keys 4p..4p+3 of each 32-key tile and owns output dims 16p..16p+15 of query r.
// Workgroup memory: Q 8 KiB + K or V tile 16 KiB + scores 2 KiB = 26 KiB (needs maxComputeWorkgroupStorageSize >= 26624).
export function attention() {
  return `
struct Dims { S: u32, H: u32, scale: f32, pad: u32 }
@group(0) @binding(0) var<storage, read> Qg: array<vec4f>;
@group(0) @binding(1) var<storage, read> Kg: array<vec4f>;
@group(0) @binding(2) var<storage, read> Vg: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> Og: array<vec4f>;
@group(0) @binding(4) var<uniform> dims: Dims;
var<workgroup> Qs: array<vec4f, ${16 * 32}>;   // 16 queries x 32 vec4
var<workgroup> KV: array<vec4f, ${32 * 32}>;   // 32 keys x 32 vec4 (K, then V)
var<workgroup> Ss: array<f32, ${16 * 32}>;
@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wid: vec3u) {
  let head = wid.y; let q0 = wid.x * 16u;
  let r = t / 8u; let p = t % 8u;
  let hb = head * dims.S * 32u;                    // head base, in vec4
  for (var i = 0u; i < 4u; i++) { let e = t + i * 128u; Qs[e] = Qg[hb + (q0 + e / 32u) * 32u + e % 32u] * dims.scale; }
  var o: array<vec4f, 4>;
  var m = -1e30; var l = 0.0;
  for (var k0 = 0u; k0 < dims.S; k0 += 32u) {
    workgroupBarrier();
    for (var i = 0u; i < 8u; i++) { let e = t + i * 128u; KV[e] = Kg[hb + (k0 + e / 32u) * 32u + e % 32u]; }
    workgroupBarrier();
    var s = vec4f(0.0);
    for (var d = 0u; d < 32u; d++) {
      let qv = Qs[r * 32u + d];
      s.x += dot(qv, KV[(4u * p + 0u) * 32u + d]);
      s.y += dot(qv, KV[(4u * p + 1u) * 32u + d]);
      s.z += dot(qv, KV[(4u * p + 2u) * 32u + d]);
      s.w += dot(qv, KV[(4u * p + 3u) * 32u + d]);
    }
    Ss[r * 32u + 4u * p + 0u] = s.x; Ss[r * 32u + 4u * p + 1u] = s.y;
    Ss[r * 32u + 4u * p + 2u] = s.z; Ss[r * 32u + 4u * p + 3u] = s.w;
    workgroupBarrier();
    for (var i = 0u; i < 8u; i++) { let e = t + i * 128u; KV[e] = Vg[hb + (k0 + e / 32u) * 32u + e % 32u]; }
    var mx = m;
    for (var c = 0u; c < 32u; c++) { mx = max(mx, Ss[r * 32u + c]); }
    let corr = exp(m - mx);
    l *= corr;
    for (var j = 0u; j < 4u; j++) { o[j] *= corr; }
    m = mx;
    workgroupBarrier();
    for (var c = 0u; c < 32u; c++) {
      let pc = exp(Ss[r * 32u + c] - m);
      l += pc;
      for (var j = 0u; j < 4u; j++) { o[j] += pc * KV[c * 32u + 4u * p + j]; }
    }
  }
  for (var j = 0u; j < 4u; j++) { Og[hb + (q0 + r) * 32u + 4u * p + j] = o[j] / l; }
}`;
}

// Flash attention, register-tiled (f32, any GPU). O = softmax(scale Q K^T) V for every head, D = 128, keys masked past
// Sk and queries past Sq (cross-attention: Sk != Sq). Layouts by strides (in vec4 units), so the model's [token][head][d]
// and the fixture's [head][token][d] both work: element (token, head, d4) = token * Tok + head * Head + d4.
//   Workgroup: BQ queries of one head, 4 BQ threads. Thread (tr = t / 16, tc = t % 16) owns queries 4tr..4tr+3:
//   scores for keys tc + 16 j of each BK-key tile (K streamed through workgroup memory DC dims at a time, rows padded
//   one vec4 so the 16 lanes hit distinct banks), output dims (vec4) tc and tc + 16 (V streamed VC keys at a time).
//   Every workgroup-memory store is a whole vec4 owned by one lane (no two lanes write parts of one vector).
//   Online softmax in base 2 (scale includes log2 e); row maxima and sums meet through workgroup memory, so the kernel
//   needs no subgroups. Workgroup memory: Q BQ*512 B + K/V max(BK*(DC+4), VC*128)*4 B + P BQ*BK*4 B.
export function attentionTiledSmem({ BQ, BK, DC, VC }) {
  return BQ * 512 + Math.max(BK * (DC / 4 + 1), VC * 32) * 16 + BQ * BK * 4;
}
// The default attention kernel. Defaults: the fastest config on the RTX 3050 (1.98 TFLOPS at 18,000 tokens, 2026-12-08;
// 45 KB of workgroup memory: a 32 KB device takes { BQ: 32, BK: 64, DC: 16, VC: 8 }).
export function attentionTiled({ BQ = 64, BK = 32, DC = 16, VC = 8 } = {}) {
  const NT = 4 * BQ, RK = BK / 16, DC4 = DC / 4, KS = DC4 + 1;
  if (BK % 16 || 128 % DC || DC % 4 || BK % VC || VC % 4 || BQ % 4 || NT > 256) throw new Error('bad attention tile');
  return `
struct Dims { Sq: u32, Sk: u32, scale: f32, pad: u32, qTok: u32, qHead: u32, kTok: u32, kHead: u32, oTok: u32, oHead: u32, p1: u32, p2: u32 }
@group(0) @binding(0) var<storage, read> Qg: array<vec4f>;
@group(0) @binding(1) var<storage, read> Kg: array<vec4f>;
@group(0) @binding(2) var<storage, read> Vg: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> Og: array<vec4f>;
@group(0) @binding(4) var<uniform> dims: Dims;
const NEG = -3.0e38;
var<workgroup> Qs: array<vec4f, ${BQ * 32}>;                       // [query][d4], scaled
var<workgroup> KV: array<vec4f, ${Math.max(BK * KS, VC * 32)}>;      // K chunk [key][DC4 + 1] or V chunk [key][32]
var<workgroup> Ps: array<vec4f, ${(BQ * BK) / 4}>;                  // P [key][tr] (queries 4tr..4tr+3), or row partials [tc][tr]
@compute @workgroup_size(${NT})
fn main(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wid: vec3u) {
  let head = wid.y; let q0 = wid.x * ${BQ}u;
  let tr = t / 16u; let tc = t % 16u;
  let qb = head * dims.qHead; let kb = head * dims.kHead; let ob = head * dims.oHead;
  for (var e = t; e < ${BQ * 32}u; e += ${NT}u) {
    let q = q0 + e / 32u;
    Qs[e] = select(vec4f(0.0), Qg[qb + min(q, dims.Sq - 1u) * dims.qTok + e % 32u] * dims.scale, q < dims.Sq);
  }
  var o: array<vec4f, 8>;                                            // o[2 i + h]: query 4tr+i, d4 tc + 16 h
  var m = vec4f(NEG); var l = vec4f(0.0);                            // per query 4tr+i: running max, partial sum
  for (var k0 = 0u; k0 < dims.Sk; k0 += ${BK}u) {
    var s = array<vec4f, ${RK}>();                                    // s[j][i]: query 4tr+i, key k0 + tc + 16 j
                                                                     // (explicit initializer: without one, SwiftShader
                                                                     // kept last tile's scores, 2026-12-08)
    for (var d0 = 0u; d0 < 32u; d0 += ${DC4}u) {
      workgroupBarrier();
      for (var e = t; e < ${BK * DC4}u; e += ${NT}u) {
        let kk = e / ${DC4}u;
        KV[kk * ${KS}u + e % ${DC4}u] = Kg[kb + min(k0 + kk, dims.Sk - 1u) * dims.kTok + d0 + e % ${DC4}u];
      }
      workgroupBarrier();
      for (var dd = 0u; dd < ${DC4}u; dd++) {
        let qa = Qs[(4u * tr) * 32u + d0 + dd]; let qb1 = Qs[(4u * tr + 1u) * 32u + d0 + dd];
        let qc = Qs[(4u * tr + 2u) * 32u + d0 + dd]; let qd = Qs[(4u * tr + 3u) * 32u + d0 + dd];
        for (var j = 0u; j < ${RK}u; j++) {
          let kv = KV[(tc + 16u * j) * ${KS}u + dd];
          s[j] += vec4f(dot(qa, kv), dot(qb1, kv), dot(qc, kv), dot(qd, kv));
        }
      }
    }
    var mx = vec4f(NEG);
    for (var j = 0u; j < ${RK}u; j++) {
      if (k0 + tc + 16u * j >= dims.Sk) { s[j] = vec4f(NEG); }
      mx = max(mx, s[j]);
    }
    Ps[tc * ${BQ / 4}u + tr] = mx;                                     // partial maxima, [tc][tr]
    workgroupBarrier();
    for (var c = 0u; c < 16u; c++) { mx = max(mx, Ps[c * ${BQ / 4}u + tr]); }
    workgroupBarrier();
    let mn = max(m, mx); let corr = exp2(m - mn); m = mn;
    l *= corr;
    for (var i = 0u; i < 4u; i++) { o[2u * i] *= corr[i]; o[2u * i + 1u] *= corr[i]; }
    for (var j = 0u; j < ${RK}u; j++) {                              // (whole vec4 stores: no two lanes share one)
      let p = exp2(s[j] - m); l += p;
      Ps[(tc + 16u * j) * ${BQ / 4}u + tr] = p;
    }
    for (var v0 = 0u; v0 < ${BK}u; v0 += ${VC}u) {
      workgroupBarrier();
      for (var e = t; e < ${VC * 32}u; e += ${NT}u) { KV[e] = Vg[kb + min(k0 + v0 + e / 32u, dims.Sk - 1u) * dims.kTok + e % 32u]; }
      workgroupBarrier();
      for (var kk = 0u; kk < ${VC}u; kk++) {
        let p = Ps[(v0 + kk) * ${BQ / 4}u + tr];
        let va = KV[kk * 32u + tc]; let vb = KV[kk * 32u + tc + 16u];
        o[0] += p.x * va; o[1] += p.x * vb; o[2] += p.y * va; o[3] += p.y * vb;
        o[4] += p.z * va; o[5] += p.z * vb; o[6] += p.w * va; o[7] += p.w * vb;
      }
    }
  }
  workgroupBarrier();
  Ps[tc * ${BQ / 4}u + tr] = l;                                       // partial sums, [tc][tr]
  workgroupBarrier();
  l = vec4f(0.0);
  for (var c = 0u; c < 16u; c++) { l += Ps[c * ${BQ / 4}u + tr]; }
  for (var i = 0u; i < 4u; i++) {
    let q = q0 + 4u * tr + i;
    if (q < dims.Sq) {
      Og[ob + q * dims.oTok + tc] = o[2u * i] / l[i];
      Og[ob + q * dims.oTok + tc + 16u] = o[2u * i + 1u] / l[i];
    }
  }
}`;
}

// Flash attention on the tensor cores through chromium-experimental-subgroup-matrix (needs shader-f16 and subgroups of
// 32). Q, K, V f16; S and the output accumulate in f32. A subgroup owns M query rows; SG subgroups share each K and V
// tile (BK keys) staged in workgroup memory. Subgroup matrices have an opaque register layout, so a running maximum
// cannot rescale the output rows in place: the kernel makes two passes over the keys instead. Pass 1 finds each row's
// maximum score; pass 2 recomputes S, writes P = exp2(S - max) as f16 and accumulates P V straight into the result
// matrices, with no rescaling. That is 3 matrix products for 2 useful ones, all on the tensor cores.
// cfg: a configuration from adapter.info.subgroupMatrixConfigs (f16 in, f32 out): M, N, K; SG subgroups. WGSL as in
// the gpuweb proposal (proposals/subgroup-matrix.md): majorness a template argument, offset and stride in elements,
// both subgroup-uniform (SG > 1 takes the subgroup from @builtin(subgroup_id)).
// Workgroup memory: K/V (and Q staging) max(BQ, BK)*136*2 B + S BQ*BK*4 B + P BQ*(BK+8)*2 B.
export function attentionSgmSmem({ M, SG = 4, BK = 64 }) {
  const BQ = SG * M;
  return Math.max(BQ, BK) * 136 * 2 + BQ * BK * 4 + BQ * (BK + 8) * 2;
}
export function attentionSgm({ M, N, K, SG = 4, BK = 64 }) {
  const BQ = SG * M, NT = SG * 32, LPR = 32 / M, KS = 136, PS = BK + 8, KK = K;
  if (BK % N || BK % KK || 128 % KK || 128 % N || 128 % BK || 32 % M || LPR < 1) throw new Error('bad subgroup-matrix tile');
  const L = `subgroup_matrix_left<f16, ${KK}, ${M}>`, R = `subgroup_matrix_right<f16, ${N}, ${KK}>`, Res = `subgroup_matrix_result<f32, ${N}, ${M}>`;
  const sgExpr = SG > 1 ? 'sgid' : '0u';
  const lines = (n, f) => Array.from({ length: n }, (_, i) => f(i)).join('\n');
  // S for this subgroup's M rows x BK keys -> Ss (row-major, stride BK)
  const scores = lines(BK / N, (n) => `    { var acc = ${Res}();
${lines(128 / KK, (c) => `      acc = subgroupMatrixMultiplyAccumulate(ql${c}, subgroupMatrixLoad<${R}, col_major>(&KV, ${n * N}u * ${KS}u + ${c * KK}u, ${KS}u), acc);`)}
      subgroupMatrixStore<row_major>(&Ss, sg * ${M}u * ${BK}u + ${n * N}u, acc, ${BK}u); }`);
  const stage = (src) => `    for (var e = t; e < ${BK * 32}u; e += ${NT}u) {
      let kk = e / 32u; let d = (e % 32u) * 4u;
      let v = ${src}[kb + min(k0 + kk, dims.Sk - 1u) * dims.kTok + e % 32u];
      KV[kk * ${KS}u + d] = v.x; KV[kk * ${KS}u + d + 1u] = v.y; KV[kk * ${KS}u + d + 2u] = v.z; KV[kk * ${KS}u + d + 3u] = v.w;
    }`;
  const reduce = (x, op) => lines(Math.log2(LPR), (i) => `  ${x} = ${op(x, `subgroupShuffleXor(${x}, ${1 << i}u)`)};`);
  return `enable f16;
enable subgroups;
enable chromium_experimental_subgroup_matrix;
struct Dims { Sq: u32, Sk: u32, scale: f32, pad: u32, qTok: u32, qHead: u32, kTok: u32, kHead: u32, oTok: u32, oHead: u32, p1: u32, p2: u32 }
@group(0) @binding(0) var<storage, read> Qg: array<vec4<f16>>;
@group(0) @binding(1) var<storage, read> Kg: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> Vg: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read_write> Og: array<f32>;
@group(0) @binding(4) var<uniform> dims: Dims;
var<workgroup> KV: array<f16, ${Math.max(BQ, BK) * KS}>;   // Q staging, then the K or V tile [key][d], row stride ${KS}
var<workgroup> Ss: array<f32, ${BQ * BK}>;                // S [query][key]; at the end the output in BK-wide slices
var<workgroup> Ps: array<f16, ${BQ * PS}>;                // P [query][key], row stride ${PS}
@compute @workgroup_size(${NT})
fn main(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wid: vec3u,
        ${SG > 1 ? '@builtin(subgroup_id) sgid: u32, ' : ''}@builtin(subgroup_invocation_id) lane: u32) {
  let sg = ${sgExpr};
  let head = wid.y; let q0 = wid.x * ${BQ}u;
  let qb = head * dims.qHead; let kb = head * dims.kHead;
  let row = sg * ${M}u + lane / ${LPR}u; let part = lane % ${LPR}u;   // this lane's row of S and P, and its share of the keys
  for (var e = t; e < ${BQ * 32}u; e += ${NT}u) {
    let r = e / 32u; let d = (e % 32u) * 4u; let q = q0 + r;
    let v = select(vec4<f16>(0.0h), Qg[qb + min(q, dims.Sq - 1u) * dims.qTok + e % 32u], q < dims.Sq);
    KV[r * ${KS}u + d] = v.x; KV[r * ${KS}u + d + 1u] = v.y; KV[r * ${KS}u + d + 2u] = v.z; KV[r * ${KS}u + d + 3u] = v.w;
  }
  workgroupBarrier();
${lines(128 / KK, (c) => `  let ql${c} = subgroupMatrixLoad<${L}, row_major>(&KV, sg * ${M}u * ${KS}u + ${c * KK}u, ${KS}u);`)}
  var mrow = -3.0e38;
  for (var k0 = 0u; k0 < dims.Sk; k0 += ${BK}u) {                  // pass 1: row maxima
    workgroupBarrier();
${stage('Kg')}
    workgroupBarrier();
${scores}
    workgroupBarrier();
    for (var c = part; c < ${BK}u; c += ${LPR}u) { if (k0 + c < dims.Sk) { mrow = max(mrow, Ss[row * ${BK}u + c]); } }
  }
${reduce('mrow', (a, b) => `max(${a}, ${b})`)}
  let ms = mrow * dims.scale;
${lines(128 / N, (n) => `  var o${n} = ${Res}();`)}
  var lsum = 0.0;
  for (var k0 = 0u; k0 < dims.Sk; k0 += ${BK}u) {                  // pass 2: P = exp2(S - max), O += P V
    workgroupBarrier();
${stage('Kg')}
    workgroupBarrier();
${scores}
    workgroupBarrier();
    for (var c = part; c < ${BK}u; c += ${LPR}u) {
      let p = select(0.0h, f16(exp2(Ss[row * ${BK}u + c] * dims.scale - ms)), k0 + c < dims.Sk);
      Ps[row * ${PS}u + c] = p; lsum += f32(p);
    }
    workgroupBarrier();
${stage('Vg')}
    workgroupBarrier();
${lines(BK / KK, (c) => `    { let pl = subgroupMatrixLoad<${L}, row_major>(&Ps, sg * ${M}u * ${PS}u + ${c * KK}u, ${PS}u);
${lines(128 / N, (n) => `      o${n} = subgroupMatrixMultiplyAccumulate(pl, subgroupMatrixLoad<${R}, row_major>(&KV, ${c * KK}u * ${KS}u + ${n * N}u, ${KS}u), o${n});`)}
    }`)}
  }
${reduce('lsum', (a, b) => `${a} + ${b}`)}
  let q = q0 + row;
${lines(128 / BK, (h) => `  workgroupBarrier();
${lines(BK / N, (n) => `  subgroupMatrixStore<row_major>(&Ss, sg * ${M}u * ${BK}u + ${n * N}u, o${h * (BK / N) + n}, ${BK}u);`)}
  workgroupBarrier();
  if (q < dims.Sq) { for (var c = part; c < ${BK}u; c += ${LPR}u) { Og[(q * dims.oTok + head * dims.oHead) * 4u + ${h * BK}u + c] = Ss[row * ${BK}u + c] / lsum; } }`)}
}`;
}

// Q6_K matmul on the tensor cores (subgroup matrices, f16 in, f32 out): C = A . B^T as q6kMatmul, A rounded to f16
// and B dequantized to f16 as each 32-wide K step is staged in workgroup memory. SG = 4: a 2 x 2 grid of subgroups,
// each (TM/2) x (TN/2) of the tile; SG = 1: one subgroup, the whole tile. M, N multiples of TM, TN; K of 256.
export function q6kMatmulSgm({ M: MM, N: NN, K: KK, SG = 4, TM = 64, TN = 128 }) {
  const NT = SG * 32, SR = SG === 4 ? TM / 2 : TM, SC = SG === 4 ? TN / 2 : TN, RI = SR / MM, RJ = SC / NN, S = 40;
  if (32 % KK || SR % MM || SC % NN || (SG !== 1 && SG !== 4)) throw new Error('bad subgroup-matrix matmul tile');
  const L = `subgroup_matrix_left<f16, ${KK}, ${MM}>`, R = `subgroup_matrix_right<f16, ${NN}, ${KK}>`, Res = `subgroup_matrix_result<f32, ${NN}, ${MM}>`;
  const ij = (f) => Array.from({ length: RI * RJ }, (_, x) => f(Math.floor(x / RJ), x % RJ)).join('\n');
  return `enable f16;
enable subgroups;
enable chromium_experimental_subgroup_matrix;
struct Dims { M: u32, N: u32, K: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> A: array<vec4f>;
@group(0) @binding(1) var<storage, read> Q: array<u32>;   // [N][K/256][52]
@group(0) @binding(2) var<storage, read> D: array<f32>;   // [N][K/256]
@group(0) @binding(3) var<storage, read_write> C: array<f32>;
@group(0) @binding(4) var<uniform> dims: Dims;
var<workgroup> As: array<f16, ${TM * S}>;   // [m][k], row stride ${S}
var<workgroup> Bs: array<f16, ${TN * S}>;   // [n][k], row stride ${S} (B^T column-major)
fn byte(w: u32, i: u32) -> u32 { return (w >> (8u * (i & 3u))) & 255u; }
@compute @workgroup_size(${NT})
fn main(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wid: vec3u${SG > 1 ? ', @builtin(subgroup_id) sg: u32' : ''}) {
  let m0 = wid.y * ${TM}u; let n0 = wid.x * ${TN}u; let nb = dims.K / 256u;
  let r0 = ${SG > 1 ? `(sg / 2u) * ${SR}u` : '0u'}; let c0 = ${SG > 1 ? `(sg % 2u) * ${SC}u` : '0u'};
${ij((i, j) => `  var acc${i}_${j} = ${Res}();`)}
  for (var k0 = 0u; k0 < dims.K; k0 += 32u) {
    for (var e = t; e < ${TM * 8}u; e += ${NT}u) {
      let mm = e / 8u; let kq = (e % 8u) * 4u; let v = A[((m0 + mm) * dims.K + k0 + kq) / 4u];
      As[mm * ${S}u + kq] = f16(v.x); As[mm * ${S}u + kq + 1u] = f16(v.y); As[mm * ${S}u + kq + 2u] = f16(v.z); As[mm * ${S}u + kq + 3u] = f16(v.w);
    }
    let blk = k0 / 256u; let run = (k0 % 256u) / 32u; let h = run / 4u; let q = run % 4u;
    for (var e = t; e < ${TN * 4}u; e += ${NT}u) {
      let nn = e / 4u; let l0 = (e % 4u) * 8u;
      let base = ((n0 + nn) * nb + blk) * 52u;
      let d = D[(n0 + nn) * nb + blk];
      let qlb = 64u * h + l0 + 32u * (q & 1u); let qhb = 32u * h + l0;
      let ql0 = Q[base + qlb / 4u]; let ql1 = Q[base + qlb / 4u + 1u];
      let qh0 = Q[base + 32u + qhb / 4u]; let qh1 = Q[base + 32u + qhb / 4u + 1u];
      let sb = 8u * h + l0 / 16u + 2u * q;
      let s = f32(i32(byte(Q[base + 48u + sb / 4u], sb) << 24u) >> 24u) * d;
      for (var j = 0u; j < 8u; j++) {
        let lw = select(ql1, ql0, j < 4u); let hw = select(qh1, qh0, j < 4u);
        let lo = (byte(lw, j) >> (4u * (q >> 1u))) & 15u; let hi = (byte(hw, j) >> (2u * q)) & 3u;
        Bs[nn * ${S}u + l0 + j] = f16(s * f32(i32(lo | (hi << 4u)) - 32));
      }
    }
    workgroupBarrier();
${Array.from({ length: 32 / KK }, (_, kk) => `    {
${Array.from({ length: RI }, (_, i) => `      let a${i} = subgroupMatrixLoad<${L}, row_major>(&As, (r0 + ${i * MM}u) * ${S}u + ${kk * KK}u, ${S}u);`).join('\n')}
${Array.from({ length: RJ }, (_, j) => `      let b${j} = subgroupMatrixLoad<${R}, col_major>(&Bs, (c0 + ${j * NN}u) * ${S}u + ${kk * KK}u, ${S}u);`).join('\n')}
${ij((i, j) => `      acc${i}_${j} = subgroupMatrixMultiplyAccumulate(a${i}, b${j}, acc${i}_${j});`)}
    }`).join('\n')}
    workgroupBarrier();
  }
${ij((i, j) => `  subgroupMatrixStore<row_major>(&C, (m0 + r0 + ${i * MM}u) * dims.N + n0 + c0 + ${j * NN}u, acc${i}_${j}, dims.N);`)}
}`;
}

// ---- the element-wise and row-wise steps of a Wan block (f32), for the block profile. Rows of C = 4 C4 floats.
// Row kernels: one workgroup of 256 a row (row = wid.x + wid.y * nw.x), dispatched as rows2d(rows).
const rowHead = (bindings) => `struct P { rows: u32, C4: u32, eps: f32, pad: u32 }
${bindings}
var<workgroup> red: array<f32, 256>;
fn total(t: u32, v: f32) -> f32 {
  red[t] = v; workgroupBarrier();
  for (var k = 128u; k > 0u; k >>= 1u) { if (t < k) { red[t] += red[t + k]; } workgroupBarrier(); }
  let s = red[0]; workgroupBarrier();
  return s;
}`;
// Y = LayerNorm(X) * A + B per row (no affine inside; A, B per channel: 1 + scale and shift for the modulated norms,
// weight and bias for the cross-attention norm). Two passes for the variance.
export const layerNorm = `${rowHead(`@group(0) @binding(0) var<storage, read> X: array<vec4f>;
@group(0) @binding(1) var<storage, read> A: array<vec4f>;
@group(0) @binding(2) var<storage, read> B: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> Y: array<vec4f>;
@group(0) @binding(4) var<uniform> p: P;`)}
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let r = wid.x + wid.y * nw.x;
  if (r >= p.rows) { return; }
  let base = r * p.C4; let n = f32(p.C4 * 4u);
  var s = 0.0;
  for (var i = t; i < p.C4; i += 256u) { let v = X[base + i]; s += v.x + v.y + v.z + v.w; }
  let mean = total(t, s) / n;
  var q = 0.0;
  for (var i = t; i < p.C4; i += 256u) { let v = X[base + i] - mean; q += dot(v, v); }
  let inv = inverseSqrt(total(t, q) / n + p.eps);
  for (var i = t; i < p.C4; i += 256u) { Y[base + i] = (X[base + i] - mean) * inv * A[i] + B[i]; }
}`;
// Y = X / sqrt(mean(X^2) + eps) * W per row (the q and k norms over the full width)
export const rmsNorm = `${rowHead(`@group(0) @binding(0) var<storage, read> X: array<vec4f>;
@group(0) @binding(1) var<storage, read> W: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> Y: array<vec4f>;
@group(0) @binding(3) var<uniform> p: P;`)}
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let r = wid.x + wid.y * nw.x;
  if (r >= p.rows) { return; }
  let base = r * p.C4;
  var q = 0.0;
  for (var i = t; i < p.C4; i += 256u) { let v = X[base + i]; q += dot(v, v); }
  let inv = inverseSqrt(total(t, q) / f32(p.C4 * 4u) + p.eps);
  for (var i = t; i < p.C4; i += 256u) { Y[base + i] = X[base + i] * inv * W[i]; }
}`;
// RoPE in place on X [token][head][128] (vec4 = two pairs): pair j of each head turns by its angle for that token,
// CS[token][j] = (cos, sin), 64 pairs a head (Wan's 3D RoPE: the angle table carries the frame, row and column parts).
export const rope = `
struct P { n4: u32, H: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<storage, read_write> X: array<vec4f>;
@group(0) @binding(1) var<storage, read> CS: array<vec4f>;   // [token][32]: (cos, sin) of pairs 2i and 2i + 1
@group(0) @binding(2) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let i = g.x + g.y * nw.x * 256u;
  if (i >= p.n4) { return; }
  let token = i / (p.H * 32u); let c = CS[token * 32u + i % 32u]; let x = X[i];
  X[i] = vec4f(x.x * c.x - x.y * c.y, x.x * c.y + x.y * c.x, x.z * c.z - x.w * c.w, x.z * c.w + x.w * c.z);
}`;
// GELU (tanh form, as Wan's feed-forward) in place
export const gelu = `
struct P { n4: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<storage, read_write> X: array<vec4f>;
@group(0) @binding(1) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let i = g.x + g.y * nw.x * 256u;
  if (i >= p.n4) { return; }
  let x = X[i];
  X[i] = 0.5 * x * (1.0 + tanh(clamp(0.7978845608 * (x + 0.044715 * x * x * x), vec4f(-15.0), vec4f(15.0))));
}`;
// X += Y * G (G per channel: the block's gates; ones for the plain residual)
export const residual = `
struct P { n4: u32, C4: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<storage, read_write> X: array<vec4f>;
@group(0) @binding(1) var<storage, read> Y: array<vec4f>;
@group(0) @binding(2) var<storage, read> G: array<vec4f>;
@group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let i = g.x + g.y * nw.x * 256u;
  if (i >= p.n4) { return; }
  X[i] += Y[i] * G[i % p.C4];
}`;

export const copy = `
@group(0) @binding(0) var<storage, read> X: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> Y: array<vec4f>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let i = g.x + g.y * nw.x * 256u;
  if (i < arrayLength(&X)) { Y[i] = X[i] * 1.0001; }
}`;

// Pseudo-random values in [-0.5, 0.5) from the index (no upload needed for the timing runs); u32 for Q6_K planes.
export function fill(type) {
  const store = type === 'u32' ? 'h' : type === 'f16' ? 'f16(f32(h) / 4294967296.0 - 0.5)' : 'f32(h) / 4294967296.0 - 0.5';
  const elem = type === 'u32' ? 'u32' : type;
  return `${type === 'f16' ? 'enable f16;\n' : ''}
struct P { n: u32, seed: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<storage, read_write> X: array<${elem}>;
@group(0) @binding(1) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let i = g.x + g.y * nw.x * 256u;
  if (i >= p.n) { return; }
  var h = i * 747796405u + p.seed * 2891336453u + 1u;
  h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
  h = (h >> 22u) ^ h;
  X[i] = ${store};
}`;
}
