// Phase 0 capability probe and kernel spike. Runs in the page; the harness (tools/probe_run.py) reads
// window.__probe.state ('running' | 'done' | 'error') and window.__probe.result.
//
// URL parameters:
//   mode   info     adapter, features and limits only (to find which browser flags reach which adapter)
//          check    the above, plus every kernel against the harness's fixtures (small sizes; SwiftShader is fine)
//          full     check, plus timing at full size, the allocation probe, upload and OPFS speed
//   cap    the allocation probe's ceiling in GB (default 5); it allocates 256 MB buffers up to this, then frees them
//   opfs   MB written and read back through OPFS (default 512; 0 skips)
//   small  1: timing at small sizes (a dry run of the full path on SwiftShader)
//   warm   seconds of sustained matmul before the timings (default 0); its rate is logged every 5 s
import * as K from './kernels.js';

const P = new URLSearchParams(location.search);
const MODE = P.get('mode') || 'check';
const CAP_GB = Number(P.get('cap') || 5);
const OPFS_MB = Number(P.get('opfs') ?? 512);
const SMALL = P.get('small') === '1'; // dry run of the full path at small sizes (SwiftShader)
const WARM_S = Number(P.get('warm') || 0); // seconds of sustained matmul before timing, so the card reaches its steady (hot) clock
const probe = (window.__probe = { state: 'running', log: [], result: null });
const log = (m) => { probe.log.push(`${(performance.now() / 1000).toFixed(1)}s ${m}`); };

const b64 = (buf) => {
  const u = new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  let s = '';
  for (let i = 0; i < u.length; i += 0x8000) s += String.fromCharCode.apply(null, u.subarray(i, i + 0x8000));
  return btoa(s);
};

async function adapterInfo() {
  if (!navigator.gpu) return { webgpu: false };
  let adapter = null, attempts = 0;
  const t0 = performance.now();
  for (; attempts < 4 && !adapter; attempts++) { // (null can mean the GPU process is still starting: ask again)
    if (attempts) await new Promise((r) => setTimeout(r, 3000));
    adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  }
  const asked = { attempts, ms: Math.round(performance.now() - t0) };
  if (!adapter) return { webgpu: true, adapter: null, asked };
  const i = adapter.info || {};
  const limits = {};
  for (const k in adapter.limits) limits[k] = adapter.limits[k];
  return {
    webgpu: true, adapter, asked,
    info: { vendor: i.vendor, architecture: i.architecture, device: i.device, description: i.description,
            isFallbackAdapter: i.isFallbackAdapter, subgroupMinSize: i.subgroupMinSize, subgroupMaxSize: i.subgroupMaxSize,
            // (Chrome 156 names it subgroupMatrixConfigs; the explainer's longer name is read too, should it change)
            subgroupMatrix: (() => { const cs = i.subgroupMatrixConfigs || i.subgroupMatrixConfigurations; return cs ? [...cs].map((c) => ({
              componentType: c.componentType, resultComponentType: c.resultComponentType, M: c.M, N: c.N, K: c.K,
              minSubgroupSize: c.minSubgroupSize, maxSubgroupSize: c.maxSubgroupSize })) : null; })() },
    features: [...adapter.features].sort(), limits,
    wgsl: navigator.gpu.wgslLanguageFeatures ? [...navigator.gpu.wgslLanguageFeatures].sort() : [],
  };
}

async function openDevice(adapter) {
  const want = ['shader-f16', 'subgroups', 'timestamp-query', 'chromium-experimental-subgroup-matrix'].filter((f) => adapter.features.has(f));
  const L = adapter.limits;
  const requiredLimits = {
    maxBufferSize: L.maxBufferSize, maxStorageBufferBindingSize: L.maxStorageBufferBindingSize,
    maxComputeWorkgroupStorageSize: L.maxComputeWorkgroupStorageSize,
    maxComputeInvocationsPerWorkgroup: L.maxComputeInvocationsPerWorkgroup,
    maxComputeWorkgroupSizeX: L.maxComputeWorkgroupSizeX, maxComputeWorkgroupSizeY: L.maxComputeWorkgroupSizeY,
    maxStorageBuffersPerShaderStage: L.maxStorageBuffersPerShaderStage,
  };
  const device = await adapter.requestDevice({ requiredFeatures: want, requiredLimits });
  device.lost.then((e) => log(`device lost: ${e.reason} ${e.message}`));
  device.addEventListener('uncapturederror', (e) => log(`uncaptured: ${e.error.message}`));
  return device;
}

// ------------------------------------------------------------------ helpers

function buf(device, bytes, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC) {
  return device.createBuffer({ size: Math.ceil(bytes / 16) * 16, usage });
}
function upload(device, data) {
  const b = buf(device, data.byteLength);
  device.queue.writeBuffer(b, 0, data);
  return b;
}
function uniform(device, words) {
  const b = device.createBuffer({ size: Math.max(16, Math.ceil(words.byteLength / 16) * 16), usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(b, 0, words);
  return b;
}
async function readback(device, src, bytes) {
  const r = device.createBuffer({ size: Math.ceil(bytes / 16) * 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const e = device.createCommandEncoder();
  e.copyBufferToBuffer(src, 0, r, 0, r.size);
  device.queue.submit([e.finish()]);
  await r.mapAsync(GPUMapMode.READ);
  const out = new Float32Array(r.getMappedRange().slice(0, bytes));
  r.unmap(); r.destroy();
  return out;
}
const pipelines = new Map();
async function pipeline(device, code) {
  if (!pipelines.has(code)) {
    const module = device.createShaderModule({ code });
    const info = await module.getCompilationInfo();
    const errs = info.messages.filter((m) => m.type === 'error');
    if (errs.length) throw new Error(errs.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join('; '));
    pipelines.set(code, await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } }));
  }
  return pipelines.get(code);
}
// buffers: GPUBuffer or { buffer, offset } (a binding that starts part-way, e.g. at a head or a block of rows)
function dispatch(device, pipe, buffers, x, y = 1, encoder = null) {
  const bind = device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: buffers.map((b, i) => ({ binding: i, resource: b.buffer ? b : { buffer: b } })) });
  const e = encoder || device.createCommandEncoder();
  const pass = e.beginComputePass();
  pass.setPipeline(pipe); pass.setBindGroup(0, bind); pass.dispatchWorkgroups(x, y); pass.end();
  if (!encoder) device.queue.submit([e.finish()]);
}
async function fillRandom(device, b, count, type, seed) {
  const pipe = await pipeline(device, K.fill(type));
  const groups = Math.ceil(count / 256), x = Math.min(groups, 65535), y = Math.ceil(groups / x);
  dispatch(device, pipe, [b, uniform(device, new Uint32Array([count, seed, 0, 0]))], x, y);
}
// time `run(encoder)` (one dispatch per call): warm-up, then repeats until at least `minMs`; -> ms per run
// (`span`: the wall-clock window of the last timing, epoch ms, so the harness can match the card's temperature and clock)
let span = null;
async function time(device, run, minMs = 400, maxRuns = 50, warm = 2, minRuns = 3) {
  for (let i = 0; i < warm; i++) { const e = device.createCommandEncoder(); run(e); device.queue.submit([e.finish()]); }
  await device.queue.onSubmittedWorkDone();
  let n = 0; const t0 = performance.now(), w0 = Date.now();
  while (n < maxRuns && (n < minRuns || performance.now() - t0 < minMs)) {
    const e = device.createCommandEncoder(); run(e); device.queue.submit([e.finish()]); n++;
    await device.queue.onSubmittedWorkDone();
  }
  span = [w0, Date.now()];
  return (performance.now() - t0) / n;
}
const toHalf = (() => { // float32 -> float16 bits, round to nearest even
  const f = new Float32Array(1), u = new Uint32Array(f.buffer);
  return (x) => {
    f[0] = x; const b = u[0], s = (b >>> 16) & 0x8000, e = ((b >>> 23) & 0xff) - 112, m = b & 0x7fffff;
    if (e <= 0) { if (e < -10) return s; const mm = (m | 0x800000) >>> (1 - e); return s | ((mm + 0xfff + ((mm >>> 13) & 1)) >>> 13); }
    if (e >= 31) return s | 0x7c00;
    const r = (e << 10) | (m >>> 13), rem = m & 0x1fff;
    return s | (r + (rem > 0x1000 || (rem === 0x1000 && (r & 1)) ? 1 : 0));
  };
})();
const fromHalf = (h) => {
  const s = h & 0x8000 ? -1 : 1, e = (h >>> 10) & 31, m = h & 1023;
  return e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
};

// ggml Q6_K blocks (210 bytes: ql 128, qh 64, scales 16, d f16) -> aligned planes: 52 u32 a block and one f32 d.
export function repackQ6K(bytes) {
  const nb = bytes.byteLength / 210;
  if (!Number.isInteger(nb)) throw new Error('not whole Q6_K blocks');
  const q = new Uint32Array(nb * 52), d = new Float32Array(nb);
  const q8 = new Uint8Array(q.buffer), dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let i = 0; i < nb; i++) {
    q8.set(new Uint8Array(bytes.buffer, bytes.byteOffset + i * 210, 208), i * 208);
    d[i] = fromHalf(dv.getUint16(i * 210 + 208, true));
  }
  return { q, d };
}

// ------------------------------------------------------------------ correctness against the harness's fixtures

const MATMUL_CONFIGS = [
  { TM: 64, TN: 64, RM: 4, RN: 4, TK: 16 }, { TM: 64, TN: 64, RM: 4, RN: 4, TK: 32 },
  { TM: 128, TN: 64, RM: 8, RN: 4, TK: 16 }, { TM: 128, TN: 128, RM: 8, RN: 8, TK: 16 },
];
const Q6K_CONFIGS = [{ TM: 64, TN: 64, RM: 4, RN: 4 }, { TM: 128, TN: 64, RM: 8, RN: 4 }, { TM: 128, TN: 128, RM: 8, RN: 8 }];
const ATTN_SMEM = 26624;
const ATTN_TILED = [
  { BQ: 32, BK: 64, DC: 16, VC: 8 }, { BQ: 32, BK: 64, DC: 32, VC: 16 }, { BQ: 32, BK: 128, DC: 16, VC: 8 },
  { BQ: 64, BK: 32, DC: 16, VC: 8 }, { BQ: 16, BK: 64, DC: 32, VC: 16 }, { BQ: 16, BK: 128, DC: 16, VC: 8 },
];
let INFO = {};
const fits = (device, smem, threads) => smem <= device.limits.maxComputeWorkgroupStorageSize && threads <= device.limits.maxComputeInvocationsPerWorkgroup;
// subgroup-matrix shapes usable here: f16 in, f32 out, subgroups of 32 (shader-f16 needs the Dawn toggle on NVIDIA)
function sgmConfigs(device) {
  const ok = ['chromium-experimental-subgroup-matrix', 'shader-f16', 'subgroups'].every((f) => device.features.has(f))
    && INFO.subgroupMinSize === 32 && INFO.subgroupMaxSize === 32;
  return ok ? (INFO.subgroupMatrix || []).filter((c) => c.componentType === 'f16' && c.resultComponentType === 'f32'
    && !(c.minSubgroupSize > 32) && !(c.maxSubgroupSize < 32)) : [];
}
// the Q6_K matmuls on subgroup matrices this device can run: [{cfg, code}] (tile 64 x 128, or 32 x 64 with SG 1)
function q6kSgmKernels(device) {
  const out = [];
  for (const c of sgmConfigs(device)) {
    for (const [SG, TM, TN] of [[4, 64, 128], [1, 32, 64]]) {
      const cfg = { M: c.M, N: c.N, K: c.K, SG, TM, TN };
      try { out.push({ cfg, code: K.q6kMatmulSgm(cfg) }); } catch (e) { /* a shape the generator does not take */ }
    }
  }
  return out;
}
// the attention kernels this device can run: [{kernel, cfg, f16, code, groups(Sq)}]
function attentionKernels(device) {
  const out = ATTN_TILED.filter((c) => fits(device, K.attentionTiledSmem(c), 4 * c.BQ))
    .map((cfg) => ({ kernel: 'tiled', cfg, f16: false, code: K.attentionTiled(cfg), groups: (Sq) => Math.ceil(Sq / cfg.BQ) }));
  for (const c of sgmConfigs(device)) {
    for (const SG of [4, 1]) {
      const cfg = { M: c.M, N: c.N, K: c.K, SG, BK: 64 };
      try {
        if (fits(device, K.attentionSgmSmem(cfg), 32 * SG)) out.push({ kernel: 'sgm', cfg, f16: true, code: K.attentionSgm(cfg), groups: (Sq) => Math.ceil(Sq / (SG * c.M)) });
      } catch (e) { /* a shape the generator does not take */ }
    }
  }
  return out;
}
// attention dimensions: Sq, Sk, scale (base 2), strides in vec4 units for [head][token][d] ('hsd') or [token][head][d]
function attnDims(Sq, Sk, H, layout) {
  const u = new ArrayBuffer(48), w = new Uint32Array(u);
  w[0] = Sq; w[1] = Sk; new Float32Array(u)[2] = Math.LOG2E / Math.sqrt(K.DH);
  const tok = layout === 'hsd' ? 32 : H * 32, hd = (S) => (layout === 'hsd' ? S * 32 : 32);
  w.set([tok, hd(Sq), tok, hd(Sk), tok, hd(Sq)], 4);
  return u;
}
const halves = (x) => new Uint16Array(Array.from(x, toHalf));
// dispatch sizes: one workgroup a row, or one thread a vec4 (both within the 65,535 a dimension limit)
const rows2d = (rows) => { const x = Math.min(rows, 65535); return [x, Math.ceil(rows / x)]; };
const grid = (n4) => rows2d(Math.ceil(n4 / 256));
const u32s = (...v) => new Uint32Array([...v, 0, 0, 0, 0].slice(0, Math.max(4, v.length)));
function rowParams(rows, C, eps = 1e-6) { const u = new ArrayBuffer(16); new Uint32Array(u).set([rows, C / 4]); new Float32Array(u)[2] = eps; return u; }

async function fixture(name) { const r = await fetch(`/fixtures/${name}`); if (!r.ok) throw new Error(`fixture ${name}: ${r.status}`); return r.arrayBuffer(); }

async function checks(device, f16) {
  const man = await (await fetch('/fixtures/manifest.json')).json();
  const out = { matmul: [], q6k: [], attention: null };
  { // f32 (and f16) matmul
    const { M, N, K: Kd } = man.matmul;
    const A = new Float32Array(await fixture('mm_a.bin')), B = new Float32Array(await fixture('mm_b.bin'));
    for (const type of f16 ? ['f32', 'f16'] : ['f32']) {
      const conv = (x) => (type === 'f16' ? new Uint16Array(Array.from(x, toHalf)) : x);
      const a = upload(device, conv(A)), b = upload(device, conv(B)), c = buf(device, M * N * 4);
      for (const cfg of MATMUL_CONFIGS) {
        const pipe = await pipeline(device, K.matmul({ ...cfg, f16: type === 'f16' }));
        dispatch(device, pipe, [a, b, c, uniform(device, new Uint32Array([M, N, Kd, 0]))], N / cfg.TN, M / cfg.TM);
        out.matmul.push({ type, cfg, out: b64(await readback(device, c, M * N * 4)) });
      }
    }
  }
  { // Q6_K
    const { M, N, K: Kd } = man.q6k;
    const A = new Float32Array(await fixture('q6k_a.bin'));
    const { q, d } = repackQ6K(new Uint8Array(await fixture('q6k_w.bin')));
    const a = upload(device, A), qb = upload(device, q), db = upload(device, d), c = buf(device, M * N * 4);
    for (const cfg of Q6K_CONFIGS) {
      const pipe = await pipeline(device, K.q6kMatmul(cfg));
      dispatch(device, pipe, [a, qb, db, c, uniform(device, new Uint32Array([M, N, Kd, 0]))], N / cfg.TN, M / cfg.TM);
      out.q6k.push({ cfg, out: b64(await readback(device, c, M * N * 4)) });
    }
    for (const k of q6kSgmKernels(device)) { // on the tensor cores: compared with numpy's product of the f16-rounded A and weights
      try {
        dispatch(device, await pipeline(device, k.code), [a, qb, db, c, uniform(device, new Uint32Array([M, N, Kd, 0]))], N / k.cfg.TN, M / k.cfg.TM);
        out.q6k.push({ cfg: k.cfg, sgm: true, out: b64(await readback(device, c, M * N * 4)) });
      } catch (e) {
        out.q6k.push({ cfg: k.cfg, sgm: true, error: String(e.message || e).slice(0, 2000) });
      }
    }
  }
  out.attention = [];
  const fixtures = [
    { name: 'attention', files: ['at_q.bin', 'at_k.bin', 'at_v.bin'], Sq: man.attention.S, Sk: man.attention.S, H: man.attention.H, layout: 'hsd' },
    { name: 'attention_x', files: ['ax_q.bin', 'ax_k.bin', 'ax_v.bin'], Sq: man.attention_x.Sq, Sk: man.attention_x.Sk, H: man.attention_x.H, layout: 'shd' },
  ];
  const kernels = attentionKernels(device);
  for (const f of fixtures) {
    const data = (await Promise.all(f.files.map(fixture))).map((x) => new Float32Array(x));
    const in32 = data.map((x) => upload(device, x)), in16 = kernels.some((k) => k.f16) ? data.map((x) => upload(device, halves(x))) : null;
    const o = buf(device, f.H * f.Sq * K.DH * 4), u = uniform(device, attnDims(f.Sq, f.Sk, f.H, f.layout));
    if (f.name === 'attention') { // the first-cut kernel, as measured in phase 0 ([head][token][d], S a multiple of 32)
      if (device.limits.maxComputeWorkgroupStorageSize >= ATTN_SMEM) {
        const u0 = new ArrayBuffer(16); new Uint32Array(u0, 0, 2).set([f.Sq, f.H]); new Float32Array(u0, 8, 1)[0] = 1 / Math.sqrt(K.DH);
        dispatch(device, await pipeline(device, K.attention()), [...in32, o, uniform(device, u0)], f.Sq / 16, f.H);
        out.attention.push({ kernel: 'flash_v0', fixture: f.name, out: b64(await readback(device, o, f.H * f.Sq * K.DH * 4)) });
      } else {
        out.attention.push({ kernel: 'flash_v0', fixture: f.name, skipped: `maxComputeWorkgroupStorageSize ${device.limits.maxComputeWorkgroupStorageSize} < ${ATTN_SMEM}` });
      }
    }
    for (const k of kernels) {
      try {
        dispatch(device, await pipeline(device, k.code), [...(k.f16 ? in16 : in32), o, u], k.groups(f.Sq), f.H);
        out.attention.push({ kernel: k.kernel, cfg: k.cfg, fixture: f.name, f16: k.f16, out: b64(await readback(device, o, f.H * f.Sq * K.DH * 4)) });
      } catch (e) {
        out.attention.push({ kernel: k.kernel, cfg: k.cfg, fixture: f.name, f16: k.f16, error: String(e.message || e).slice(0, 2000) });
      }
    }
    [...in32, ...(in16 || []), o].forEach((x) => x.destroy());
  }
  { // the block's row-wise and element-wise steps
    const e = man.ew;
    const ld = async (n) => upload(device, new Float32Array(await fixture(n)));
    const [X, A, B, W, G, Y, Rr, CS, GX] = await Promise.all(['ew_x.bin', 'ew_a.bin', 'ew_b.bin', 'ew_w.bin', 'ew_g.bin', 'ew_y.bin', 'ew_r.bin', 'ew_cs.bin', 'ew_gx.bin'].map(ld));
    const nX = e.rows * e.C, o = buf(device, nX * 4);
    out.ew = {};
    dispatch(device, await pipeline(device, K.layerNorm), [X, A, B, o, uniform(device, rowParams(e.rows, e.C))], ...rows2d(e.rows));
    out.ew.layernorm = b64(await readback(device, o, nX * 4));
    dispatch(device, await pipeline(device, K.rmsNorm), [X, W, o, uniform(device, rowParams(e.rows, e.C))], ...rows2d(e.rows));
    out.ew.rmsnorm = b64(await readback(device, o, nX * 4));
    const nR = e.rope_n * e.rope_H * K.DH;
    dispatch(device, await pipeline(device, K.rope), [Rr, CS, uniform(device, u32s(nR / 4, e.rope_H))], ...grid(nR / 4));
    out.ew.rope = b64(await readback(device, Rr, nR * 4));
    dispatch(device, await pipeline(device, K.gelu), [GX, uniform(device, u32s(e.gelu_n / 4))], ...grid(e.gelu_n / 4));
    out.ew.gelu = b64(await readback(device, GX, e.gelu_n * 4));
    dispatch(device, await pipeline(device, K.residual), [X, Y, G, uniform(device, u32s(nX / 4, e.C / 4))], ...grid(nX / 4));
    out.ew.residual = b64(await readback(device, X, nX * 4));
    [X, A, B, W, G, Y, Rr, CS, GX, o].forEach((x) => x.destroy());
  }
  return out;
}

// ------------------------------------------------------------------ timing at full size

async function bench(device, f16) {
  const r = { matmul: [], q6k: [], attention: null, copy: null, warm: [] };
  const [M, N, Kd] = SMALL ? [256, 512, 512] : [2048, 5120, 5120], macs = M * N * Kd;
  for (const type of f16 ? ['f32', 'f16'] : ['f32']) {
    const es = type === 'f16' ? 2 : 4;
    const a = buf(device, M * Kd * es), b = buf(device, N * Kd * es), c = buf(device, M * N * 4);
    await fillRandom(device, a, M * Kd, type, 1); await fillRandom(device, b, N * Kd, type, 2);
    if (type === 'f32' && WARM_S > 0) { // sustained load first; the rate every 5 s shows the card settling
      const cfg = MATMUL_CONFIGS[0], pipe = await pipeline(device, K.matmul(cfg)), u = uniform(device, new Uint32Array([M, N, Kd, 0]));
      const end = performance.now() + WARM_S * 1000;
      while (performance.now() < end) {
        const ms = await time(device, (e) => dispatch(device, pipe, [a, b, c, u], N / cfg.TN, M / cfg.TM, e), 5000, 1e9);
        r.warm.push({ at: span, tflops: +(2 * macs / ms / 1e9).toPrecision(4) });
      }
      log(`warm-up ${WARM_S} s: ${r.warm.map((w) => w.tflops).join(' ')} TFLOPS`);
    }
    for (const cfg of MODE === 'full' ? MATMUL_CONFIGS : [MATMUL_CONFIGS[3]]) { // (attention mode: the best tile, f32 against f16)
      const pipe = await pipeline(device, K.matmul({ ...cfg, f16: type === 'f16' }));
      const u = uniform(device, new Uint32Array([M, N, Kd, 0]));
      const ms = await time(device, (e) => dispatch(device, pipe, [a, b, c, u], N / cfg.TN, M / cfg.TM, e));
      r.matmul.push({ type, cfg, M, N, K: Kd, ms: +ms.toFixed(2), tflops: +(2 * macs / ms / 1e9).toPrecision(4), at: span });
      log(`matmul ${type} ${JSON.stringify(cfg)}: ${ms.toFixed(1)} ms, ${(2 * macs / ms / 1e9).toFixed(2)} TFLOPS`);
    }
    a.destroy(); b.destroy(); c.destroy();
  }
  if (MODE === 'full' || q6kSgmKernels(device).length) { // Q6_K weights, f32 activations (attention mode: on subgroup matrices against the best f32 tile)
    const nb = Kd / 256;
    const a = buf(device, M * Kd * 4), q = buf(device, N * nb * 52 * 4), d = buf(device, N * nb * 4), c = buf(device, M * N * 4);
    await fillRandom(device, a, M * Kd, 'f32', 3); await fillRandom(device, q, N * nb * 52, 'u32', 4); await fillRandom(device, d, N * nb, 'f32', 5);
    for (const k of q6kSgmKernels(device)) {
      try {
        const pipe = await pipeline(device, k.code), u = uniform(device, new Uint32Array([M, N, Kd, 0]));
        const ms = await time(device, (e) => dispatch(device, pipe, [a, q, d, c, u], N / k.cfg.TN, M / k.cfg.TM, e));
        r.q6k.push({ cfg: k.cfg, sgm: true, M, N, K: Kd, ms: +ms.toFixed(2), tflops: +(2 * macs / ms / 1e9).toPrecision(4), at: span });
        log(`q6k sgm ${JSON.stringify(k.cfg)}: ${ms.toFixed(1)} ms, ${(2 * macs / ms / 1e9).toFixed(2)} TFLOPS`);
      } catch (e) {
        r.q6k.push({ cfg: k.cfg, sgm: true, error: String(e.message || e).slice(0, 2000) });
      }
    }
    for (const cfg of MODE === 'full' ? Q6K_CONFIGS : [Q6K_CONFIGS[2]]) {
      const pipe = await pipeline(device, K.q6kMatmul(cfg));
      const u = uniform(device, new Uint32Array([M, N, Kd, 0]));
      const ms = await time(device, (e) => dispatch(device, pipe, [a, q, d, c, u], N / cfg.TN, M / cfg.TM, e));
      r.q6k.push({ cfg, M, N, K: Kd, ms: +ms.toFixed(2), tflops: +(2 * macs / ms / 1e9).toPrecision(4), at: span });
      log(`q6k ${JSON.stringify(cfg)}: ${ms.toFixed(1)} ms, ${(2 * macs / ms / 1e9).toFixed(2)} TFLOPS`);
    }
    a.destroy(); q.destroy(); d.destroy(); c.destroy();
  }
  if (device.limits.maxComputeWorkgroupStorageSize >= ATTN_SMEM) {
    const [S, H] = SMALL ? [512, 1] : [8192, 4], n = H * S * K.DH;
    const [q, k, v, o] = [0, 1, 2, 3].map(() => buf(device, n * 4));
    await fillRandom(device, q, n, 'f32', 6); await fillRandom(device, k, n, 'f32', 7); await fillRandom(device, v, n, 'f32', 8);
    const u0 = new ArrayBuffer(16); new Uint32Array(u0, 0, 2).set([S, H]); new Float32Array(u0, 8, 1)[0] = 1 / Math.sqrt(K.DH);
    const u = uniform(device, u0), pipe = await pipeline(device, K.attention());
    const ms = await time(device, (e) => dispatch(device, pipe, [q, k, v, o, u], S / 16, H, e));
    const am = 2 * H * S * S * K.DH;
    r.attention = { S, H, D: K.DH, ms: +ms.toFixed(2), tflops: +(2 * am / ms / 1e9).toPrecision(4), at: span };
    log(`attention S ${S} H ${H}: ${ms.toFixed(1)} ms, ${(2 * am / ms / 1e9).toFixed(2)} TFLOPS`);
    [q, k, v, o].forEach((x) => x.destroy());
  }
  { // the tiled and subgroup-matrix kernels: the same shape, then the best of each at a clip's shape in the model's layout
    r.attention_kernels = [];
    const kernels = attentionKernels(device);
    const shapes = [{ Sq: SMALL ? 512 : 8192, H: SMALL ? 1 : 4, layout: 'hsd' }, { Sq: SMALL ? 600 : 18000, H: SMALL ? 1 : 2, layout: 'shd' }];
    for (const [si, sh] of shapes.entries()) {
      const n = sh.H * sh.Sq * K.DH, flops = 4 * sh.H * sh.Sq * sh.Sq * K.DH;
      const bufs = {};
      for (const f16 of [false, true]) {
        if (!kernels.some((k) => k.f16 === f16)) continue;
        bufs[f16] = [0, 1, 2].map(() => buf(device, n * (f16 ? 2 : 4)));
        for (const [i, x] of bufs[f16].entries()) await fillRandom(device, x, n, f16 ? 'f16' : 'f32', 10 + i);
      }
      const o = buf(device, n * 4), u = uniform(device, attnDims(sh.Sq, sh.Sq, sh.H, sh.layout));
      const pick = si === 0 ? kernels : ['tiled', 'sgm'].map((name) => {
        const done = r.attention_kernels.filter((x) => x.kernel === name && x.tflops);
        return done.length ? kernels.find((k) => k.kernel === name && JSON.stringify(k.cfg) === JSON.stringify(done.reduce((a, b) => (a.tflops > b.tflops ? a : b)).cfg)) : null;
      }).filter(Boolean);
      for (const k of pick) {
        try {
          const pipe = await pipeline(device, k.code);
          const ms = await time(device, (e) => dispatch(device, pipe, [...bufs[k.f16], o, u], k.groups(sh.Sq), sh.H, e));
          r.attention_kernels.push({ kernel: k.kernel, cfg: k.cfg, f16: k.f16, ...sh, D: K.DH, ms: +ms.toFixed(2), tflops: +(flops / ms / 1e9).toPrecision(4), at: span });
          log(`attention ${k.kernel} ${JSON.stringify(k.cfg)} S ${sh.Sq} H ${sh.H} ${sh.layout}: ${ms.toFixed(1)} ms, ${(flops / ms / 1e9).toFixed(2)} TFLOPS`);
        } catch (e) {
          r.attention_kernels.push({ kernel: k.kernel, cfg: k.cfg, f16: k.f16, ...sh, error: String(e.message || e).slice(0, 2000) });
        }
      }
      [...Object.values(bufs).flat(), o].forEach((x) => x.destroy());
    }
  }
  if (MODE === 'full') { // memory bandwidth
    const n = (SMALL ? 4 : 64) * 1024 * 1024; // floats: 256 MB read and 256 MB written per run (16 MB small)
    const x = buf(device, n * 4), y = buf(device, n * 4);
    await fillRandom(device, x, n, 'f32', 9);
    const pipe = await pipeline(device, K.copy);
    const groups = n / 4 / 256, gx = Math.min(groups, 65535), gy = Math.ceil(groups / gx);
    const ms = await time(device, (e) => dispatch(device, pipe, [x, y], gx, gy, e));
    r.copy = { bytes: 2 * n * 4, ms: +ms.toFixed(2), gbps: +(2 * n * 4 / ms / 1e6).toFixed(1), at: span };
    x.destroy(); y.destroy();
  }
  return r;
}

async function allocationProbe(device) {
  const chunk = 256 * 1024 * 1024, held = [];
  let reason = 'cap';
  while ((held.length + 1) * chunk <= CAP_GB * 1e9) {
    device.pushErrorScope('out-of-memory'); device.pushErrorScope('validation');
    const b = device.createBuffer({ size: chunk, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const e = device.createCommandEncoder(); e.clearBuffer(b); device.queue.submit([e.finish()]);
    const verr = await device.popErrorScope(), oom = await device.popErrorScope();
    await device.queue.onSubmittedWorkDone();
    if (oom || verr) { b.destroy(); reason = (oom || verr).message || 'error'; break; }
    held.push(b);
  }
  const gb = (held.length * chunk) / 1e9;
  held.forEach((b) => b.destroy());
  await device.queue.onSubmittedWorkDone();
  return { allocated_gb: +gb.toFixed(3), chunk_mb: 256, cap_gb: CAP_GB, stopped_by: reason };
}

async function uploadSpeed(device) {
  const size = 64 * 1024 * 1024, src = new Uint8Array(size), dst = buf(device, size);
  for (let i = 0; i < size; i += 4096) src[i] = i & 255;
  device.queue.writeBuffer(dst, 0, src); await device.queue.onSubmittedWorkDone();
  const reps = 16, t0 = performance.now(), w0 = Date.now();
  for (let i = 0; i < reps; i++) device.queue.writeBuffer(dst, 0, src);
  await device.queue.onSubmittedWorkDone();
  const ms = performance.now() - t0;
  dst.destroy();
  return { bytes: reps * size, ms: +ms.toFixed(1), gbps: +((reps * size) / ms / 1e6).toFixed(2), at: [w0, Date.now()] };
}

function opfsSpeed(mb) {
  return new Promise((resolve) => {
    const w = new Worker('./opfs-worker.js');
    w.onmessage = (e) => { resolve(e.data); w.terminate(); };
    w.onerror = (e) => { resolve({ error: e.message }); w.terminate(); };
    w.postMessage({ mb });
  });
}

// ------------------------------------------------------------------ one Wan 2.1 block at a clip's shape, by stage

// Self-attention (40 heads), cross-attention to 512 text tokens, the feed-forward, three norms, RoPE, gates: the
// order of WanAttentionBlock, with random Q6_K weights and activations (speed does not depend on the values).
// Matmuls go 2048 rows a dispatch and attention 8 heads a dispatch, so no dispatch runs long.
async function blockProfile(device) {
  // (small: the same structure at 1/10 the width, for a dry run on the CPU)
  const [C, F, T, H] = SMALL ? [512, 1536, 128, 4] : [5120, 13824, 512, 40], HG = Math.min(8, H), CH = 2048;
  const Sq = SMALL ? 500 : 18000, n = Math.ceil(Sq / 128) * 128;   // tokens; rows padded to the matmul tile
  const all = [], f32 = (count) => { const b = buf(device, count * 4); all.push(b); return b; };
  const [x, h, q, k, v] = [0, 1, 2, 3, 4].map(() => f32(n * C)), ff = f32(n * F);
  const [ctx, ck, cv, ckn] = [0, 1, 2, 3].map(() => f32(T * C));
  const vecs = Array.from({ length: 12 }, () => f32(C)), [ma1, mb1, g1, ma2, mb2, g2, nw3, nb3, rq, rk, ones, rck] = vecs;
  const cs = f32(n * 64 * 2);
  let seed = 100;
  for (const b of [x, ctx, cs, ...vecs]) await fillRandom(device, b, b.size / 4, 'f32', seed++);
  const q6 = (N, Kd) => { const nb = Kd / 256, w = { q: buf(device, N * nb * 52 * 4), d: buf(device, N * nb * 4) }; all.push(w.q, w.d); return w; };
  const W = { q: q6(C, C), k: q6(C, C), v: q6(C, C), o: q6(C, C), cq: q6(C, C), ck: q6(C, C), cv: q6(C, C), co: q6(C, C), f1: q6(F, C), f2: q6(C, F) };
  for (const w of Object.values(W)) { await fillRandom(device, w.q, w.q.size / 4, 'u32', seed++); await fillRandom(device, w.d, w.d.size / 4, 'f32', seed++); }
  const unis = new Map(), uni = (ab) => { const key = Array.from(new Uint32Array(ab instanceof ArrayBuffer ? ab : ab.buffer)).join(','); if (!unis.has(key)) unis.set(key, uniform(device, ab)); return unis.get(key); };
  const P = { ln: await pipeline(device, K.layerNorm), rms: await pipeline(device, K.rmsNorm), rope: await pipeline(device, K.rope),
              gelu: await pipeline(device, K.gelu), res: await pipeline(device, K.residual), mm: await pipeline(device, K.q6kMatmul({ TM: 128, TN: 128, RM: 8, RN: 8 })),
              att: null };
  // attentionTiled's default (fastest on the RTX 3050), or the 32 KB config where workgroup memory is smaller
  const acfg = [{ BQ: 64, BK: 32, DC: 16, VC: 8 }, { BQ: 32, BK: 64, DC: 16, VC: 8 }].find((c) => fits(device, K.attentionTiledSmem(c), 4 * c.BQ));
  P.att = await pipeline(device, K.attentionTiled(acfg));
  const BQ = acfg.BQ;
  const mm = (A, w, out, M, N, Kd) => (e) => { for (let r0 = 0; r0 < M; r0 += CH) { const rows = Math.min(CH, M - r0);
    dispatch(device, P.mm, [{ buffer: A, offset: r0 * Kd * 4 }, w.q, w.d, { buffer: out, offset: r0 * N * 4 }, uni(u32s(rows, N, Kd))], N / 128, rows / 128, e); } };
  const att = (Qb, Kb, Vb, Ob, Sk) => (e) => { for (let h0 = 0; h0 < H; h0 += HG) {
    const off = (b) => ({ buffer: b, offset: h0 * K.DH * 4 });
    dispatch(device, P.att, [off(Qb), off(Kb), off(Vb), off(Ob), uni(attnDims(Sq, Sk, H, 'shd'))], Math.ceil(Sq / BQ), HG, e); } };
  const ln = (X, A, B, Y, rows) => (e) => dispatch(device, P.ln, [X, A, B, Y, uni(rowParams(rows, C))], ...rows2d(rows), e);
  const rms = (X, Wv, Y, rows) => (e) => dispatch(device, P.rms, [X, Wv, Y, uni(rowParams(rows, C))], ...rows2d(rows), e);
  const rope = (X) => (e) => dispatch(device, P.rope, [X, cs, uni(u32s(n * C / 4, H))], ...grid(n * C / 4), e);
  const res = (X, Y, G) => (e) => dispatch(device, P.res, [X, Y, G, uni(u32s(n * C / 4, C / 4))], ...grid(n * C / 4), e);
  const fl = (M, N, Kd) => 2 * M * N * Kd, fa = (Sk) => 4 * H * Sq * Sk * K.DH;
  const stages = [
    ['norms', 'layernorm + modulation 1', ln(x, ma1, mb1, h, n)],
    ['matmul', 'self q', mm(h, W.q, q, n, C, C), fl(n, C, C)], ['matmul', 'self k', mm(h, W.k, k, n, C, C), fl(n, C, C)],
    ['matmul', 'self v', mm(h, W.v, v, n, C, C), fl(n, C, C)],
    ['norms', 'rms q', rms(q, rq, h, n)], ['norms', 'rms k', rms(k, rk, q, n)],
    ['rope', 'rope q', rope(h)], ['rope', 'rope k', rope(q)],
    ['attention', 'self-attention', att(h, q, v, k, Sq), fa(Sq)],
    ['matmul', 'self o', mm(k, W.o, h, n, C, C), fl(n, C, C)],
    ['residual', 'gated residual 1', res(x, h, g1)],
    ['norms', 'layernorm 3', ln(x, nw3, nb3, h, n)],
    ['matmul', 'cross q', mm(h, W.cq, q, n, C, C), fl(n, C, C)],
    ['matmul', 'cross k (text)', mm(ctx, W.ck, ck, T, C, C), fl(T, C, C)], ['matmul', 'cross v (text)', mm(ctx, W.cv, cv, T, C, C), fl(T, C, C)],
    ['norms', 'rms cross q', rms(q, rq, k, n)], ['norms', 'rms cross k', rms(ck, rck, ckn, T)],
    ['attention', 'cross-attention', att(k, ckn, cv, v, T), fa(T)],
    ['matmul', 'cross o', mm(v, W.co, h, n, C, C), fl(n, C, C)],
    ['residual', 'residual 2', res(x, h, ones)],
    ['norms', 'layernorm + modulation 2', ln(x, ma2, mb2, h, n)],
    ['matmul', 'ffn 1', mm(h, W.f1, ff, n, F, C), fl(n, F, C)],
    ['gelu', 'gelu', (e) => dispatch(device, P.gelu, [ff, uni(u32s(n * F / 4))], ...grid(n * F / 4), e)],
    ['matmul', 'ffn 2', mm(ff, W.f2, h, n, C, F), fl(n, C, F)],
    ['residual', 'gated residual 3', res(x, h, g2)],
  ];
  const block = (e) => stages.forEach((st) => st[2](e));
  const r = { tokens: Sq, rows: n, attention_cfg: acfg, stages: [] };
  if (WARM_S > 0) { // the real workload as the warm-up
    const end = performance.now() + WARM_S * 1000; let runs = 0;
    while (performance.now() < end) { const e = device.createCommandEncoder(); block(e); device.queue.submit([e.finish()]); await device.queue.onSubmittedWorkDone(); runs++; }
    log(`warm-up ${WARM_S} s: ${runs} blocks`);
  }
  for (const [group, name, run, flops] of stages) {
    const ms = await time(device, run, 0, 2, 1, 2);
    r.stages.push({ group, name, ms: +ms.toFixed(2), ...(flops ? { tflops: +(flops / ms / 1e9).toPrecision(4) } : {}), at: span });
  }
  r.block_ms = +(await time(device, block, 0, 2, 1, 2)).toFixed(1);
  r.block_at = span;
  r.by_group = {};
  for (const st of r.stages) r.by_group[st.group] = +((r.by_group[st.group] || 0) + st.ms).toFixed(1);
  log(`block (${Sq} tokens): ${r.block_ms} ms; by stage ${JSON.stringify(r.by_group)}`);
  all.forEach((b) => b.destroy()); unis.forEach((b) => b.destroy());
  return r;
}

// ------------------------------------------------------------------ main

(async () => {
  const t0 = performance.now();
  try {
    const a = await adapterInfo();
    const result = { mode: MODE, userAgent: navigator.userAgent, webgpu: a.webgpu, asked: a.asked || null, info: a.info || null, features: a.features || [], limits: a.limits || {}, wgsl: a.wgsl || [] };
    if (navigator.storage?.estimate) { const s = await navigator.storage.estimate(); result.storage = { quota_gb: +(s.quota / 1e9).toFixed(1), usage_mb: +(s.usage / 1e6).toFixed(1) }; }
    if (MODE === 'opfs') { result.opfs = await opfsSpeed(OPFS_MB); probe.result = result; probe.state = 'done'; return; }
    if (!a.adapter || MODE === 'info') { probe.result = result; probe.state = 'done'; return; }
    const device = await openDevice(a.adapter);
    const f16 = device.features.has('shader-f16');
    INFO = a.info || {};
    result.device = { features: [...device.features].sort(), maxBufferSize: device.limits.maxBufferSize, maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize, maxComputeWorkgroupStorageSize: device.limits.maxComputeWorkgroupStorageSize };
    log('checks'); result.checks = await checks(device, f16);
    if (MODE === 'attention') { log('bench'); result.bench = await bench(device, f16); } // (warm-up and attention only)
    if (MODE === 'block') { log('block'); result.block = await blockProfile(device); }
    if (MODE === 'full') {
      log('bench'); result.bench = await bench(device, f16);
      log('allocation'); result.allocation = await allocationProbe(device);
      log('upload'); result.upload = await uploadSpeed(device);
      if (OPFS_MB > 0) { log('opfs'); result.opfs = await opfsSpeed(OPFS_MB); }
    }
    pipelines.clear();
    device.destroy();
    result.seconds = +((performance.now() - t0) / 1000).toFixed(1);
    probe.result = result; probe.state = 'done';
  } catch (e) {
    probe.result = { error: String(e && e.stack || e) }; probe.state = 'error';
  }
})();
