// The judge's networks on WebGPU: runs an op graph made by nets/graph.py (graph.json + weights.bin) op for op with
// the WGSL kernels below. Every op of graph.py's OPS has exactly one implementation here; float32 throughout.
// Batch-free, row-major tensors: images [C, H, W], token rows [T, C].

const WG = 64;
const HEAD = /* wgsl */ `
struct P { a: vec4<u32>, b: vec4<u32>, c: vec4<u32>, d: vec4<u32> };
@group(0) @binding(0) var<uniform> p: P;
fn idx(g: vec3<u32>, n: vec3<u32>) -> u32 { return g.x + g.y * n.x * ${WG}u; }
fn act(v: f32, k: u32) -> f32 {
  if (k == 1u) { return max(v, 0.0); }
  if (k == 2u) { return 1.0 / (1.0 + exp(-v)); }
  if (k == 3u) { return 0.5 * v * (1.0 + erf_(v * 0.7071067811865476)); }
  return v;
}
// erf from Numerical Recipes' erfc (Chebyshev fit, fractional error < 1.2e-7): ample for float32
fn erf_(x: f32) -> f32 {
  let s = sign(x);
  let a = abs(x);
  let t = 1.0 / (1.0 + 0.5 * a);
  let y = 1.0 - t * exp(-a * a - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 +
          t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
  return s * y;
}
`;

// name: [wgsl body, number of read-only inputs]; each kernel's output is the binding after its inputs
const K = {
  // a: C H W O, b: Ho Wo kh kw, c: sy sx py px, d: dil act hasBias -; thread: 4 output channels at one pixel
  conv2d: [`
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(${WG}) fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>) {
  let C = p.a.x; let H = p.a.y; let W = p.a.z; let O = p.a.w;
  let Ho = p.b.x; let Wo = p.b.y; let kh = p.b.z; let kw = p.b.w;
  let i = idx(g, n);
  let np = Ho * Wo;
  let og = (O + 3u) / 4u;
  if (i >= np * og) { return; }
  let pix = i % np; let o0 = (i / np) * 4u;
  let oy = pix / Wo; let ox = pix % Wo;
  var acc = vec4<f32>(0.0);
  let kk = kh * kw;
  let ck = C * kk;
  let o1 = min(o0 + 1u, O - 1u); let o2 = min(o0 + 2u, O - 1u); let o3 = min(o0 + 3u, O - 1u);
  for (var u = 0u; u < kh; u++) {
    let iy = i32(oy * p.c.x + u * p.d.x) - i32(p.c.z);
    if (iy < 0 || iy >= i32(H)) { continue; }
    for (var v = 0u; v < kw; v++) {
      let ix = i32(ox * p.c.y + v * p.d.x) - i32(p.c.w);
      if (ix < 0 || ix >= i32(W)) { continue; }
      var xi = u32(iy) * W + u32(ix);
      var wi = u * kw + v;
      for (var c = 0u; c < C; c++) {
        let xv = x[xi];
        acc += xv * vec4<f32>(w[o0 * ck + wi], w[o1 * ck + wi], w[o2 * ck + wi], w[o3 * ck + wi]);
        xi += H * W; wi += kk;
      }
    }
  }
  for (var j = 0u; j < 4u; j++) {
    let o = o0 + j;
    if (o < O) {
      var v = acc[j];
      if (p.d.z == 1u) { v += bias[o]; }
      y[o * np + pix] = act(v, p.d.y);
    }
  }
}`, 3],
  // a: C H W O, b: k hasBias
  conv_t: [`
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(${WG}) fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>) {
  let C = p.a.x; let H = p.a.y; let W = p.a.z; let O = p.a.w; let k = p.b.x;
  let Ho = H * k; let Wo = W * k;
  let i = idx(g, n);
  if (i >= O * Ho * Wo) { return; }
  let o = i / (Ho * Wo); let r = i % (Ho * Wo);
  let Y = r / Wo; let X = r % Wo;
  let ii = Y / k; let u = Y % k; let jj = X / k; let v = X % k;
  var acc = 0.0;
  if (p.b.y == 1u) { acc = bias[o]; }
  for (var c = 0u; c < C; c++) {
    acc += x[(c * H + ii) * W + jj] * w[((c * O + o) * k + u) * k + v];
  }
  y[i] = acc;
}`, 3],
  // a: C H W -, b: Ho Wo k s
  maxpool: [`
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(${WG}) fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>) {
  let C = p.a.x; let H = p.a.y; let W = p.a.z; let Ho = p.b.x; let Wo = p.b.y; let k = p.b.z; let s = p.b.w;
  let i = idx(g, n);
  if (i >= C * Ho * Wo) { return; }
  let c = i / (Ho * Wo); let r = i % (Ho * Wo);
  let oy = r / Wo; let ox = r % Wo;
  var m = -3.4e38;
  for (var u = 0u; u < k; u++) {
    let iy = oy * s + u;
    if (iy >= H) { break; }
    for (var v = 0u; v < k; v++) {
      let ix = ox * s + v;
      if (ix >= W) { break; }
      m = max(m, x[(c * H + iy) * W + ix]);
    }
  }
  y[i] = m;
}`, 1],
  // a: C H W -, b: Ho Wo corners -
  resize: [`
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
fn src(d: u32, i: u32, o: u32, corners: bool) -> f32 {
  if (corners) {
    if (o <= 1u) { return 0.0; }
    return f32(d) * (f32(i - 1u) / f32(o - 1u));
  }
  return max((f32(d) + 0.5) * (f32(i) / f32(o)) - 0.5, 0.0);
}
@compute @workgroup_size(${WG}) fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>) {
  let C = p.a.x; let H = p.a.y; let W = p.a.z; let Ho = p.b.x; let Wo = p.b.y; let corners = p.b.z == 1u;
  let i = idx(g, n);
  if (i >= C * Ho * Wo) { return; }
  let c = i / (Ho * Wo); let r = i % (Ho * Wo);
  let sy = src(r / Wo, H, Ho, corners); let sx = src(r % Wo, W, Wo, corners);
  let y0 = min(u32(floor(sy)), H - 1u); let x0 = min(u32(floor(sx)), W - 1u);
  let y1 = min(y0 + 1u, H - 1u); let x1 = min(x0 + 1u, W - 1u);
  let ly = sy - f32(y0); let lx = sx - f32(x0);
  let b = c * H * W;
  let top = x[b + y0 * W + x0] * (1.0 - lx) + x[b + y0 * W + x1] * lx;
  let bot = x[b + y1 * W + x0] * (1.0 - lx) + x[b + y1 * W + x1] * lx;
  y[i] = top * (1.0 - ly) + bot * ly;
}`, 1],
  // a: n op(0 add, 1 sub, 2 sqdiff)
  binary: [`
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(${WG}) fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>) {
  let i = idx(g, n);
  if (i >= p.a.x) { return; }
  let u = a[i]; let v = b[i];
  if (p.a.y == 0u) { y[i] = u + v; } else if (p.a.y == 1u) { y[i] = u - v; } else { y[i] = (u - v) * (u - v); }
}`, 2],
  // a: n act
  act: [`
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(${WG}) fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>) {
  let i = idx(g, n);
  if (i >= p.a.x) { return; }
  y[i] = act(x[i], p.a.y);
}`, 1],
  // y = x * a[(i / inner) % C] + b[...]; a: n inner C -, b: hasA hasB
  bcast: [`
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> sa: array<f32>;
@group(0) @binding(3) var<storage, read> sb: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(${WG}) fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>) {
  let i = idx(g, n);
  if (i >= p.a.x) { return; }
  let c = (i / p.a.y) % p.a.z;
  var v = x[i];
  if (p.b.x == 1u) { v *= sa[c]; }
  if (p.b.y == 1u) { v += sb[c]; }
  y[i] = v;
}`, 3],
  // Y[T,N] = X[T,K] W[N,K]^T + b; a: T N K act, b: hasBias; 16 x 16 tiles
  linear: [`
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> tx: array<f32, 256>;
var<workgroup> tw: array<f32, 256>;
@compute @workgroup_size(16, 16) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let T = p.a.x; let N = p.a.y; let Kd = p.a.z;
  let t = wid.y * 16u + l.y; let nn = wid.x * 16u + l.x;
  var acc = 0.0;
  for (var k0 = 0u; k0 < Kd; k0 += 16u) {
    let tr = wid.y * 16u + l.y; let kc = k0 + l.x;
    tx[l.y * 16u + l.x] = select(0.0, x[tr * Kd + kc], tr < T && kc < Kd);
    let nr = wid.x * 16u + l.y;
    tw[l.y * 16u + l.x] = select(0.0, w[nr * Kd + kc], nr < N && kc < Kd);
    workgroupBarrier();
    for (var k = 0u; k < 16u; k++) { acc += tx[l.y * 16u + k] * tw[l.x * 16u + k]; }
    workgroupBarrier();
  }
  if (t < T && nn < N) {
    if (p.b.x == 1u) { acc += bias[nn]; }
    y[t * N + nn] = act(acc, p.a.w);
  }
}`, 3],
  // a: T C eps(bits)
  layernorm: [`
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> gg: array<f32>;
@group(0) @binding(3) var<storage, read> bb: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(${WG}) fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>) {
  let t = idx(g, n); let C = p.a.y;
  if (t >= p.a.x) { return; }
  var m = 0.0;
  for (var c = 0u; c < C; c++) { m += x[t * C + c]; }
  m /= f32(C);
  var s = 0.0;
  for (var c = 0u; c < C; c++) { let d = x[t * C + c] - m; s += d * d; }
  let r = 1.0 / sqrt(s / f32(C) + bitcast<f32>(p.a.z));
  for (var c = 0u; c < C; c++) { y[t * C + c] = (x[t * C + c] - m) * r * gg[c] + bb[c]; }
}`, 3],
  // a: T C heads; thread: one query of one head
  attention: [`
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(${WG}) fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>) {
  let T = p.a.x; let C = p.a.y; let h = p.a.z; let d = C / h;
  let i = idx(g, n);
  if (i >= T * h) { return; }
  let hd = i / T; let t = i % T; let o = hd * d;
  let sc = 1.0 / sqrt(f32(d));
  var mx = -3.4e38;
  for (var s = 0u; s < T; s++) {
    var dot = 0.0;
    for (var j = 0u; j < d; j++) { dot += q[t * C + o + j] * k[s * C + o + j]; }
    mx = max(mx, dot * sc);
  }
  var acc: array<f32, 128>;
  for (var j = 0u; j < d; j++) { acc[j] = 0.0; }
  var sum = 0.0;
  for (var s = 0u; s < T; s++) {
    var dot = 0.0;
    for (var j = 0u; j < d; j++) { dot += q[t * C + o + j] * k[s * C + o + j]; }
    let e = exp(dot * sc - mx);
    sum += e;
    for (var j = 0u; j < d; j++) { acc[j] += e * v[s * C + o + j]; }
  }
  for (var j = 0u; j < d; j++) { y[t * C + o + j] = acc[j] / sum; }
}`, 3],
  // [R, S] -> [S, R]; a: R S
  transpose: [`
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(${WG}) fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>) {
  let R = p.a.x; let S = p.a.y;
  let i = idx(g, n);
  if (i >= R * S) { return; }
  let s = i / R; let r = i % R;
  y[i] = x[r * S + s];
}`, 1],
  // a: T C
  mean_rows: [`
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(${WG}) fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>) {
  let T = p.a.x; let C = p.a.y;
  let c = idx(g, n);
  if (c >= C) { return; }
  var s = 0.0;
  for (var t = 0u; t < T; t++) { s += x[t * C + c]; }
  y[c] = s / f32(T);
}`, 1],
  // a: T C
  l2norm_rows: [`
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(${WG}) fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>) {
  let T = p.a.x; let C = p.a.y;
  let t = idx(g, n);
  if (t >= T) { return; }
  var s = 0.0;
  for (var c = 0u; c < C; c++) { s += x[t * C + c] * x[t * C + c]; }
  let r = 1.0 / max(sqrt(s), 1e-12);
  for (var c = 0u; c < C; c++) { y[t * C + c] = x[t * C + c] * r; }
}`, 1],
  // a: C HW
  chnorm: [`
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(${WG}) fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>) {
  let C = p.a.x; let HW = p.a.y;
  let q = idx(g, n);
  if (q >= HW) { return; }
  var s = 0.0;
  for (var c = 0u; c < C; c++) { s += x[c * HW + q] * x[c * HW + q]; }
  let r = 1.0 / (sqrt(s) + 1e-10);
  for (var c = 0u; c < C; c++) { y[c * HW + q] = x[c * HW + q] * r; }
}`, 1],
  // a: n; one workgroup, a tree over 64 partial sums
  mean_all: [`
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
var<workgroup> part: array<f32, ${WG}>;
@compute @workgroup_size(${WG}) fn main(@builtin(local_invocation_id) l: vec3<u32>) {
  let N = p.a.x;
  var s = 0.0;
  for (var i = l.x; i < N; i += ${WG}u) { s += x[i]; }
  part[l.x] = s;
  workgroupBarrier();
  for (var w = ${WG / 2}u; w > 0u; w /= 2u) {
    if (l.x < w) { part[l.x] += part[l.x + w]; }
    workgroupBarrier();
  }
  if (l.x == 0u) { y[0] = part[0] / f32(N); }
}`, 1],
};

const ACT = { '': 0, relu: 1, sigmoid: 2, gelu: 3 };
const numel = (s) => s.reduce((a, b) => a * b, 1);

export class Net {
  static async load(device, base) {
    const g = await (await fetch(`${base}/graph.json`)).json();
    const w = await (await fetch(`${base}/weights.bin`)).arrayBuffer();
    return new Net(device, g, w);
  }

  constructor(device, graph, weights) {
    this.device = device;
    this.g = graph;
    this.pipes = {};
    this.w = {};
    for (const [name, m] of Object.entries(graph.weights)) this.w[name] = this.upload(new Float32Array(weights, m.offset * 4, numel(m.shape)));
    this.zero = this.upload(new Float32Array(4));
    this.shapes = { ...graph.shapes, ...graph.inputs, ...Object.fromEntries(Object.entries(graph.weights).map(([k, m]) => [k, m.shape])) };
  }

  upload(a) {
    const b = this.device.createBuffer({ size: Math.max(16, Math.ceil(a.byteLength / 16) * 16), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST, mappedAtCreation: true });
    new Float32Array(b.getMappedRange()).set(a);
    b.unmap();
    return b;
  }

  pipe(name) {
    if (!this.pipes[name]) {
      const module = this.device.createShaderModule({ code: HEAD + K[name][0] });
      this.pipes[name] = this.device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } });
    }
    return this.pipes[name];
  }

  dispatch(enc, name, params, bufs, threads, groups) {
    const u = new Uint32Array(16);
    params.forEach((v, i) => { u[i] = v; });
    const ub = this.device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(ub, 0, u);
    this.temp.push(ub);
    const pl = this.pipe(name);
    const bg = this.device.createBindGroup({
      layout: pl.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: ub } }, ...bufs.map((b, i) => ({ binding: i + 1, resource: { buffer: b } }))],
    });
    const pass = enc.beginComputePass();
    pass.setPipeline(pl);
    pass.setBindGroup(0, bg);
    if (groups) pass.dispatchWorkgroups(...groups);
    else {
      const n = Math.max(1, Math.ceil(threads / WG));
      const gx = Math.min(n, 65535);
      pass.dispatchWorkgroups(gx, Math.ceil(n / gx));
    }
    pass.end();
  }

  buf(name) { return this.t[name] || this.w[name]; }

  // run the graph on inputs {name: Float32Array} -> {output name: Float32Array}, and the milliseconds it took
  async run(inputs) {
    const dev = this.device;
    this.t = {};
    this.temp = [];
    for (const [k, a] of Object.entries(inputs)) this.t[k] = this.upload(a);
    const enc = dev.createCommandEncoder();
    const S = (n) => this.shapes[n];
    // Buffers are reused once a tensor's last reader has been encoded: passes in one command buffer run in order, so
    // a later op may overwrite what an earlier one has finished reading. Graph outputs are never reused.
    const last = {};
    this.g.ops.forEach((o, k) => {
      for (const [key, v] of Object.entries(o)) {
        if (key === 'y' || key === 'op') continue;
        for (const n of Array.isArray(v) ? v : [v]) if (typeof n === 'string' && this.g.shapes[n]) last[n] = k;
      }
    });
    const free = [];
    const all = new Set();
    const take = (bytes) => {
      let best = -1;
      free.forEach((b, i) => { if (b.size >= bytes && (best < 0 || b.size < free[best].size)) best = i; });
      if (best >= 0) return free.splice(best, 1)[0];
      const b = dev.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      all.add(b);
      return b;
    };
    const outs = new Set(this.g.outputs);
    this.g.ops.forEach((o, k) => {
      const ys = this.g.shapes[o.y];
      const y = take(Math.max(16, Math.ceil(numel(ys) * 4 / 16) * 16));
      this.t[o.y] = y;
      const b = (n) => (n == null ? this.zero : this.buf(n));
      switch (o.op) {
        case 'conv2d': {
          const [C, H, W] = S(o.x); const [O, , kh, kw] = S(o.w);
          this.dispatch(enc, 'conv2d', [C, H, W, O, ys[1], ys[2], kh, kw, o.stride[0], o.stride[1], o.pad[0], o.pad[1], o.dil, ACT[o.act], o.b ? 1 : 0],
            [b(o.x), b(o.w), b(o.b), y], Math.ceil(O / 4) * ys[1] * ys[2]);
          break;
        }
        case 'conv_t': {
          const [C, H, W] = S(o.x);
          this.dispatch(enc, 'conv_t', [C, H, W, ys[0], o.k, o.b ? 1 : 0], [b(o.x), b(o.w), b(o.b), y], numel(ys));
          break;
        }
        case 'maxpool': {
          const [C, H, W] = S(o.x);
          this.dispatch(enc, 'maxpool', [C, H, W, 0, ys[1], ys[2], o.k, o.s], [b(o.x), y], numel(ys));
          break;
        }
        case 'resize': {
          const [C, H, W] = S(o.x);
          this.dispatch(enc, 'resize', [C, H, W, 0, ys[1], ys[2], o.align === 'corners' ? 1 : 0], [b(o.x), y], numel(ys));
          break;
        }
        case 'concat': {
          let at = 0;
          for (const x of o.xs) {
            const n = numel(S(x)) * 4;
            enc.copyBufferToBuffer(b(x), 0, y, at, n);
            at += n;
          }
          break;
        }
        case 'add': case 'sub': case 'sqdiff':
          this.dispatch(enc, 'binary', [numel(ys), { add: 0, sub: 1, sqdiff: 2 }[o.op]], [b(o.a), b(o.b), y], numel(ys));
          break;
        case 'act':
          this.dispatch(enc, 'act', [numel(ys), ACT[o.act]], [b(o.x), y], numel(ys));
          break;
        case 'mul_row': {
          const C = ys[ys.length - 1];
          this.dispatch(enc, 'bcast', [numel(ys), 1, C, 0, 1, 0], [b(o.x), b(o.g), this.zero, y], numel(ys));
          break;
        }
        case 'affine_c':
          this.dispatch(enc, 'bcast', [numel(ys), ys[1] * ys[2], ys[0], 0, 1, 1], [b(o.x), b(o.a), b(o.b), y], numel(ys));
          break;
        case 'linear': {
          const [T, Kd] = S(o.x); const N = S(o.w)[0];
          this.dispatch(enc, 'linear', [T, N, Kd, ACT[o.act], o.b ? 1 : 0], [b(o.x), b(o.w), b(o.b), y], 0, [Math.ceil(N / 16), Math.ceil(T / 16)]);
          break;
        }
        case 'layernorm': {
          const eps = new Uint32Array(new Float32Array([o.eps]).buffer)[0];
          this.dispatch(enc, 'layernorm', [ys[0], ys[1], eps], [b(o.x), b(o.g), b(o.b), y], ys[0]);
          break;
        }
        case 'attention':
          this.dispatch(enc, 'attention', [ys[0], ys[1], o.heads], [b(o.q), b(o.k), b(o.v), y], ys[0] * o.heads);
          break;
        case 'to_tokens': { const [C, H, W] = S(o.x); this.dispatch(enc, 'transpose', [C, H * W], [b(o.x), y], numel(ys)); break; }
        case 'to_chw': { const [T, C] = S(o.x); this.dispatch(enc, 'transpose', [T, C], [b(o.x), y], numel(ys)); break; }
        case 'rows': { const C = S(o.x)[1]; enc.copyBufferToBuffer(b(o.x), o.start * C * 4, y, 0, (o.end - o.start) * C * 4); break; }
        case 'mean_rows': this.dispatch(enc, 'mean_rows', S(o.x), [b(o.x), y], S(o.x)[1]); break;
        case 'l2norm_rows': this.dispatch(enc, 'l2norm_rows', S(o.x), [b(o.x), y], S(o.x)[0]); break;
        case 'chnorm': { const [C, H, W] = S(o.x); this.dispatch(enc, 'chnorm', [C, H * W], [b(o.x), y], H * W); break; }
        case 'mean_all': this.dispatch(enc, 'mean_all', [numel(S(o.x))], [b(o.x), y], 0, [1, 1, 1]); break;
        default: throw new Error(`op ${o.op}`);
      }
      for (const [n, kk] of Object.entries(last)) if (kk === k && !outs.has(n) && this.t[n] && !this.g.inputs[n]) { free.push(this.t[n]); delete last[n]; }
    });
    this.peakBytes = [...all].reduce((a, b) => a + b.size, 0);
    const reads = {};
    for (const n of this.g.outputs) {
      const size = numel(this.g.shapes[n]) * 4;
      const rb = dev.createBuffer({ size: Math.ceil(size / 16) * 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      enc.copyBufferToBuffer(this.t[n], 0, rb, 0, size);
      reads[n] = [rb, size];
    }
    const t0 = performance.now();
    dev.queue.submit([enc.finish()]);
    await dev.queue.onSubmittedWorkDone();
    const ms = performance.now() - t0;
    const out = {};
    for (const [n, [rb, size]] of Object.entries(reads)) {
      await rb.mapAsync(GPUMapMode.READ);
      out[n] = new Float32Array(rb.getMappedRange().slice(0, size));
      rb.unmap();
      rb.destroy();
    }
    for (const b of all) b.destroy();
    for (const n of Object.keys(inputs)) this.t[n].destroy();
    for (const b of this.temp) b.destroy();
    this.t = {};
    return { out, ms, activationBytes: this.peakBytes };
  }

  destroy() {
    for (const b of Object.values(this.w)) b.destroy();
    this.zero.destroy();
  }
}
