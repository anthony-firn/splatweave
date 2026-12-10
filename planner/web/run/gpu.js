// The stub video model's drawing on WebGPU: the procedural object (run/object.rs: ellipsoids, one ray per pixel, the
// same light and the same PCG noise) drawn from a camera into an RGBA picture. The object comes from the planner
// (run_next's `object`), so there is one description of it.

const num = (x) => Number(x).toPrecision(9);
const vec = (b, i) => `vec3f(${num(b[i])}, ${num(b[i + 1])}, ${num(b[i + 2])})`;
const shader = (blobs) => `
struct Cam { r0: vec4f, r1: vec4f, r2: vec4f, k: vec4f, seed: u32, amp: f32, w: u32, h: u32 };
@group(0) @binding(0) var<uniform> cam: Cam;
const N = ${blobs.length}u;
var<private> C = array<vec3f, N>(${blobs.map((b) => vec(b, 0)).join(', ')});
var<private> R = array<vec3f, N>(${blobs.map((b) => vec(b, 3)).join(', ')});
var<private> K = array<vec3f, N>(${blobs.map((b) => vec(b, 6)).join(', ')});
const BACK = vec3f(205.0 / 255.0, 205.0 / 255.0, 207.0 / 255.0);

fn noise(seed: u32, i: u32) -> f32 {
  var s = i * 747796405u + seed * 2891336453u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  s = (w >> 22u) ^ w;
  return f32(s >> 8u) / 16777216.0 * 2.0 - 1.0;
}

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = array<vec2f, 3>(vec2f(-1.0, -3.0), vec2f(3.0, 1.0), vec2f(-1.0, 1.0));
  return vec4f(p[i], 0.0, 1.0);
}

@fragment fn fs(@builtin(position) q: vec4f) -> @location(0) vec4f {
  let c = vec3f((q.x - cam.k.z) / cam.k.x, (q.y - cam.k.w) / cam.k.y, 1.0);
  let d = normalize(vec3f(dot(cam.r0.xyz, c), dot(cam.r1.xyz, c), dot(cam.r2.xyz, c)));
  let o = vec3f(cam.r0.w, cam.r1.w, cam.r2.w);
  var best = 1e30;
  var rgb = BACK;
  for (var b = 0u; b < N; b++) {
    let inv = 1.0 / R[b];
    let oo = (o - C[b]) * inv;
    let dd = d * inv;
    let a = dot(dd, dd);
    let bb = dot(oo, dd);
    let disc = bb * bb - a * (dot(oo, oo) - 1.0);
    if (disc < 0.0) { continue; }
    let t = (-bb - sqrt(disc)) / a;
    if (t > 1e-3 && t < best) {
      best = t;
      let n = normalize((o + d * t - C[b]) * inv * inv);
      rgb = K[b] * (0.35 + 0.65 * max(dot(n, normalize(vec3f(0.39, 0.82, 0.42))), 0.0));
    }
  }
  let i = (u32(q.y) * cam.w + u32(q.x)) * 3u;
  let v = rgb + cam.amp * vec3f(noise(cam.seed, i), noise(cam.seed, i + 1u), noise(cam.seed, i + 2u));
  return vec4f(clamp(v, vec3f(0.0), vec3f(1.0)), 1.0);
}`;

export class Renderer {
  static async create() {
    if (!navigator.gpu) throw new Error('no WebGPU in this worker');
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error('no WebGPU adapter');
    const device = await adapter.requestDevice();
    const info = adapter.info || {};
    const r = new Renderer();
    Object.assign(r, { device, info: { vendor: info.vendor, architecture: info.architecture, description: info.description, fallback: !!(info.isFallbackAdapter || adapter.isFallbackAdapter) }, key: null });
    r.lost = false;
    device.lost.then(() => { r.lost = true; });
    return r;
  }

  #pipeline(blobs) {
    const key = JSON.stringify(blobs);
    if (this.key === key) return this.pipe;
    const module = this.device.createShaderModule({ code: shader(blobs) });
    this.pipe = this.device.createRenderPipeline({
      layout: 'auto',
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list' },
    });
    this.key = key;
    return this.pipe;
  }

  // One picture: cam {pose: 12 numbers (rows of camera-to-world), k: [fx, fy, cx, cy], seed}; -> Uint8Array RGBA.
  async render(blobs, cam, w, h, amp) {
    const dev = this.device, pipe = this.#pipeline(blobs);
    const u = new ArrayBuffer(80), f = new Float32Array(u), n = new Uint32Array(u);
    f.set(cam.pose.slice(0, 4), 0); f.set(cam.pose.slice(4, 8), 4); f.set(cam.pose.slice(8, 12), 8); f.set(cam.k, 12);
    n[16] = cam.seed >>> 0; f[17] = amp; n[18] = w; n[19] = h;
    const ubuf = dev.createBuffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    dev.queue.writeBuffer(ubuf, 0, u);
    const tex = dev.createTexture({ size: [w, h], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
    const row = Math.ceil((w * 4) / 256) * 256;
    const out = dev.createBuffer({ size: row * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const bind = dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: ubuf } }] });
    const enc = dev.createCommandEncoder();
    const pass = enc.beginRenderPass({ colorAttachments: [{ view: tex.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }] });
    pass.setPipeline(pipe);
    pass.setBindGroup(0, bind);
    pass.draw(3);
    pass.end();
    enc.copyTextureToBuffer({ texture: tex }, { buffer: out, bytesPerRow: row }, [w, h]);
    dev.queue.submit([enc.finish()]);
    await out.mapAsync(GPUMapMode.READ);
    const src = new Uint8Array(out.getMappedRange()), px = new Uint8Array(w * h * 4);
    for (let y = 0; y < h; y++) px.set(src.subarray(y * row, y * row + w * 4), y * w * 4);
    out.unmap();
    [ubuf, tex, out].forEach((x) => x.destroy());
    return px;
  }
}
