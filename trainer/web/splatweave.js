// Splatweave trainer, as a module for other pages and workers: 3D Gaussian splatting from pictures with
// cameras, on the processor, in WebAssembly (trainer.wasm, beside this file). No dependencies; the only
// network use is fetching trainer.wasm.
//
//   import { loadTrainer, trainInWorker, orbitCameras, readPly } from "./splatweave.js";
//
//   const result = await trainInWorker(views, { steps: 1500, onProgress: (p) => ... });   // off the page's thread
//   const trainer = await loadTrainer(); const result = await trainer.train(views, options); // on this thread
//
// A view: { image, camera, heldOut? }
//   image   { width, height, data }  RGBA bytes (ImageData works), alpha = the object's mask (0 = not object);
//           or { width, height, rgb, mask }  RGB bytes and one mask byte per pixel.
//   camera  { toWorld, focal | fovDegrees, centre?, axes? }
//           toWorld: camera to world, 4 x 4 row-major (16 numbers; 12 for 3 x 4).
//           axes: "opencv" (x right, y down, z forward; the default) or "opengl" (x right, y up, z backward).
//           focal: pixels of this picture, a number or [fx, fy]; or fovDegrees, the vertical field of view.
//           centre: [cx, cy] in pixels, default the picture's middle.
//           Rough cameras (orbitCameras, or a video model's planned path) are lined up during the fit
//           (lineUp, on by default), which corrects errors of a degree or two (see the page for what it reaches).
//   heldOut true keeps the view out of training and scores the fit on it. Without it, every holdEvery-th view
//           is held out when there are at least 2 x holdEvery views.
// Pictures are cut to their middle square and averaged to size x size pixels.
//
// Result: { ply, gaussians, cameras, heldOut, steps, seconds }
//   ply        Uint8Array, a standard 3D Gaussian splatting .ply in the cameras' frame
//   gaussians  readPly(ply): { count, positions, scales, rotations, opacities, dc, rest, shDegree }
//   cameras    each view's camera to world after line-up (16 numbers, the axes it was given in)
//   heldOut    mean absolute difference on the held-out views (0 to 1, on grey), or null if none is held out
// Progress (onProgress): { step, steps, loss, heldOut, stepsPerSecond, seconds, preview? }
//   preview: the fit seen from view options.preview, as { width, height, data } RGBA, when that option is set.

const VERSION = 3;
export const OBJECTS = ["robot", "chair", "mug", "lamp", "cactus", "vehicle"];

export const DEFAULTS = Object.freeze({
  size: 96, gaussians: 4000, steps: 1500, shDegree: 1, lineUp: true, exposure: true, holdEvery: 8, seed: 1,
  ssim: 0.2, progressEvery: 250,
});

/** Load trainer.wasm (by default the one beside this file; or give a URL, its bytes or a WebAssembly.Module). */
export async function loadTrainer(source = new URL("./trainer.wasm", import.meta.url)) {
  let instance;
  if (source instanceof WebAssembly.Module) instance = await WebAssembly.instantiate(source, {});
  else {
    let bytes = source;
    if (!(source instanceof ArrayBuffer || ArrayBuffer.isView(source))) {
      const response = await fetch(source);
      if (!response.ok) throw new Error(`trainer.wasm: HTTP ${response.status}`);
      bytes = await response.arrayBuffer();
    }
    ({ instance } = await WebAssembly.instantiate(bytes, {}));
  }
  if (instance.exports.sw_version() !== VERSION) throw new Error("trainer.wasm is not the version this module expects");
  return new Trainer(instance.exports);
}

const pause = () => new Promise((resolve) => setTimeout(resolve, 0));
const aborted = (signal) => signal.reason ?? new DOMException("The fit was stopped.", "AbortError");

class Trainer {
  #x;
  #busy = false;
  constructor(exports) {
    this.#x = exports;
  }
  // Copies out of the module's memory. Call the export first: a call can grow the memory, which detaches
  // views made before it.
  #u8(ptr, n) {
    return new Uint8ClampedArray(this.#x.memory.buffer, ptr, n).slice();
  }
  #f32(ptr, n) {
    return Array.from(new Float32Array(this.#x.memory.buffer, ptr, n));
  }
  async #exclusive(job) {
    if (this.#busy) throw new Error("This trainer is busy; load another one to run two at once.");
    this.#busy = true;
    try {
      return await job();
    } finally {
      this.#busy = false;
    }
  }

  /** A built-in object's 32 views in train()'s input form: instant examples and tests. */
  async example({ object = "robot", seed = 1, size = 96, roughCameras = true, exposure = true, shadow = false } = {}) {
    const index = OBJECTS.indexOf(object);
    if (index < 0) throw new RangeError(`example: object is one of ${OBJECTS.join(", ")}`);
    return this.#exclusive(async () => {
      const x = this.#x;
      const n = x.sw_scene(seed, size, index);
      for (let k = 0; k < n; k++) {
        x.sw_scene_step();
        if (k % 4 === 3) await pause();
      }
      const views = [];
      for (let k = 0; k < n; k++) {
        const data = this.#u8(x.sw_example(k, (exposure ? 1 : 0) | (shadow ? 4 : 0)), 4 * size * size);
        const heldOut = this.#f32(x.sw_view_info(k), 1)[0] === 1;
        const c = this.#f32(x.sw_example_camera(k, roughCameras ? 1 : 0), 20);
        views.push({ image: { width: size, height: size, data }, camera: { toWorld: c.slice(0, 16), focal: [c[16], c[17]], centre: [c[18], c[19]] }, heldOut });
      }
      return views;
    });
  }

  /** Fit Gaussians to the views. Options: DEFAULTS, plus onProgress, preview (a view index) and signal. */
  async train(views, options = {}) {
    const o = { ...DEFAULTS, ...options };
    if (!Array.isArray(views) || views.length < 2) throw new TypeError("train: give at least two views");
    return this.#exclusive(async () => {
      const x = this.#x;
      const autoHold = o.holdEvery > 0 && views.length >= 2 * o.holdEvery;
      x.sw_input_clear();
      views.forEach((v, k) => {
        const { width, height, rgba } = toRGBA(v.image, k);
        const cam = cameraIn(v.camera, width, height, k);
        const held = v.heldOut ?? (autoHold && k % o.holdEvery === 0);
        const p = x.sw_buffer(rgba.length);
        new Uint8Array(x.memory.buffer, p, rgba.length).set(rgba);
        const q = x.sw_floats();
        new Float32Array(x.memory.buffer, q, 20).set(cam);
        if (!x.sw_input_add(width, height, held ? 1 : 0)) throw new Error(`train: view ${k} is not usable`);
      });
      const flags = (o.exposure ? 8 : 0) | (o.lineUp ? 16 : 0);
      if (!x.sw_input_start(o.size, o.seed, o.gaussians, o.shDegree, flags, o.steps, o.ssim)) throw new Error("train: no view is left to train on");
      const size = Math.max(16, Math.min(512, o.size | 0));
      const t0 = performance.now();
      let step = 0, loss = 0, next = o.progressEvery;
      const report = () => {
        if (!o.onProgress) return;
        const seconds = (performance.now() - t0) / 1000;
        const held = x.sw_held_out();
        const p = { step, steps: o.steps, loss, heldOut: held < 0 ? null : held, stepsPerSecond: step / seconds, seconds };
        if (Number.isInteger(o.preview)) p.preview = { width: size, height: size, data: this.#u8(x.sw_input_view(o.preview), 4 * size * size) };
        o.onProgress(p);
      };
      report();
      while (step < o.steps) {
        if (o.signal?.aborted) throw aborted(o.signal);
        const until = performance.now() + 50;
        while (step < o.steps && step < next && performance.now() < until) {
          const n = Math.min(5, o.steps - step, next - step);
          loss = x.sw_train(n);
          step += n;
        }
        if (step >= next || step >= o.steps) {
          report();
          next = step + o.progressEvery;
        }
        await pause();
      }
      const seconds = (performance.now() - t0) / 1000;
      const held = x.sw_held_out();
      const ptr = x.sw_export();
      const ply = new Uint8Array(x.memory.buffer, ptr, x.sw_file_len()).slice();
      const cameras = views.map((v, k) => cameraOut(this.#f32(x.sw_input_camera(k), 16), v.camera.axes));
      return { ply, gaussians: readPly(ply), cameras, heldOut: held < 0 ? null : held, steps: step, seconds };
    });
  }
}

function toRGBA(image, k) {
  const { width, height } = image ?? {};
  if (!(width > 0 && height > 0)) throw new TypeError(`view ${k}: image needs width and height`);
  const n = width * height;
  if (image.data) {
    if (image.data.length !== 4 * n) throw new TypeError(`view ${k}: data must be width x height RGBA bytes`);
    return { width, height, rgba: image.data };
  }
  if (!image.rgb || image.rgb.length !== 3 * n || !image.mask || image.mask.length !== n) throw new TypeError(`view ${k}: give data (RGBA) or rgb and mask`);
  const rgba = new Uint8Array(4 * n);
  for (let i = 0; i < n; i++) {
    rgba[4 * i] = image.rgb[3 * i];
    rgba[4 * i + 1] = image.rgb[3 * i + 1];
    rgba[4 * i + 2] = image.rgb[3 * i + 2];
    rgba[4 * i + 3] = image.mask[i];
  }
  return { width, height, rgba };
}

// OpenGL axes to OpenCV ones and back: the camera's y and z columns change sign.
const flipYZ = (m) => m.map((v, i) => (i % 4 === 1 || i % 4 === 2) && i < 12 ? -v : v);

function cameraIn(camera, width, height, k) {
  const c = camera ?? {};
  let m = Array.from(c.toWorld ?? []);
  if (m.length === 12) m = m.concat([0, 0, 0, 1]);
  if (m.length !== 16) throw new TypeError(`view ${k}: camera.toWorld needs 16 (or 12) numbers`);
  if (c.axes === "opengl") m = flipYZ(m);
  else if (c.axes !== undefined && c.axes !== "opencv") throw new TypeError(`view ${k}: camera.axes is "opencv" or "opengl"`);
  let fx, fy;
  if (c.focal !== undefined) [fx, fy] = Array.isArray(c.focal) ? c.focal : [c.focal, c.focal];
  else if (c.fovDegrees > 0) fx = fy = (height / 2) / Math.tan((c.fovDegrees * Math.PI) / 360);
  else throw new TypeError(`view ${k}: camera needs focal or fovDegrees`);
  const [cx, cy] = c.centre ?? [width / 2, height / 2];
  return Float32Array.from([...m, fx, fy, cx, cy]);
}

const cameraOut = (m, axes) => (axes === "opengl" ? flipYZ(m) : m);

/**
 * Rough cameras going round a point, for views made by turning round an object (as a video model's orbit):
 * count cameras, the first at startDegrees, each turnDegrees / count further, all at one elevation and
 * distance, looking at target. The world's y axis is up. OpenCV axes.
 */
export function orbitCameras({ count, distance = 4, elevationDegrees = 15, fovDegrees = 40, startDegrees = 0, turnDegrees = 360, target = [0, 0, 0] }) {
  const rad = Math.PI / 180;
  const cameras = [];
  for (let k = 0; k < count; k++) {
    const az = (startDegrees + (turnDegrees * k) / count) * rad, el = elevationDegrees * rad;
    const eye = [target[0] + distance * Math.cos(el) * Math.cos(az), target[1] + distance * Math.sin(el), target[2] + distance * Math.cos(el) * Math.sin(az)];
    const f = norm([target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]]);
    const right = norm(cross(f, [0, 1, 0]));
    const down = cross(f, right);
    cameras.push({ toWorld: [right[0], down[0], f[0], eye[0], right[1], down[1], f[1], eye[1], right[2], down[2], f[2], eye[2], 0, 0, 0, 1], fovDegrees });
  }
  return cameras;
}
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a) => { const l = Math.hypot(...a) || 1; return a.map((v) => v / l); };

/**
 * A standard 3D Gaussian splatting .ply (binary, little-endian, float properties) as arrays: positions (3 per
 * Gaussian), scales (3, as sizes, not logs), rotations (4, w x y z, unit), opacities (0 to 1), dc (3, the
 * colour's spherical harmonic of degree 0, as stored) and rest (the higher degrees, channel by channel, as stored).
 */
export function readPly(bytes) {
  const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const end = indexOfText(u8, "end_header\n");
  if (end < 0) throw new Error("readPly: no PLY header");
  const header = new TextDecoder().decode(u8.subarray(0, end));
  if (!header.startsWith("ply\n") || !header.includes("format binary_little_endian 1.0")) throw new Error("readPly: not a binary little-endian PLY");
  const count = Number(/element vertex (\d+)/.exec(header)?.[1] ?? NaN);
  const props = [...header.matchAll(/^property (\w+) (\w+)$/gm)].map((m) => [m[1], m[2]]);
  if (!(count >= 0) || props.some(([t]) => t !== "float")) throw new Error("readPly: expected float vertex properties");
  const names = props.map(([, n]) => n);
  const stride = names.length;
  const body = new DataView(u8.buffer, u8.byteOffset + end + "end_header\n".length, count * stride * 4);
  const col = (name) => {
    const i = names.indexOf(name);
    if (i < 0) throw new Error(`readPly: no ${name}`);
    return i;
  };
  const restNames = names.filter((n) => n.startsWith("f_rest_"));
  const pick = (cols, f = (v) => v) => {
    const out = new Float32Array(count * cols.length);
    for (let g = 0; g < count; g++) for (let j = 0; j < cols.length; j++) out[g * cols.length + j] = f(body.getFloat32((g * stride + cols[j]) * 4, true));
    return out;
  };
  const rotations = pick(["rot_0", "rot_1", "rot_2", "rot_3"].map(col));
  for (let g = 0; g < count; g++) {
    const q = rotations.subarray(4 * g, 4 * g + 4);
    const l = Math.hypot(...q) || 1;
    for (let j = 0; j < 4; j++) q[j] /= l;
  }
  return {
    count,
    positions: pick(["x", "y", "z"].map(col)),
    scales: pick(["scale_0", "scale_1", "scale_2"].map(col), Math.exp),
    rotations,
    opacities: pick([col("opacity")], (v) => 1 / (1 + Math.exp(-v))),
    dc: pick(["f_dc_0", "f_dc_1", "f_dc_2"].map(col)),
    rest: pick(restNames.map(col)),
    shDegree: Math.round(Math.sqrt(restNames.length / 3 + 1)) - 1,
  };
}

function indexOfText(u8, text) {
  const t = new TextEncoder().encode(text);
  const limit = Math.min(u8.length, 1 << 16);
  outer: for (let i = 0; i + t.length <= limit; i++) {
    for (let j = 0; j < t.length; j++) if (u8[i + j] !== t[j]) continue outer;
    return i;
  }
  return -1;
}

/**
 * train() in a new Web Worker (module worker beside this file), so the calling thread stays free. Takes the
 * same views and options; onProgress is called with the worker's progress and signal stops the worker.
 */
export function trainInWorker(views, { onProgress, signal, ...options } = {}) {
  return new Promise((resolve, reject) => {
    const worker = new Worker(new URL("./splatweave-worker.js", import.meta.url), { type: "module" });
    const finish = () => {
      worker.terminate();
      signal?.removeEventListener("abort", stop);
    };
    const stop = () => {
      finish();
      reject(aborted(signal));
    };
    if (signal?.aborted) return stop();
    signal?.addEventListener("abort", stop);
    worker.onmessage = ({ data }) => {
      if (data.type === "progress") onProgress?.(data.progress);
      else if (data.type === "done") {
        finish();
        resolve(data.result);
      } else if (data.type === "error") {
        finish();
        reject(Object.assign(new Error(data.message), { name: data.name }));
      }
    };
    worker.onerror = (e) => {
      finish();
      reject(new Error(e.message || "The trainer's worker failed to start."));
    };
    worker.postMessage({ type: "train", views, options: { ...options, wantProgress: !!onProgress } });
  });
}
