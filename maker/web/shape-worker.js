// A rough shape from the cut-out with TripoSR, and views of it drawn from cameras all round, so every view's camera
// is exact. TripoSR's two graphs run on the graphics card (WebGPU) or the processor (WebAssembly); the sampling
// between them and the drawing run here, on the processor. Its frame: z up, the picture seen from +x (as in TripoSR's
// own renderer).
//   { backend, folder, files: { triplane, triplaneData, decoder }, cutout: { width, height, data }, grid, size, cameras }
//   -> { views: [{ image: { width, height, data }, camera }], times, filled }
import { loadOrt, sessionOptions, stored } from './engine.js';

let ort = null;

const RADIUS = 0.87;     // TripoSR's box: the shape lies within [-0.87, 0.87] on every axis
const THRESHOLD = 25;    // TripoSR's density at the surface
const PLANE = 64, FEATURES = 40;

/** TripoSR's input: the object cropped, squared, 0.85 of the frame, on mid grey, 512 x 512, RGB 0..1, channel-first. */
function prepare({ width, height, data }) {
  let x0 = width, y0 = height, x1 = -1, y1 = -1;
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    if (data[4 * (y * width + x) + 3] > 127) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  }
  if (x1 < 0) throw new Error('the cut-out is empty: nothing to make a shape from');
  const side = Math.max(x1 - x0 + 1, y1 - y0 + 1) / 0.85, cx = (x0 + x1 + 1) / 2, cy = (y0 + y1 + 1) / 2;
  const src = new OffscreenCanvas(width, height);
  src.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(data), width, height), 0, 0);
  const S = 512, c = new OffscreenCanvas(S, S), ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(src, cx - side / 2, cy - side / 2, side, side, 0, 0, S, S);
  const px = ctx.getImageData(0, 0, S, S).data, out = new Float32Array(3 * S * S);
  for (let i = 0; i < S * S; i++) {
    const a = px[4 * i + 3] / 255;
    for (let k = 0; k < 3; k++) out[k * S * S + i] = (px[4 * i + k] / 255) * a + 0.5 * (1 - a);
  }
  return out;
}

/** The 120 features of a point (coordinates already divided by RADIUS): the three planes, bilinear, as torch's
 * grid_sample with align_corners=false and zero padding, planes taking (x, y), (x, z), (y, z). */
function features(tri, x, y, z, out, at) {
  const pairs = [x, y, x, z, y, z];
  for (let p = 0; p < 3; p++) {
    const fx = ((pairs[2 * p] + 1) * PLANE - 1) / 2, fy = ((pairs[2 * p + 1] + 1) * PLANE - 1) / 2;
    const ix = Math.floor(fx), iy = Math.floor(fy), wx = fx - ix, wy = fy - iy;
    const base = p * FEATURES * PLANE * PLANE, o = at + p * FEATURES;
    for (let c = 0; c < FEATURES; c++) out[o + c] = 0;
    for (let dy = 0; dy < 2; dy++) {
      const yy = iy + dy;
      if (yy < 0 || yy >= PLANE) continue;
      for (let dx = 0; dx < 2; dx++) {
        const xx = ix + dx;
        if (xx < 0 || xx >= PLANE) continue;
        const w = (dx ? wx : 1 - wx) * (dy ? wy : 1 - wy);
        if (w === 0) continue;
        let k = base + yy * PLANE + xx;
        for (let c = 0; c < FEATURES; c++, k += PLANE * PLANE) out[o + c] += w * tri[k];
      }
    }
  }
}

/** Density and colour on an n x n x n grid over the box, the decoder run in batches. */
async function fillGrid(tri, decoder, n) {
  const total = n * n * n, density = new Float32Array(total), colour = new Float32Array(3 * total);
  const BATCH = 65536, feats = new Float32Array(BATCH * 120), step = 2 / (n - 1);
  for (let start = 0; start < total; start += BATCH) {
    const count = Math.min(BATCH, total - start);
    for (let j = 0; j < count; j++) {
      const i = start + j, ix = i % n, iy = Math.floor(i / n) % n, iz = Math.floor(i / (n * n));
      features(tri, -1 + ix * step, -1 + iy * step, -1 + iz * step, feats, 120 * j);
    }
    const out = await decoder.run({ [decoder.inputNames[0]]: new ort.Tensor('float32', feats.subarray(0, 120 * count), [count, 120]) });
    const d = await out[decoder.outputNames[0]].getData(), col = await out[decoder.outputNames[1]].getData();
    density.set(d.subarray(0, count), start);
    colour.set(col.subarray(0, 3 * count), 3 * start);
  }
  return { density, colour };
}

/** Trilinear lookup in the grid at a point in box units (-RADIUS..RADIUS). */
function lookup(grid, n, x, y, z, channels, out) {
  const s = (n - 1) / (2 * RADIUS);
  const fx = Math.min(n - 1.0001, Math.max(0, (x + RADIUS) * s)), fy = Math.min(n - 1.0001, Math.max(0, (y + RADIUS) * s)), fz = Math.min(n - 1.0001, Math.max(0, (z + RADIUS) * s));
  const ix = fx | 0, iy = fy | 0, iz = fz | 0, wx = fx - ix, wy = fy - iy, wz = fz - iz;
  const i0 = (ix + n * (iy + n * iz)) * channels, sx = channels, sy = n * channels, sz = n * n * channels;
  for (let c = 0; c < channels; c++) {
    const k = i0 + c;
    const a = grid[k] * (1 - wx) + grid[k + sx] * wx, b = grid[k + sy] * (1 - wx) + grid[k + sy + sx] * wx;
    const e = grid[k + sz] * (1 - wx) + grid[k + sz + sx] * wx, f = grid[k + sz + sy] * (1 - wx) + grid[k + sz + sy + sx] * wx;
    out[c] = (a * (1 - wy) + b * wy) * (1 - wz) + (e * (1 - wy) + f * wy) * wz;
  }
  return out[0];
}

/** Draws the shape from one camera (OpenCV axes): first crossing of the surface along each pixel's ray. */
function draw(grid, n, camera, size) {
  const m = camera.toWorld, f = size / 2 / Math.tan((camera.fovDegrees * Math.PI) / 360), half = size / 2;
  const eye = [m[3], m[7], m[11]], img = new Uint8ClampedArray(4 * size * size), one = [0], rgb = [0, 0, 0];
  const h = (2 * RADIUS) / (n - 1) * 0.75;
  for (let py = 0; py < size; py++) for (let px = 0; px < size; px++) {
    const cx = (px + 0.5 - half) / f, cy = (py + 0.5 - half) / f;
    let dx = m[0] * cx + m[1] * cy + m[2], dy = m[4] * cx + m[5] * cy + m[6], dz = m[8] * cx + m[9] * cy + m[10];
    const l = Math.hypot(dx, dy, dz); dx /= l; dy /= l; dz /= l;
    let t0 = 0, t1 = Infinity; // the ray inside the box
    for (const [o, d] of [[eye[0], dx], [eye[1], dy], [eye[2], dz]]) {
      if (Math.abs(d) < 1e-9) { if (Math.abs(o) > RADIUS) t1 = -1; continue; }
      const a = (-RADIUS - o) / d, b = (RADIUS - o) / d;
      t0 = Math.max(t0, Math.min(a, b)); t1 = Math.min(t1, Math.max(a, b));
    }
    if (t1 <= t0) continue;
    let prev = t0, hit = -1;
    for (let t = t0; t <= t1; t += h) {
      if (lookup(grid.density, n, eye[0] + t * dx, eye[1] + t * dy, eye[2] + t * dz, 1, one) > THRESHOLD) { hit = t; break; }
      prev = t;
    }
    if (hit < 0) continue;
    let lo = prev, hi = hit; // refine the crossing
    for (let k = 0; k < 6; k++) {
      const mid = (lo + hi) / 2;
      if (lookup(grid.density, n, eye[0] + mid * dx, eye[1] + mid * dy, eye[2] + mid * dz, 1, one) > THRESHOLD) hi = mid; else lo = mid;
    }
    lookup(grid.colour, n, eye[0] + hi * dx, eye[1] + hi * dy, eye[2] + hi * dz, 3, rgb);
    const o = 4 * (py * size + px);
    img[o] = rgb[0] * 255; img[o + 1] = rgb[1] * 255; img[o + 2] = rgb[2] * 255; img[o + 3] = 255;
  }
  return img;
}

self.onmessage = async ({ data: m }) => {
  const post = (x, t) => self.postMessage(x, t || []);
  const times = {};
  let t = performance.now();
  const lap = (k) => { const now = performance.now(); times[k] = (now - t) / 1000; t = now; };
  try {
    const where = m.backend === 'cpu' ? 'the processor' : 'the graphics card';
    post({ type: 'status', text: `Loading TripoSR on ${where}...` });
    ort = await loadOrt();
    const options = sessionOptions(m.backend);
    const triplane = await ort.InferenceSession.create(await stored(m.folder, m.files.triplane),
      { ...options, externalData: [{ path: m.files.triplaneData, data: await stored(m.folder, m.files.triplaneData) }] });
    const decoder = await ort.InferenceSession.create(await stored(m.folder, m.files.decoder), options);
    lap('load');
    post({ type: 'status', text: `Making the rough shape, on ${where}...` });
    const input = prepare(m.cutout);
    const out = await triplane.run({ [triplane.inputNames[0]]: new ort.Tensor('float32', input, [1, 3, 512, 512]) });
    const tri = (await out[triplane.outputNames[0]].getData()).slice();
    lap('triplane');
    post({ type: 'status', text: `Measuring the shape on a ${m.grid} x ${m.grid} x ${m.grid} grid...` });
    const grid = await fillGrid(tri, decoder, m.grid);
    let filled = 0;
    for (const v of grid.density) if (v > THRESHOLD) filled++;
    lap('grid');
    const views = [];
    for (const [k, camera] of m.cameras.entries()) {
      if (k % 4 === 0) post({ type: 'status', text: `Drawing view ${k + 1} of ${m.cameras.length}...` });
      const data = draw(grid, m.grid, camera, m.size);
      views.push({ image: { width: m.size, height: m.size, data }, camera: { ...camera, axes: 'opencv' } });
    }
    lap('views');
    post({ type: 'result', views, times, filled: filled / grid.density.length }, views.map((v) => v.image.data.buffer));
  } catch (error) {
    post({ type: 'error', message: String(error?.message || error) });
  }
};
