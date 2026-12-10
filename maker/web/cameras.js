// Cameras all round the object, in TripoSR's frame (z up), with OpenCV axes (x right, y down, z forward) as the
// trainer takes them; and a small drawing of the Gaussians from any of them, to look at the result.

const RINGS = [[-15, 8], [10, 12], [35, 8], [65, 4]]; // [elevation in degrees, cameras on that ring]

export function sphereCameras({ distance = 2.2, fovDegrees = 40 } = {}) {
  const cameras = [];
  RINGS.forEach(([elevation, count], ring) => {
    for (let k = 0; k < count; k++) cameras.push(lookAt(elevation, (360 * k) / count + ring * 15, distance, fovDegrees));
  });
  return cameras;
}

export function lookAt(elevationDegrees, azimuthDegrees, distance, fovDegrees) {
  const el = (elevationDegrees * Math.PI) / 180, az = (azimuthDegrees * Math.PI) / 180;
  const eye = [distance * Math.cos(el) * Math.cos(az), distance * Math.cos(el) * Math.sin(az), distance * Math.sin(el)];
  const f = unit(eye.map((v) => -v)), right = unit(cross(f, [0, 0, 1])), down = cross(f, right);
  return { toWorld: [right[0], down[0], f[0], eye[0], right[1], down[1], f[1], eye[1], right[2], down[2], f[2], eye[2], 0, 0, 0, 1], fovDegrees, elevationDegrees, azimuthDegrees };
}

const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a) => { const l = Math.hypot(...a) || 1; return a.map((v) => v / l); };

/** The Gaussians (readPly's arrays) seen from a camera: each one's 2D footprint, back to front, colour from its
 * degree-0 spherical harmonic. Small and on the processor: a few thousand Gaussians at a few hundred pixels. */
export function drawGaussians(g, camera, size, background = [238, 240, 244]) {
  const m = camera.toWorld, f = size / 2 / Math.tan((camera.fovDegrees * Math.PI) / 360), c = size / 2;
  const eye = [m[3], m[7], m[11]], items = [];
  for (let i = 0; i < g.count; i++) {
    const p = [g.positions[3 * i] - eye[0], g.positions[3 * i + 1] - eye[1], g.positions[3 * i + 2] - eye[2]];
    const z = m[2] * p[0] + m[6] * p[1] + m[10] * p[2];
    if (z < 0.05) continue;
    const x = m[0] * p[0] + m[4] * p[1] + m[8] * p[2], y = m[1] * p[0] + m[5] * p[1] + m[9] * p[2];
    // covariance R S S R^T in camera space, then the projection's Jacobian
    const [w, qx, qy, qz] = [g.rotations[4 * i], g.rotations[4 * i + 1], g.rotations[4 * i + 2], g.rotations[4 * i + 3]];
    const R = [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - w * qz), 2 * (qx * qz + w * qy),
      2 * (qx * qy + w * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - w * qx),
      2 * (qx * qz - w * qy), 2 * (qy * qz + w * qx), 1 - 2 * (qx * qx + qy * qy)];
    const s = [g.scales[3 * i], g.scales[3 * i + 1], g.scales[3 * i + 2]];
    const W = [m[0], m[4], m[8], m[1], m[5], m[9], m[2], m[6], m[10]]; // world to camera rotation
    const M = mul(W, R).map((v, k) => v * s[k % 3]);                  // W R S
    const cov = [0, 0, 0, 0, 0, 0, 0, 0, 0];
    for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) for (let k = 0; k < 3; k++) cov[3 * a + b] += M[3 * a + k] * M[3 * b + k];
    const J = [f / z, 0, (-f * x) / (z * z), 0, f / z, (-f * y) / (z * z)];
    const t = (r, col) => J[3 * r] * cov[col] + J[3 * r + 1] * cov[3 + col] + J[3 * r + 2] * cov[6 + col];
    const a = t(0, 0) * J[0] + t(0, 1) * J[1] + t(0, 2) * J[2] + 0.3;
    const b = t(0, 0) * J[3] + t(0, 1) * J[4] + t(0, 2) * J[5];
    const d = t(1, 0) * J[3] + t(1, 1) * J[4] + t(1, 2) * J[5] + 0.3;
    const det = a * d - b * b;
    if (det <= 0) continue;
    const colour = [0, 1, 2].map((k) => Math.min(255, Math.max(0, (0.5 + 0.28209479 * g.dc[3 * i + k]) * 255)));
    items.push({ z, u: c + (f * x) / z, v: c + (f * y) / z, ia: d / det, ib: -b / det, id: a / det, r: 3 * Math.sqrt(Math.max(a, d)), o: g.opacities[i], colour });
  }
  items.sort((p, q) => q.z - p.z);
  const out = new Float32Array(3 * size * size);
  for (let k = 0; k < size * size; k++) for (let ch = 0; ch < 3; ch++) out[3 * k + ch] = background[ch];
  for (const it of items) {
    const x0 = Math.max(0, Math.floor(it.u - it.r)), x1 = Math.min(size - 1, Math.ceil(it.u + it.r));
    const y0 = Math.max(0, Math.floor(it.v - it.r)), y1 = Math.min(size - 1, Math.ceil(it.v + it.r));
    for (let py = y0; py <= y1; py++) for (let px = x0; px <= x1; px++) {
      const dx = px + 0.5 - it.u, dy = py + 0.5 - it.v;
      const alpha = Math.min(0.99, it.o * Math.exp(-0.5 * (it.ia * dx * dx + 2 * it.ib * dx * dy + it.id * dy * dy)));
      if (alpha < 1 / 255) continue;
      const k = 3 * (py * size + px);
      for (let ch = 0; ch < 3; ch++) out[k + ch] += alpha * (it.colour[ch] - out[k + ch]);
    }
  }
  const rgba = new Uint8ClampedArray(4 * size * size);
  for (let k = 0; k < size * size; k++) { rgba[4 * k] = out[3 * k]; rgba[4 * k + 1] = out[3 * k + 1]; rgba[4 * k + 2] = out[3 * k + 2]; rgba[4 * k + 3] = 255; }
  return rgba;
}

const mul = (A, B) => {
  const C = new Array(9).fill(0);
  for (let r = 0; r < 3; r++) for (let col = 0; col < 3; col++) for (let k = 0; k < 3; k++) C[3 * r + col] += A[3 * r + k] * B[3 * k + col];
  return C;
};
