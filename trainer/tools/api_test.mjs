// Tests splatweave.js, the trainer's module for other pages, in Node (V8, as in Chrome): the built-in objects'
// pictures go in through the same door as anyone's, in moved, scaled and turned worlds and both camera axes.
//   node tools/api_test.mjs path/to/trainer.wasm [--steps 1500] [--object robot]
import { readFileSync } from "node:fs";
import { loadTrainer, orbitCameras, readPly, DEFAULTS } from "../web/splatweave.js";

const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const bytes = readFileSync(args[0]);
const steps = Number(opt("--steps", 1500)), object = opt("--object", "robot");
const only = opt("--only", "");
const trainer = await loadTrainer(bytes);
let failed = 0;
const check = (ok, what) => { console.log(`${ok ? "ok  " : "FAIL"} ${what}`); if (!ok) failed++; };

// 3 x 3 helpers on row-major 4 x 4 camera-to-world matrices
const rot = (m) => [[m[0], m[1], m[2]], [m[4], m[5], m[6]], [m[8], m[9], m[10]]];
const pos = (m) => [m[3], m[7], m[11]];
const mul = (a, b) => a.map((r) => [0, 1, 2].map((j) => r[0] * b[0][j] + r[1] * b[1][j] + r[2] * b[2][j]));
const T = (a) => [0, 1, 2].map((i) => [0, 1, 2].map((j) => a[j][i]));
const mv = (a, v) => a.map((r) => r[0] * v[0] + r[1] * v[1] + r[2] * v[2]);
const angle = (a, b) => { const m = mul(T(rot(a)), rot(b)); return (Math.acos(Math.min(1, Math.max(-1, (m[0][0] + m[1][1] + m[2][2] - 1) / 2))) * 180) / Math.PI; };
const rodrigues = (w) => { const t = Math.hypot(...w); if (t < 1e-12) return [[1, 0, 0], [0, 1, 0], [0, 0, 1]]; const k = w.map((x) => x / t), c = Math.cos(t), s = Math.sin(t), C = 1 - c; return [[c + k[0] * k[0] * C, k[0] * k[1] * C - k[2] * s, k[0] * k[2] * C + k[1] * s], [k[1] * k[0] * C + k[2] * s, c + k[1] * k[1] * C, k[1] * k[2] * C - k[0] * s], [k[2] * k[0] * C - k[1] * s, k[2] * k[1] * C + k[0] * s, c + k[2] * k[2] * C]]; };
const mat = (r, p) => [r[0][0], r[0][1], r[0][2], p[0], r[1][0], r[1][1], r[1][2], p[1], r[2][0], r[2][1], r[2][2], p[2], 0, 0, 0, 1];
// a world moved: p -> s R p + t (cameras turn with it)
const moveWorld = (m, R, s, t) => mat(mul(R, rot(m)), mv(R, pos(m)).map((v, i) => s * v + t[i]));
const toGL = (m) => m.map((v, i) => ((i % 4 === 1 || i % 4 === 2) && i < 12 ? -v : v));
let seedRng = 7;
const rnd = () => ((seedRng = (seedRng * 1103515245 + 12345) % 2147483648) / 2147483648);
const meanAngle = (cams, truth, trainedOnly) => { let s = 0, n = 0; cams.forEach((c, k) => { if (!trainedOnly[k]) { s += angle(c, truth[k].camera.toWorld); n++; } }); return s / n; };

const truth = await trainer.example({ object, roughCameras: false });
const rough = await trainer.example({ object });
const held = rough.map((v) => v.heldOut);
check(rough.length === 32 && held.filter(Boolean).length === 4, "example: 32 views, 4 held out");

async function run(name, views, options = {}) {
  const log = [];
  const r = await trainer.train(views, { steps, progressEvery: 500, onProgress: (p) => log.push(p), ...options });
  const g = r.gaussians;
  const given = meanAngle(views.map((v) => v.camera.toWorld), truthIn(name), held);
  console.log(JSON.stringify({ name, heldOut: r.heldOut && +r.heldOut.toFixed(4), seconds: +r.seconds.toFixed(1), stepsPerSecond: +(r.steps / r.seconds).toFixed(1), gaussians: g.count, plyBytes: r.ply.length, cameraDegGiven: +given.toFixed(3), cameraDegFitted: +meanAngle(r.cameras, truthIn(name), held).toFixed(3), progress: log.map((p) => [p.step, p.heldOut && +p.heldOut.toFixed(4)]) }));
  return r;
}
// truth cameras in each test's world
const worlds = {};
const truthIn = (name) => worlds[name] ?? truth;

// 1. the plain world, rough cameras, exposures that differ
let base;
if (!only || only === "plain") {
  base = await run("plain", rough);
  const p = readPly(base.ply);
  check(p.count === base.gaussians.count && p.count > 1000, `ply reads back: ${p.count} Gaussians, SH degree ${p.shDegree}`);
  check(p.positions.every(Number.isFinite) && p.scales.every((s) => s > 0) && p.opacities.every((o) => o > 0 && o <= 1), "ply values are finite, sizes positive, opacities in (0, 1]");
  check(base.heldOut > 0 && base.heldOut < 0.08, `held-out ${base.heldOut.toFixed(4)} is a fit`);
}

// 2. the same views in a world turned, scaled by 10 and moved, cameras with OpenGL axes
if (!only || only === "moved") {
  const R = rodrigues([0.3, -1.1, 0.4]), s = 10, t = [5, -2, 1];
  const moved = rough.map((v) => ({ ...v, camera: { ...v.camera, toWorld: toGL(moveWorld(v.camera.toWorld, R, s, t)), axes: "opengl" } }));
  worlds.moved = truth.map((v) => ({ camera: { toWorld: toGL(moveWorld(v.camera.toWorld, R, s, t)) } }));
  const r = await run("moved", moved);
  // compare in OpenCV axes (the angle between two GL cameras equals that between their CV forms)
  if (base) check(Math.abs(r.heldOut - base.heldOut) < 0.15 * base.heldOut, `moved world held-out ${r.heldOut.toFixed(4)} near plain ${base.heldOut.toFixed(4)}`);
  const mean = (g) => [0, 1, 2].map((j) => { let a = 0; for (let i = 0; i < g.count; i++) a += g.positions[3 * i + j]; return a / g.count; });
  if (base) {
    const want = mv(R, mean(base.gaussians)).map((v, i) => s * v + t[i]);
    const got = mean(r.gaussians);
    check(Math.hypot(...got.map((v, i) => v - want[i])) < 0.05 * s * 2, `Gaussians come back in the caller's frame (middle off by ${Math.hypot(...got.map((v, i) => v - want[i])).toFixed(3)} at scale ${s})`);
  }
}

// 3. rougher starts: each trained camera turned a further 3 or 6 degrees about its own centre
for (const extra of [3, 6]) {
  if (only && only !== `rough${extra}`) continue;
  const views = rough.map((v, k) => {
    if (v.heldOut) return v;
    const w = [rnd() - 0.5, rnd() - 0.5, rnd() - 0.5];
    const l = Math.hypot(...w);
    const R = rodrigues(w.map((x) => (x / l) * (extra * Math.PI) / 180));
    const m = v.camera.toWorld;
    return { ...v, camera: { ...v.camera, toWorld: mat(mul(rot(m), R), pos(m)) } };
  });
  await run(`rough${extra}`, views);
}

// 4. RGB and a separate mask; a short run
if (!only || only === "rgb") {
  const views = rough.map((v) => {
    const d = v.image.data, n = d.length / 4, rgb = new Uint8Array(3 * n), mask = new Uint8Array(n);
    for (let i = 0; i < n; i++) { rgb.set(d.subarray(4 * i, 4 * i + 3), 3 * i); mask[i] = d[4 * i + 3]; }
    return { ...v, image: { width: v.image.width, height: v.image.height, rgb, mask } };
  });
  const r = await trainer.train(views, { steps: 200 });
  check(r.heldOut > 0 && r.heldOut < 0.2, `RGB + mask input trains (held-out ${r.heldOut.toFixed(4)} at 200 steps)`);
}

// 5. bad input is refused, and a stop is honoured
if (!only || only === "errors") {
  let msg = "";
  try { await trainer.train([rough[0]], {}); } catch (e) { msg = e.message; }
  check(/at least two/.test(msg), "one view is refused");
  try { await trainer.train(rough.map((v) => ({ ...v, camera: { toWorld: v.camera.toWorld } })), {}); } catch (e) { msg = e.message; }
  check(/focal or fovDegrees/.test(msg), "a camera with no focal length is refused");
  const ac = new AbortController();
  let name = "";
  try { await trainer.train(rough, { steps: 3000, progressEvery: 50, onProgress: (p) => p.step >= 100 && ac.abort(), signal: ac.signal }); } catch (e) { name = e.name; }
  check(name === "AbortError", "a stop ends the fit");
  const orbit = orbitCameras({ count: 8, distance: 4.2, elevationDegrees: 20, fovDegrees: 34 });
  check(orbit.length === 8 && Math.abs(Math.hypot(...pos(orbit[3].toWorld)) - 4.2) < 1e-9, "orbitCameras stand at the distance asked");
}
console.log(failed ? `${failed} failed` : "all passed", JSON.stringify(DEFAULTS));
process.exit(failed ? 1 : 0);
