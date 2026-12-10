// Runs the WebAssembly trainer in Node (the V8 engine, as in Chrome): steps per second and held-out scores.
//   node tools/bench_wasm.mjs path/to/trainer.wasm [--object 0] [--res 96] [--count 4000] [--steps 3000] [--run 1500] [--flags 27]
import { readFileSync } from "node:fs";

const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf(k); return i >= 0 ? Number(args[i + 1]) : d; };
const file = args[0];
const res = opt("--res", 96), count = opt("--count", 4000), steps = opt("--steps", 3000), run = opt("--run", 1500);
const flags = opt("--flags", 1 | 2 | 8 | 16), scene = opt("--scene", 1), seed = opt("--seed", 1), every = opt("--every", 250);
const object = opt("--object", 0); // index in OBJECTS: 0 robot, 1 chair, 2 mug, 3 lamp, 4 cactus, 5 vehicle

const { instance } = await WebAssembly.instantiate(readFileSync(file), {});
const api = instance.exports;
let t = performance.now();
const n = api.sw_scene(scene, res, object);
for (let k = 0; k < n; k++) api.sw_scene_step();
const viewsMs = performance.now() - t;
t = performance.now();
const g = api.sw_start(seed, count, 1, flags, steps, 0.2);
const initMs = performance.now() - t;
const st0 = api.sw_stats(); // before reading the buffer: a call may grow the memory
const s0 = new Float32Array(api.memory.buffer, st0, 14);
console.log(JSON.stringify({ wasm: file, bytes: readFileSync(file).length, object, res, camera_px_given: +s0[5].toFixed(3), camera_deg_given: +s0[4].toFixed(3), exposure_err_given: +s0[8].toFixed(4), shadow_mean: +s0[10].toFixed(4), shadow_max: +s0[11].toFixed(4), views: n, views_s: +(viewsMs / 1000).toFixed(2), init_s: +(initMs / 1000).toFixed(3), gaussians: g, held0: +api.sw_held_out().toFixed(4) }));
let trainMs = 0, done = 0;
while (done < run) {
  const k = Math.min(every, run - done);
  t = performance.now();
  api.sw_train(k);
  trainMs += performance.now() - t;
  done += k;
  const held = api.sw_held_out();
  const ptr = api.sw_stats(); // before reading the buffer: a call may grow the memory
  const s = new Float32Array(api.memory.buffer, ptr, 14);
  console.log(JSON.stringify({ step: done, train_s: +(trainMs / 1000).toFixed(2), steps_per_s: +(done / trainMs * 1000).toFixed(1), held: +held.toFixed(4), camera_px: +s[7].toFixed(3), exposure_err: +s[9].toFixed(4), alive: s[2] }));
}
