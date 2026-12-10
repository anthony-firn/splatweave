// The single-thread check: cameras.wasm (no threads) on the page's main thread, the frames streamed in (stream.js),
// their features made on the CPU or, with ?gpu=1, on WebGPU (gpusift.js).
// The answer is printed as JSON in #out; progress is kept in #out's data-progress.
import { stream } from "./stream.js";

const out = document.getElementById("out");
const q = new URLSearchParams(location.search);
const BATCH = Number(q.get("batch") || 1);
let report;
try {
  const { instance } = await WebAssembly.instantiateStreaming(fetch("cameras.wasm"), {
    env: { cam_now: () => performance.now() },
  });
  const w = instance.exports;
  // ?gpu=1: features on WebGPU (gpusift.js); &check=1: compared with the CPU's; &timing=1: the passes timed;
  // &save=PATH: the features sent to the server
  const gpu = q.get("gpu") === "1" ? await (await import("./gpusift.js")).GpuSift.create({ timing: q.get("timing") === "1" }) : null;
  report = await stream(w, w.memory, BATCH, (p) => (out.dataset.progress = p), gpu, { compare: q.get("check") === "1", save: q.get("save") || undefined });
  report.threads = 1;
} catch (e) {
  report = { error: `${e.name}: ${e.message}` };
}
out.textContent = JSON.stringify(report);
out.dataset.done = "1";
