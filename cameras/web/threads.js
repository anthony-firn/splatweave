// The threaded check: cameras-threads.wasm (wasm32-wasip1-threads) in Web Workers that share one memory. Needs
// cross-origin isolation (COOP and COEP) for SharedArrayBuffer. THREADS pool workers are started first and wait; the
// module's thread spawns (rayon's pool) are handed to them through a shared mailbox (worker.js). The driver worker
// streams the frames in (stream.js) and solves; this page only starts the workers and prints the answer in #out.
import { askAdapter } from "./gpusift.js";

const MEMORY = { initial: 1024, maximum: 32768 }; // 64 MiB to 2 GiB, in 64 KiB pages: build.sh links the module so
const MAILBOX_INTS = (slots) => 1 + 3 * slots; // worker.js: the last thread id, then [state, tid, arg] per slot

const out = document.getElementById("out");
const q = new URLSearchParams(location.search);
const THREADS = Number(q.get("threads") || navigator.hardwareConcurrency || 4);
const BATCH = Number(q.get("batch") || THREADS);
const workers = [];
let report;
let pageAdapter;
try {
  if (!crossOriginIsolated) throw new Error("the page is not cross-origin isolated: no SharedArrayBuffer");
  // with gpu, the page's own adapter too: when the driver worker finds none, this says whether the page has one
  if (q.get("gpu") === "1") {
    const { adapter: a, asked } = await askAdapter();
    pageAdapter = a ? { vendor: a.info?.vendor, architecture: a.info?.architecture, asked } : navigator.gpu ? { none: true, asked } : "no navigator.gpu";
  }
  const module = await WebAssembly.compileStreaming(fetch("cameras-threads.wasm"));
  const memory = new WebAssembly.Memory({ ...MEMORY, shared: true });
  const mailbox = new SharedArrayBuffer(4 * MAILBOX_INTS(THREADS));
  report = await new Promise((resolve, reject) => {
    const start = (msg) => {
      const w = new Worker("worker.js", { type: "module" });
      w.onerror = (e) => reject(new Error(`worker: ${e.message}`));
      w.onmessage = (e) => {
        if (e.data.error) reject(new Error(e.data.error));
        else if (e.data.progress) out.dataset.progress = e.data.progress;
        else if (e.data.report) resolve(e.data.report);
      };
      w.postMessage({ ...msg, module, memory, mailbox, slots: THREADS });
      workers.push(w);
    };
    for (let k = 0; k < THREADS; k++) start({ role: "pool", slot: k });
    start({ role: "driver", threads: THREADS, batch: BATCH, gpu: q.get("gpu") === "1", check: q.get("check") === "1",
            timing: q.get("timing") === "1", save: q.get("save") || undefined });
  });
  report.threads = THREADS;
  if (pageAdapter) report.page_adapter = pageAdapter;
} catch (e) {
  report = { error: `${e.name}: ${e.message}`, page_adapter: pageAdapter };
}
for (const w of workers) w.terminate();
out.textContent = JSON.stringify(report);
out.dataset.done = "1";
