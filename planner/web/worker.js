// Runs the Rust planner (planner.wasm) off the page's thread: one weave per message.
let api;
const ready = (async () => {
  const response = await fetch("planner.wasm");
  if (!response.ok) throw new Error(`Could not load the planner (${response.status})`);
  // Byte instantiation also works on static hosts that serve WASM with a generic type.
  const { instance } = await WebAssembly.instantiate(await response.arrayBuffer(), {});
  api = instance.exports;
})();

const copy = (i) => new Uint8Array(api.memory.buffer, api.buf_ptr(i), api.buf_len(i)).slice().buffer;

self.onmessage = async ({ data }) => {
  try {
    await ready;
    const p = data.params;
    const start = performance.now();
    api.weave(p.views, 200, p.link, p.turn, p.roll, p.order, p.cross, p.start, p.seed, p.place, data.record ? 1 : 0);
    const summary = JSON.parse(new TextDecoder().decode(new Uint8Array(api.memory.buffer, api.summary_ptr(), api.summary_len())));
    const bufs = data.record ? [0, 1, 2, 3, 4, 5, 6, 7].map(copy) : [6, 7].map(copy);
    self.postMessage({ id: data.id, summary, bufs, ms: performance.now() - start }, bufs);
  } catch (error) {
    self.postMessage({ id: data.id, error: error.message || String(error) });
  }
};
