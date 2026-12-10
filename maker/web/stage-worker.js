// One ONNX graph on the graphics card (WebGPU), in its own worker, ended when its stage is done: ONNX Runtime does
// not give the card's memory back when a session is released, but ending the worker does. The graph and its
// weights are read from this browser's private storage, never from the network.
//   { type: 'open', folder, file, data: [names] }  -> { type: 'ready', inputs, outputs, ms }
//   { type: 'run', feeds: { name: { type, data, dims } } } -> { type: 'result', outputs: { name: { type, data, dims } } }
import { loadOrt, sessionOptions, stored } from './engine.js';

let session = null, ort = null;

// Half-precision tensors as Float16Array: ONNX Runtime reads a Uint16Array bit-view differently.
const half = (data) => (data instanceof Uint16Array && typeof Float16Array === 'function' ? new Float16Array(data.buffer, data.byteOffset, data.length) : data);

self.onmessage = async ({ data: m }) => {
  try {
    if (m.type === 'open') {
      const t0 = performance.now();
      ort = await loadOrt();
      const graph = await stored(m.folder, m.file);
      const externalData = [];
      for (const name of m.data ?? []) externalData.push({ path: name, data: await stored(m.folder, name) });
      session = await ort.InferenceSession.create(graph, { ...sessionOptions('gpu'), ...(externalData.length ? { externalData } : {}) });
      self.postMessage({ type: 'ready', inputs: session.inputNames, outputs: session.outputNames, ms: performance.now() - t0 });
    } else if (m.type === 'run') {
      const feeds = {};
      for (const [name, f] of Object.entries(m.feeds)) feeds[name] = new ort.Tensor(f.type, f.type === 'float16' ? half(f.data) : f.data, f.dims);
      const out = await session.run(feeds);
      const outputs = {}, transfer = [];
      for (const [name, t] of Object.entries(out)) {
        const data = (await t.getData()).slice();
        outputs[name] = { type: t.type, data: t.type === 'float16' ? half(data) : data, dims: t.dims };
        transfer.push(data.buffer);
        t.dispose?.();
      }
      self.postMessage({ type: 'result', outputs }, transfer);
    }
  } catch (error) {
    self.postMessage({ type: 'error', message: String(error?.message || error) });
  }
};
