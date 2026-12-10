// Opening one ONNX graph of a model in its own worker (stage-worker.js), and reading a model's small files.
import { storedFolder, storedName } from './models.js';

export function openStage(model, graphKey) {
  const graph = model.graphs[graphKey];
  const worker = new Worker(new URL('./stage-worker.js', import.meta.url), { type: 'module' });
  const call = (message, transfer = []) => new Promise((resolve, reject) => {
    worker.onmessage = ({ data }) => (data.type === 'error' ? reject(new Error(data.message)) : resolve(data));
    worker.onerror = (e) => reject(new Error(e.message || 'a model worker failed to start'));
    worker.postMessage(message, transfer);
  });
  return {
    ready: call({ type: 'open', folder: storedFolder(model), file: graph.file, data: graph.data ?? [] }),
    run: (feeds, transfer) => call({ type: 'run', feeds }, transfer).then((m) => m.outputs),
    close: () => worker.terminate(),
  };
}

export async function readStored(model, path, as = 'text') {
  const root = await navigator.storage.getDirectory();
  const dir = await (await root.getDirectoryHandle('models')).getDirectoryHandle(storedFolder(model));
  const file = await (await dir.getFileHandle(storedName(path))).getFile();
  return as === 'text' ? file.text() : new Uint8Array(await file.arrayBuffer());
}

/** Runs a graph once in a fresh worker and ends it, whatever happens. */
export async function runOnce(model, graphKey, feeds, onReady) {
  const stage = openStage(model, graphKey);
  try {
    const ready = await stage.ready;
    onReady?.(ready);
    return await stage.run(feeds);
  } finally {
    stage.close();
  }
}
