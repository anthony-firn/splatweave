// ONNX Runtime Web for the maker's workers. Its WebAssembly file is not fetched here: the page downloads it once,
// from the site's CDN, when someone presses Make it, checks its SHA-256 and keeps it in this browser's storage beside
// the models (models.js, RUNTIME). Each worker reads it from there, so ONNX Runtime fetches nothing itself.
// backend 'gpu': WebGPU (the graphics card). 'cpu': WebAssembly on the processor, one thread (this site is not
// cross-origin isolated, so there is no shared memory for more).
import * as ort from './ort/ort.webgpu.bundle.min.js';
import { RUNTIME, storedFolder, storedName } from './models.js';

/** A file the page stored, as bytes. Only the maker's own storage folder is read. */
export async function stored(folder, name) {
  const root = await navigator.storage.getDirectory();
  const dir = await (await root.getDirectoryHandle('models')).getDirectoryHandle(folder);
  return new Uint8Array(await (await (await dir.getFileHandle(storedName(name))).getFile()).arrayBuffer());
}

let ready = null;
export function loadOrt() {
  ready ??= (async () => {
    ort.env.wasm.wasmBinary = await stored(storedFolder(RUNTIME), RUNTIME.files[0][0]);
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;
    ort.env.logLevel = 'error'; // ONNX Runtime's notes (such as which steps run on the processor) stay out of the console
    return ort;
  })();
  return ready;
}

export const sessionOptions = (backend, level = 'all') => ({
  executionProviders: [backend === 'cpu' ? 'wasm' : 'webgpu'], graphOptimizationLevel: level, logSeverityLevel: 3,
});
