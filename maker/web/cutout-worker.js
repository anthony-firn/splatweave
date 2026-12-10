// The cut-out stage: BiRefNet lite through ONNX Runtime Web, on the graphics card (WebGPU) or the processor
// (WebAssembly). It reads the model from this browser's private storage (never from the network) and the picture from
// the page; the cut-out goes back to the page and nowhere else. One worker per model: ending the worker is what gives
// the graphics card's memory back.
import { loadOrt, sessionOptions, stored } from './engine.js';

const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
const LARGEST = 2048; // longest side of the cut-out handed back

let ort = null;

function input(bitmap, SIZE) {
  const canvas = new OffscreenCanvas(SIZE, SIZE);
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(bitmap, 0, 0, SIZE, SIZE); // stretched to a square, as the model's own preprocessor does
  const rgba = ctx.getImageData(0, 0, SIZE, SIZE).data;
  const n = SIZE * SIZE, out = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 3; c++) out[c * n + i] = (rgba[4 * i + c] / 255 - MEAN[c]) / STD[c];
  }
  return new ort.Tensor('float32', out, [1, 3, SIZE, SIZE]);
}

function cutout(bitmap, logits, SIZE) {
  // The model gives a score per pixel of the square; its sigmoid is the share of the pixel that is the object.
  const n = SIZE * SIZE, matte = new ImageData(SIZE, SIZE);
  let covered = 0;
  for (let i = 0; i < n; i++) {
    const a = 1 / (1 + Math.exp(-logits[i]));
    covered += a;
    matte.data[4 * i + 3] = Math.round(255 * a);
  }
  const scale = Math.min(1, LARGEST / Math.max(bitmap.width, bitmap.height));
  const w = Math.max(1, Math.round(bitmap.width * scale)), h = Math.max(1, Math.round(bitmap.height * scale));
  const square = new OffscreenCanvas(SIZE, SIZE);
  square.getContext('2d').putImageData(matte, 0, 0);
  const sized = new OffscreenCanvas(w, h);
  const sctx = sized.getContext('2d', { willReadFrequently: true });
  sctx.drawImage(square, 0, 0, w, h); // the matte back to the picture's own shape
  const alpha = sctx.getImageData(0, 0, w, h).data;
  const pic = new OffscreenCanvas(w, h);
  const pctx = pic.getContext('2d', { willReadFrequently: true });
  pctx.drawImage(bitmap, 0, 0, w, h);
  const out = pctx.getImageData(0, 0, w, h);
  for (let i = 3; i < out.data.length; i += 4) out.data[i] = alpha[i];
  return { width: w, height: h, rgba: out.data.buffer, covered: covered / n };
}

// Some graphics cards (as offered by the browser) allow fewer buffers per shader than ONNX Runtime's fused operators
// need; then the same model is tried again with fewer graph rewrites, which keeps the operators small.
const LEVELS = ['all', 'basic', 'disabled'];
const tooManyBuffers = (error) => /storage buffers/i.test(String(error?.message || error));

self.onmessage = async ({ data }) => {
  const post = (m, transfer) => self.postMessage({ ...m, id: data.id }, transfer || []);
  let session = null;
  try {
    const t0 = performance.now();
    post({ type: 'status', text: "Reading the model from this browser's storage..." });
    ort = await loadOrt();
    const bytes = await stored(data.folder, data.file);
    const where = data.backend === 'cpu' ? 'the processor' : 'the graphics card';
    const feeds = input(data.bitmap, data.size);
    let logits = null, level = '', loadMs = 0, runMs = 0;
    for (level of data.backend === 'cpu' ? ['all'] : LEVELS) {
      const t1 = performance.now();
      post({ type: 'status', text: `Preparing the model on ${where}...` });
      session = await ort.InferenceSession.create(bytes, sessionOptions(data.backend, level));
      const t2 = performance.now();
      post({ type: 'status', text: `Cutting the object out, on ${where}...` });
      try {
        const result = await session.run({ [session.inputNames[0]]: feeds });
        logits = await result[session.outputNames[0]].getData();
        loadMs += t2 - t1; runMs = performance.now() - t2;
        break;
      } catch (error) {
        await session.release(); session = null;
        if (data.backend === 'cpu' || !tooManyBuffers(error) || level === LEVELS.at(-1)) throw error;
        loadMs += performance.now() - t1;
      }
    }
    const out = cutout(data.bitmap, logits, data.size);
    post({ type: 'result', ...out, level, loadMs, runMs, totalMs: performance.now() - t0 }, [out.rgba]);
  } catch (error) {
    post({ type: 'error', message: String(error.message || error) });
  } finally {
    await session?.release();
  }
};
