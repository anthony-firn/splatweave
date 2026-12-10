// The worker trainInWorker() starts (a module worker): one fit, then the page ends it.
import { loadTrainer } from "./splatweave.js";

self.onmessage = async ({ data }) => {
  if (data?.type !== "train") return;
  try {
    const trainer = await loadTrainer();
    const { wantProgress, ...options } = data.options ?? {};
    if (wantProgress) {
      options.onProgress = (p) => self.postMessage({ type: "progress", progress: p }, p.preview ? [p.preview.data.buffer] : []);
    }
    const result = await trainer.train(data.views, options);
    const g = result.gaussians;
    const transfer = [result.ply.buffer, g.positions.buffer, g.scales.buffer, g.rotations.buffer, g.opacities.buffer, g.dc.buffer, g.rest.buffer];
    self.postMessage({ type: "done", result }, transfer);
  } catch (e) {
    self.postMessage({ type: "error", name: e?.name ?? "Error", message: e?.message ?? String(e) });
  }
};
