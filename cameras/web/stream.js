// Streams the frames of data/subset.json into a session of the camera module (`w`: its exports, `memory`: its
// memory): each frame's picture and outline are fetched and copied in, and every `batch` frames the session is
// flushed (features computed, pictures freed), so only a batch of pictures is ever held. Then the solve.
// With `gpu` (a GpuSift, gpusift.js) the features are made on WebGPU, frame by frame; with `opt.compare` as well, the
// module also makes them on the CPU and compares the two (the answer's "gpu"); with `opt.save`, each frame's features
// are PUT to the page's server at save + NAME.bin (the native cache's form, for the native gates on them).
// -> {result, page_ms, memory_mb}; throws on any error.
export async function stream(w, memory, batch, progress, gpu = null, opt = {}) {
  const t0 = performance.now();
  const answer = () => new TextDecoder().decode(new Uint8Array(memory.buffer, w.cam_out_ptr(), w.cam_out_len()).slice());
  const check = (code, what) => {
    if (code !== 0) throw new Error(`${what}: ${answer()}`);
  };
  const put = (bytes) => {
    const p = w.cam_alloc(bytes.length);
    new Uint8Array(memory.buffer, p, bytes.length).set(bytes);
    return p;
  };
  // Files are read into two reused buffers (BYOB reads, slot k), not a new ArrayBuffer each: those are garbage the
  // worker's GC was slow to collect, and they added up to every picture fetched (~360 MB on c5's 574 frames).
  const scratch = [new ArrayBuffer(1 << 20), new ArrayBuffer(1 << 20)];
  const bytes = async (url, k) => {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`${url}: ${r.status}`);
    const reader = r.body.getReader({ mode: "byob" });
    let n = 0;
    for (;;) {
      if (n === scratch[k].byteLength) {
        const b = new ArrayBuffer(2 * n);
        new Uint8Array(b).set(new Uint8Array(scratch[k]));
        scratch[k] = b;
      }
      const { done, value } = await reader.read(new Uint8Array(scratch[k], n));
      if (!value) throw new Error(`${url}: read failed`);
      scratch[k] = value.buffer;
      if (done) break;
      n += value.byteLength;
    }
    return new Uint8Array(scratch[k], 0, n);
  };
  const man = await (await fetch("data/subset.json")).json();
  const m = new TextEncoder().encode(JSON.stringify(man));
  check(w.cam_begin(put(m), m.length), "begin");
  if (gpu && opt.compare) check(w.cam_gpu_check(1), "gpu check");
  // the time a frame takes: the module making its job (next: picture decoded, box, kernels), the GPU's run (gpusift.js
  // run: upload, the passes, the records read back) and the module finishing it (done: sorted, kept, with compare the
  // CPU's features too); save: the features sent to the server (not the page's work)
  const g = { frames: 0, fallback: 0, keypoints: 0, descriptors: 0, next_ms: 0, run_ms: 0, done_ms: 0, save_ms: 0, frame_ms: [] };
  const names = [];
  const flush = async () => {
    if (!gpu) return check(w.cam_flush(), "flush");
    for (;;) {
      const tn = performance.now();
      const code = w.cam_gpu_next();
      if (code === 2) return;
      if (code !== 0) throw new Error(`gpu next: ${answer()}`);
      const job = new Uint8Array(memory.buffer, w.cam_out_ptr(), w.cam_out_len()).slice();
      const t = performance.now();
      g.next_ms += t - tn;
      const recs = await gpu.run(job);
      const td = performance.now();
      g.run_ms += td - t;
      g.frame_ms.push(Math.round((td - t) * 10) / 10);
      g.frames += 1;
      g.keypoints += gpu.last.keypoints;
      g.descriptors += gpu.last.descriptors;
      if (!recs) g.fallback += 1;
      check(recs ? w.cam_gpu_done(put(recs), recs.length) : w.cam_gpu_done(0, 0), "gpu done");
      const i = JSON.parse(answer()).frame;
      const ts = performance.now();
      g.done_ms += ts - td;
      if (opt.save) {
        check(w.cam_frame_features(i), `features of frame ${i}`);
        const body = new Uint8Array(memory.buffer, w.cam_out_ptr(), w.cam_out_len()).slice();
        const r = await fetch(`${opt.save}${names[i]}.bin`, { method: "PUT", body });
        if (!r.ok) throw new Error(`saving frame ${i}: ${r.status}`);
        g.save_ms += performance.now() - ts;
      }
    }
  };
  let fetchMs = 0;
  for (let i = 0; i < man.frames.length; i++) {
    const n = man.frames[i].name;
    names.push(n);
    const tf = performance.now();
    const [png, mask] = await Promise.all([bytes(`data/frames/${n}.png.png`, 0), bytes(`data/frames/${n}.mask.png`, 1)]);
    fetchMs += performance.now() - tf;
    check(w.cam_add(i, put(png), png.length, put(mask), mask.length), `add ${n}`);
    if ((i + 1) % batch === 0) await flush();
    progress(`${i + 1}/${man.frames.length} frames`);
  }
  await flush();
  progress("solving");
  const t1 = performance.now();
  check(w.cam_solve(), "solve");
  const t2 = performance.now();
  return {
    code: 0,
    result: JSON.parse(answer()),
    page_ms: { frames_in: t1 - t0, fetch: fetchMs, solve_call: t2 - t1, total: t2 - t0 },
    memory_mb: memory.buffer.byteLength / 1048576,
    batch,
    gpu: gpu ? { adapter: gpu.info, ...g, timing: gpu.timing?.() } : undefined,
  };
}
