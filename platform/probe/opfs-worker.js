// OPFS write and read speed through a synchronous access handle (the way model blocks will be streamed).
// Write is split into: the write() calls into a new file (growing it), the flush(), and a second pass over the same
// bytes (no growth), so a slow figure says where the time goes. The scratch file is the probe's own and is removed.
self.onmessage = async (e) => {
  const mb = e.data.mb, chunk = 16 * 1024 * 1024, n = Math.max(1, Math.round((mb * 1024 * 1024) / chunk));
  const name = 'splatweave-probe.bin';
  try {
    const root = await navigator.storage.getDirectory();
    const fh = await root.getFileHandle(name, { create: true });
    const h = await fh.createSyncAccessHandle();
    const data = new Uint8Array(chunk);
    for (let i = 0; i < chunk; i += 4096) { data[i] = i & 255; data[i + 1] = 1; }
    const calls = [];
    let t0 = performance.now();
    for (let i = 0; i < n; i++) { const c0 = performance.now(); h.write(data, { at: i * chunk }); calls.push(performance.now() - c0); }
    const growMs = performance.now() - t0;
    t0 = performance.now();
    h.flush();
    const flushMs = performance.now() - t0;
    t0 = performance.now();
    for (let i = 0; i < n; i++) h.write(data, { at: i * chunk });
    h.flush();
    const rewriteMs = performance.now() - t0;
    const into = new Uint8Array(chunk);
    t0 = performance.now();
    let sum = 0;
    for (let i = 0; i < n; i++) { h.read(into, { at: i * chunk }); sum += into[4096 * 3 + 1]; }
    const readMs = performance.now() - t0;
    h.close();
    await root.removeEntry(name);
    const bytes = n * chunk, gbps = (ms) => +(bytes / ms / 1e6).toFixed(3);
    calls.sort((a, b) => a - b);
    self.postMessage({ bytes, write_gbps: gbps(growMs + flushMs), grow_ms: Math.round(growMs), flush_ms: Math.round(flushMs),
                       write_call_ms: { min: +calls[0].toFixed(1), median: +calls[calls.length >> 1].toFixed(1), max: +calls[calls.length - 1].toFixed(1) },
                       rewrite_gbps: gbps(rewriteMs), read_gbps: gbps(readMs),
                       note: 'read straight after writing: from the page cache, not cold disk', check: sum });
  } catch (err) {
    self.postMessage({ error: String(err) });
  }
};
