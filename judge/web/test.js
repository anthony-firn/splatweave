// Runs one network (?model=<folder under /nets/>) on WebGPU and leaves its outputs (base64 float32) and timings in
// window.__t for the test runner (tools/web_test.py), which compares them with the goldens.
import { Net } from './nn.js';

const q = new URLSearchParams(location.search);
const T = (window.__t = { state: 'loading', log: [] });
const log = (m) => { T.log.push(m); document.getElementById('log').textContent += `${m}\n`; };

function b64(a) {
  const u = new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
  let s = '';
  for (let i = 0; i < u.length; i += 0x8000) s += String.fromCharCode.apply(null, u.subarray(i, i + 0x8000));
  return btoa(s);
}

(async () => {
  try {
    // up to 4 asks, 3 s apart: requestAdapter() can return null while the GPU process starts (platform/NOTES.md)
    let ad = null;
    const asked = [];
    for (let k = 0; k < 4 && !ad; k++) {
      if (k) await new Promise((r) => setTimeout(r, 3000));
      const t = performance.now();
      ad = await navigator.gpu.requestAdapter();
      asked.push(Math.round(performance.now() - t));
    }
    T.asked = asked;
    if (!ad) throw new Error(`no WebGPU adapter after ${asked.length} asks`);
    const dev = await ad.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: ad.limits.maxStorageBufferBindingSize, maxBufferSize: ad.limits.maxBufferSize } });
    dev.addEventListener('uncapturederror', (e) => log(`gpu error: ${e.error.message}`));
    const info = ad.info ? { vendor: ad.info.vendor, architecture: ad.info.architecture, description: ad.info.description, device: ad.info.device } : null;
    if (q.get('info')) {
      T.result = { adapter: info, asked, maxBufferMB: Math.round(ad.limits.maxBufferSize / 2 ** 20), maxStorageBindingMB: Math.round(ad.limits.maxStorageBufferBindingSize / 2 ** 20) };
      T.state = 'done';
      return;
    }
    const base = `/nets/${q.get('model')}`;
    const t0 = performance.now();
    const net = await Net.load(dev, base);
    const inputs = {};
    for (const n of Object.keys(net.g.inputs)) inputs[n] = new Float32Array(await (await fetch(`${base}/input-${n}.bin`)).arrayBuffer());
    log(`loaded ${net.g.ops.length} ops in ${(performance.now() - t0).toFixed(0)} ms`);
    const ms = [];
    let act = 0;
    let res;
    for (let k = 0; k < (+q.get('repeat') || 1); k++) {
      res = await net.run(inputs);
      ms.push(res.ms);
      act = res.activationBytes;
      log(`run ${k}: ${res.ms.toFixed(0)} ms`);
    }
    const out = {};
    for (const [n, a] of Object.entries(res.out)) out[n] = b64(a);
    net.destroy();
    T.result = { out, ms, activation_mb: Math.round(act / 2 ** 20), adapter: info };
    T.state = 'done';
  } catch (e) {
    T.result = { error: String((e && e.stack) || e) };
    T.state = 'error';
  }
})();
