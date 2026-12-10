// Reads a Gaussian file (or builds a sample) off the main thread, then keeps the positions and sorts them back to
// front for each new viewpoint. Messages in: {type:'open', file, maxTexture} or {type:'sample', kind, maxTexture};
// {type:'sort', eye, forward, order?}. Out: {type:'loaded', ...} or {type:'error', message}; {type:'sorted', order, ms}
// (the order buffer goes back and forth without copies). Nothing is sent anywhere: the file is read from the disk
// through the browser's File API.
import { inspect, readFile, backToFront, PER_ROW, SH_PER_ROW } from './formats.js';
import { sample, toPly } from './procedural.js';

let positions = null, keys = null, counts = null;

function limits(maxTexture) {
  return { count: PER_ROW * maxTexture, color: SH_PER_ROW * maxTexture };
}

async function open(file, maxTexture) {
  const head = await file.slice(0, 1 << 16).arrayBuffer();
  const info = inspect(file.name, head, file.size), max = limits(maxTexture);
  if (info.count > max.count) throw new Error(`The file has ${info.count.toLocaleString('en-US')} Gaussians; this device can draw ${max.count.toLocaleString('en-US')}.`);
  const color = info.degree > 0 && info.count <= max.color;
  const buffer = await file.arrayBuffer();
  return { set: readFile(file.name, buffer, { color }), name: file.name, bytes: file.size, colorDropped: info.degree > 0 && !color };
}

function build(kind) {
  const buffer = toPly(sample(kind));
  return { set: readFile(`${kind}.ply`, buffer), name: `${kind} example`, bytes: buffer.byteLength, colorDropped: false };
}

self.onmessage = async (event) => {
  const m = event.data;
  if (m.type === 'open' || m.type === 'sample') {
    try {
      positions = null; // let the last file go before reading the next
      const started = performance.now();
      const r = m.type === 'open' ? await open(m.file, m.maxTexture) : build(m.kind);
      const { set } = r;
      positions = set.positions;
      keys = { depth: new Float32Array(set.count), key: new Uint16Array(set.count) };
      counts = new Uint32Array(65536);
      self.postMessage({ type: 'loaded', name: r.name, bytes: r.bytes, colorDropped: r.colorDropped, count: set.count, degree: set.degree,
        data: set.data, sh: set.sh, center: set.center, size: set.size, readMs: performance.now() - started },
      [set.data.tex.buffer, ...(set.sh ? [set.sh.tex.buffer] : [])]);
    } catch (error) {
      self.postMessage({ type: 'error', message: String(error && error.message || error) });
    }
  } else if (m.type === 'sort' && !positions) { // (a file is being read): answer, so the page is never left waiting
    self.postMessage({ type: 'sorted', order: m.order || null, ms: 0, stale: true }, m.order ? [m.order.buffer] : []);
  } else if (m.type === 'sort') {
    const n = positions.length / 3;
    const order = m.order && m.order.length === n ? m.order : new Uint32Array(n);
    const started = performance.now();
    backToFront(positions, m.eye, m.forward, order, keys, counts);
    self.postMessage({ type: 'sorted', order, ms: performance.now() - started }, [order.buffer]);
  }
};
