// Phase 1 test worker: drives the platform's store and model manager (web/) for test/phase1.js.
import { loadCore } from '../web/core.js';
import { Project, folder, syncHandle } from '../web/store.js';
import { Models, describe } from '../web/models.js';

const corePromise = loadCore();
const post = (m) => self.postMessage(m);
const hex = (b) => Array.from(new Uint8Array(b), (v) => v.toString(16).padStart(2, '0')).join('');
const subtleHex = async (bytes) => hex(await crypto.subtle.digest('SHA-256', bytes)); // independent of the core's

// A stand-in for the run loop: step i reads checkpoint i-1 (for the first, the seed), checks it against the state,
// derives checkpoint i (1 MB) from its hash, writes it atomically, and commits {type: 'step', i, file, sha}. Every
// tenth step also rewrites out/best.json, as a fit exports its current best object.
const reduce = (s, ev) => (ev.type === 'step' ? { done: ev.i + 1, last: ev.sha, files: { ...s.files, [ev.file]: ev.sha } } : s);

function expand(digestHex, bytes) {
  const w = new Uint32Array(bytes / 4);
  let [a, b, c, d] = [0, 8, 16, 24].map((i) => parseInt(digestHex.slice(i, i + 8), 16) | 1);
  for (let i = 0; i < w.length; i++) { // xorshift128
    let t = a ^ (a << 11); a = b; b = c; c = d; d = (d ^ (d >>> 19) ^ t ^ (t >>> 8)) >>> 0; w[i] = d;
  }
  return new Uint8Array(w.buffer);
}

async function run({ project, seed, steps }) {
  const C = await corePromise;
  const p = await Project.open(project, reduce, { initial: { done: 0, last: null, files: {} }, meta: { seed, steps } });
  post({ type: 'opened', done: p.state.done, events: p.events, replayed: p.replayed, torn: p.torn });
  const t0 = performance.now(), from = p.state.done;
  try {
    for (let i = p.state.done; i < steps; i++) {
      const prev = i ? await p.readFile(`work/step-${i - 1}.bin`) : new TextEncoder().encode(`seed:${seed}`);
      if (i && (!prev || C.sha256(prev) !== p.state.last)) throw new Error(`checkpoint ${i - 1} does not match the committed state`);
      const next = expand(C.sha256(prev), 1 << 20), sha = C.sha256(next), file = `work/step-${i}.bin`;
      await p.writeFile(file, next);
      if (i % 10 === 9) await p.writeFile('out/best.json', JSON.stringify({ step: i, sha }));
      await p.commit({ type: 'step', i, file, sha, at: Date.now() });
      post({ type: 'step', i });
    }
    const run_ms = performance.now() - t0, steps_run = steps - from;
    const files = {};
    for (const f of Object.keys(p.state.files)) files[f] = await subtleHex(await p.readFile(f));
    files['out/best.json'] = await subtleHex(await p.readFile('out/best.json'));
    const events = (await p.eventsList()).map(({ at, ...e }) => e);
    post({ type: 'done', state: p.state, files, events, run_ms, steps_run });
  } finally { p.close(); }
}

// Leave half an event at the end of a project's log, as a tab that died mid-append would (the next open must cut it).
async function tear(project) {
  const dir = await folder(await navigator.storage.getDirectory(), `projects/${project}`, false);
  const h = await syncHandle(await dir.getFileHandle('events.jsonl'));
  const half = new TextEncoder().encode('{"type":"step","i":');
  h.write(half, { at: h.getSize() }); h.flush(); h.close();
  return half.length;
}

async function models(allowed) { return Models.open(await corePromise, { allowed }); }

async function listModels() {
  const out = [];
  const walk = async (d, pre) => { for await (const [n, h] of d.entries()) { if (h.kind === 'directory') await walk(h, `${pre}${n}/`); else out.push(`${pre}${n}`); } };
  await walk(await folder(await navigator.storage.getDirectory(), 'models'), '');
  return out.sort();
}

self.onmessage = async ({ data: msg }) => {
  try {
    if (msg.op === 'run') return await run(msg);
    const M = await models(msg.allowed);
    if (msg.op === 'describe') return post({ type: 'describe', screen: { ...describe(msg.m), accepted: await M.accepted(msg.m) } });
    if (msg.op === 'tear') return post({ type: 'torn', bytes: await tear(msg.project) });
    if (msg.op === 'accept') { await M.accept(msg.m); return post({ type: 'accepted', id: msg.m.id }); }
    if (msg.op === 'status') return post({ type: 'status', status: await M.status(msg.m), storage: await M.storage(), files: await listModels() });
    if (msg.op === 'get') {
      const got = await M.get(msg.m, { onProgress: (x) => post({ type: 'progress', id: msg.m.id, ...x }) });
      const dir = await folder(await navigator.storage.getDirectory(), `models/${msg.m.id}`);
      for (const g of got) g.readback_sha256 = await subtleHex(await (await (await dir.getFileHandle(g.file)).getFile()).arrayBuffer());
      return post({ type: 'got', id: msg.m.id, files: got });
    }
    throw new Error(`unknown op ${msg.op}`);
  } catch (e) {
    post({ type: 'error', name: e.name, message: e.message, id: msg.m?.id });
  }
};
