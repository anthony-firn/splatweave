// The run in a dedicated worker: the planner's loop (planner.wasm, run::api) on the platform's OPFS project store
// (platform/web/store.js), the stub video model drawing on WebGPU (gpu.js). The state is the fold of the project's
// events, so a reload picks the run up where its last committed event left it.
import { Busy, Project } from '../../../platform/web/store.js';
import { Renderer } from './gpu.js';

const enc = new TextEncoder(), dec = new TextDecoder();
let api;

// (the call that makes room may grow the memory, which detaches the old buffer: the view is made after it)
function put(text) {
  const b = enc.encode(text);
  const at = api.run_in(b.length);
  new Uint8Array(api.memory.buffer, at, b.length).set(b);
}
function got() {
  return dec.decode(new Uint8Array(api.memory.buffer, api.run_out_ptr(), api.run_out_len()));
}
function call(name, text) {
  if (text !== undefined) put(text);
  const r = api[name]();
  const s = got();
  if (r !== 0) throw new Error(`${name}: ${s}`);
  return s;
}

// The fold the store replays with: the planner's own reduce (pure). The state is the planner's state JSON.
function reduce(state, event) {
  if ((state && state.seq) !== api.run_seq() && !(state === null && api.run_seq() === -1)) call('run_load', JSON.stringify(state));
  return JSON.parse(call('run_reduce', JSON.stringify(event)));
}

const post = (m) => self.postMessage(m);

async function open(name, tries = 50) {
  for (let i = 0; ; i++) {
    try {
      return await Project.open(name, reduce, { initial: null, snapshotEvery: 16, meta: { kind: 'run' } });
    } catch (e) {
      if (!(e instanceof Busy) || i >= tries) throw e;
      await new Promise((r) => setTimeout(r, 200)); // (the tab before a reload lets go of its lock a moment later)
    }
  }
}

self.onmessage = async ({ data }) => {
  try {
    const t0 = performance.now();
    const res = await fetch(data.wasm);
    if (!res.ok) throw new Error(`planner.wasm: ${res.status}`);
    ({ instance: { exports: api } } = await WebAssembly.instantiate(await res.arrayBuffer(), {}));
    call('run_setup', JSON.stringify(data.setup));
    const gpu = await Renderer.create();
    const project = await open(data.project);
    post({ kind: 'open', events: project.events, replayed: project.replayed, torn: project.torn, adapter: gpu.info, ms: performance.now() - t0 });
    if (project.state && project.state.seq !== api.run_seq()) call('run_load', JSON.stringify(project.state));
    if (!project.state) await project.commit(JSON.parse(call('run_setup', JSON.stringify(data.setup))));
    const agree = [];
    for (;;) {
      if (project.state.seq !== api.run_seq()) call('run_load', JSON.stringify(project.state));
      const step = JSON.parse(call('run_next'));
      if (step.step === 'done') {
        const out = await project.readFile('out/views.json');
        post({ kind: 'done', events: project.events, stopped: step.stopped, coverage: step.coverage, farthest: step.farthest, clips: step.clips, agree, out: out ? JSON.parse(dec.decode(out)) : null });
        break;
      }
      if (step.step === 'paused') {
        post({ kind: 'paused', why: step.why });
        if (!data.resume) break;
        await project.commit({ t: 'resume' });
        continue;
      }
      let event = step.event;
      if (!event) {
        // the clip: every new frame drawn on the GPU, then judged and placed by the planner
        for (let i = 0; i < step.cams.length; i++) {
          const px = await gpu.render(step.object, step.cams[i], step.w, step.h, step.noise);
          const at = api.run_pic(i, px.length);
          new Uint8Array(api.memory.buffer, at, px.length).set(px);
          if (i === 0) agree.push(api.run_agree(0));
        }
        event = JSON.parse(call('run_observe'));
      }
      await project.commit(event);
      if (event.t === 'fit') await project.writeFile('out/views.json', call('run_out_views'));
      post({ kind: 'event', t: event.t, events: project.events, clips: step.clips, coverage: step.coverage, clip: event.clip });
    }
    project.close();
  } catch (e) {
    post({ kind: 'error', error: String(e && e.stack || e) });
  }
};
