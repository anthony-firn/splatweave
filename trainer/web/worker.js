// Runs the Rust trainer (trainer.wasm) off the page's thread. One worker, one thread: the site does not send
// the cross-origin isolation headers that shared memory between threads would need.
let api = null;
const ready = (async () => {
  const response = await fetch("trainer.wasm");
  if (!response.ok) throw new Error(`Could not load the trainer (${response.status})`);
  // Byte instantiation also works on static hosts that serve WASM with a generic type.
  const { instance } = await WebAssembly.instantiate(await response.arrayBuffer(), {});
  api = instance.exports;
})();

const st = {
  res: 0, views: 0, drawing: 0, scene: null, run: 0, running: false, started: false, view: 0, panel: 1,
  stepsGoal: 3000, scoreEvery: 50, frameMs: 400, trainMs: 0, lastFrame: 0, lastScoreStep: -1, chunk: 4,
  goWall: 0, goStep: 0, wallMs: 0, wallSteps: 0, az: 30, el: 20,
};

const f32 = (ptr, n) => Array.from(new Float32Array(api.memory.buffer, ptr, n));
const picture = (ptr) => new Uint8ClampedArray(api.memory.buffer, ptr, st.res * st.res * 4).slice();
const post = (msg, transfer = []) => self.postMessage(msg, transfer);
const stats = () => {
  const s = f32(api.sw_stats(), 14);
  return { step: s[0], loss: s[1], alive: s[2], relocated: s[3], camDegGiven: s[4], camPxGiven: s[5], camDegNow: s[6], camPxNow: s[7],
    expGiven: s[8], expNow: s[9], shadowMean: s[10], shadowMax: s[11], gaussians: s[12], blendsK: s[13] };
};
const viewInfo = (k) => {
  const v = f32(api.sw_view_info(k), 8);
  return { held: v[0] > 0.5, gain: v[1], fitGain: v[2], camPxGiven: v[3], camPxNow: v[4], shadow: v[5], elevation: v[6], azimuth: v[7] };
};

// Draw the views one at a time, so the page can show them arriving and a newer request can cut in.
function drawViews(token) {
  if (token !== st.scene) return;
  const t = performance.now();
  const done = api.sw_scene_step();
  const ms = performance.now() - t;
  const k = done - 1;
  const thumb = picture(api.sw_draw(k, 4));
  post({ type: "view", k, done, total: st.views, ms, info: viewInfo(k), rgba: thumb }, [thumb.buffer]);
  if (done < st.views) setTimeout(() => drawViews(token), 0);
  else post({ type: "views-ready", stats: stats(), infos: Array.from({ length: st.views }, (_, i) => viewInfo(i)) });
}

function frame() {
  if (!st.started) return;
  const fit = picture(api.sw_draw(st.view, 0));
  const given = picture(api.sw_draw(st.view, st.panel));
  const diff = picture(api.sw_draw(st.view, 3));
  const orbit = picture(api.sw_orbit(st.az, st.el));
  const s = stats();
  // steps a second over the time the run has been going, drawing and scoring included
  const ms = st.wallMs + (st.running ? performance.now() - st.goWall : 0);
  const steps = st.wallSteps + (st.running ? s.step - st.goStep : 0);
  post({ type: "frame", run: st.run, view: st.view, fit, given, diff, orbit, stats: s, info: viewInfo(st.view), trainMs: st.trainMs, wallMs: ms, wallSteps: steps },
    [fit.buffer, given.buffer, diff.buffer, orbit.buffer]);
  st.lastFrame = performance.now();
}

function score() {
  const step = stats().step;
  if (step === st.lastScoreStep) return;
  const t = performance.now();
  const value = api.sw_held_out();
  st.lastScoreStep = step;
  post({ type: "score", run: st.run, step, value, ms: performance.now() - t, trainMs: st.trainMs });
}

function go() {
  st.running = true;
  st.goWall = performance.now();
  st.goStep = stats().step;
  loop(st.run);
}

function halt() {
  if (st.running) {
    st.wallMs += performance.now() - st.goWall;
    st.wallSteps += stats().step - st.goStep;
  }
  st.running = false;
}

function loop(run) {
  if (!st.running || run !== st.run) return;
  // Steps in chunks of about 60 ms, so pause, view changes and new settings are answered quickly.
  const t = performance.now();
  const step0 = stats().step;
  let n = Math.min(st.chunk, st.scoreEvery - (step0 % st.scoreEvery), st.stepsGoal - step0);
  if (n > 0) api.sw_train(n);
  const ms = performance.now() - t;
  st.trainMs += ms;
  if (n > 0) st.chunk = Math.max(1, Math.min(40, Math.round(st.chunk * (60 / Math.max(ms, 1)) * 0.5 + st.chunk * 0.5)));
  const step = step0 + Math.max(n, 0);
  if (step % st.scoreEvery === 0) score();
  if (performance.now() - st.lastFrame > st.frameMs) frame();
  if (step >= st.stepsGoal) {
    halt();
    frame();
    post({ type: "paused", run: st.run, reason: "goal", step });
    return;
  }
  setTimeout(() => loop(run), 0);
}

self.onmessage = async ({ data }) => {
  try {
    await ready;
    switch (data.type) {
      case "scene": {
        halt();
        st.started = false;
        st.res = data.res;
        st.views = api.sw_scene(data.seed, data.res, data.object);
        st.scene = Symbol("scene");
        drawViews(st.scene);
        break;
      }
      case "start": {
        halt();
        const p = data.settings;
        const flags = (p.exposure ? 1 : 0) | (p.cameraError ? 2 : 0) | (p.shadow ? 4 : 0) | (p.fixExposure ? 8 : 0) | (p.lineup ? 16 : 0);
        const t = performance.now();
        const n = api.sw_start(p.seed, p.count, p.sh, flags, p.planned, 0.2);
        st.run = data.run;
        st.started = n > 0;
        st.trainMs = 0;
        st.wallMs = 0;
        st.wallSteps = 0;
        st.chunk = 4;
        st.lastScoreStep = -1;
        st.stepsGoal = p.goal;
        post({ type: "started", run: st.run, gaussians: n, ms: performance.now() - t });
        score();
        frame();
        if (data.go) go();
        break;
      }
      case "go": {
        if (!st.started) break;
        if (!st.running) go();
        break;
      }
      case "pause": {
        halt();
        frame();
        post({ type: "paused", run: st.run, reason: "user", step: stats().step });
        break;
      }
      case "view": {
        st.view = data.view;
        st.panel = data.panel;
        st.frameMs = data.frameMs || st.frameMs;
        if (st.started) frame();
        else if (st.views && data.view < api.sw_scene_drawn()) {
          const given = picture(api.sw_draw(st.view, st.panel === 2 ? 2 : 4));
          post({ type: "preview", view: st.view, given, info: viewInfo(st.view) }, [given.buffer]);
        }
        break;
      }
      case "orbit": {
        st.az = data.az;
        st.el = data.el;
        if (st.started) frame();
        break;
      }
      case "export": {
        if (!st.started) break;
        const ptr = api.sw_export(); // call first: it may grow the memory
        const len = api.sw_file_len();
        const bytes = new Uint8Array(api.memory.buffer, ptr, len).slice();
        const head = new TextDecoder().decode(bytes.subarray(0, Math.min(len, 2000)));
        const count = Number((head.match(/element vertex (\d+)/) || [])[1] || 0);
        post({ type: "file", bytes, count, step: stats().step }, [bytes.buffer]);
        break;
      }
      case "pace": {
        st.frameMs = data.frameMs;
        break;
      }
      default:
        throw new Error(`Unknown request ${data.type}`);
    }
  } catch (error) {
    post({ type: "error", message: error.message || String(error) });
  }
};
