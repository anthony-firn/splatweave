// The trainer page: settings, the live pictures, the view strip and the held-out chart. The fit runs in worker.js.
import { chart } from "./chart.js";

const $ = (id) => document.getElementById(id);
const OBJECTS = ["robot", "chair", "mug", "lamp", "cactus", "vehicle"];
const DEFAULTS = { object: 0, scene: 1, res: 96, exposure: true, camera: true, shadow: false, seed: 1, count: 4000, steps: 1500, sh: 1, fix: true, lineup: true };
const SLOTS = 4;
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const frameMs = () => (reduced.matches ? 2000 : 400);

const ui = {
  status: $("status"), go: $("go"), view: $("view"), viewOut: $("view-out"), info: $("view-info"), thumbs: $("thumbs"),
  givenCap: $("given-cap"), canvases: { fit: $("c-fit"), given: $("c-given"), diff: $("c-diff"), orbit: $("c-orbit") },
  nums: { step: $("n-step"), rate: $("n-rate"), held: $("n-held"), cam: $("n-cam"), exp: $("n-exp") },
};
const plot = chart($("plot"), $("legend"), $("table"));

const st = {
  worker: null, set: null, sceneKey: "", total: 32, drawn: 0, infos: [], view: 13, run: 0, runs: [], current: null,
  state: "loading", // loading | drawing | ready | running | paused | done
  drawStart: 0,
};

function read() {
  const num = (id, lo, hi, d) => {
    const v = Math.round(Number($(id).value));
    return Number.isFinite(v) ? Math.max(lo, Math.min(hi, v)) : d;
  };
  return {
    object: Number($("s-object").value), scene: num("s-scene", 1, 9999, 1), res: Number($("s-res").value), exposure: $("s-exposure").checked, camera: $("s-camera").checked,
    shadow: $("s-shadow").checked, seed: num("s-seed", 1, 9999, 1), count: Number($("s-count").value), steps: Number($("s-steps").value),
    sh: Number($("s-sh").value), fix: $("s-fix").checked, lineup: $("s-lineup").checked,
  };
}

function describe(s) {
  const parts = [];
  if (!s.exposure && !s.camera && !s.shadow) parts.push("clean views");
  else {
    if (!s.exposure) parts.push("same exposure");
    if (!s.camera) parts.push("exact cameras");
    if (s.shadow) parts.push("shadow in outline");
  }
  if (s.exposure && !s.fix) parts.push("no exposure fix");
  if (s.camera && !s.lineup) parts.push("no line-up");
  if (s.object !== DEFAULTS.object) parts.unshift(OBJECTS[s.object]);
  if (s.res !== DEFAULTS.res) parts.push(`${s.res} px`);
  if (s.count !== DEFAULTS.count) parts.push(`${s.count.toLocaleString("en-US")} Gaussians`);
  if (s.steps !== DEFAULTS.steps) parts.push(`${s.steps.toLocaleString("en-US")} steps`);
  if (s.sh !== DEFAULTS.sh) parts.push("one colour each");
  if (s.scene !== DEFAULTS.scene) parts.push(`scene ${s.scene}`);
  if (s.seed !== DEFAULTS.seed) parts.push(`fit seed ${s.seed}`);
  if (s.object !== DEFAULTS.object && parts.length === 1) parts.push("defaults");
  return parts.length ? parts.join(", ") : "defaults";
}

const paint = (canvas, rgba, res) => {
  if (canvas.width !== res) canvas.width = canvas.height = res;
  canvas.getContext("2d").putImageData(new ImageData(rgba, res, res), 0, 0);
};
const blank = (canvas) => canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);

function setButton() {
  const labels = { loading: "Start", drawing: "Start", ready: "Start", running: "Pause", paused: "Resume", done: "Run again" };
  ui.go.textContent = labels[st.state];
  ui.go.disabled = st.state === "loading" || st.state === "drawing";
}

function buildThumbs(total, res) {
  ui.thumbs.replaceChildren();
  for (let k = 0; k < total; k++) {
    const b = document.createElement("button");
    b.type = "button";
    b.dataset.k = k;
    b.setAttribute("aria-label", `View ${k + 1}`);
    b.setAttribute("aria-pressed", String(k === st.view));
    const c = document.createElement("canvas");
    c.width = c.height = res;
    b.appendChild(c);
    ui.thumbs.appendChild(b);
  }
}

function markThumbs() {
  ui.thumbs.querySelectorAll("button").forEach((b) => {
    const k = Number(b.dataset.k);
    const info = st.infos[k];
    b.setAttribute("aria-pressed", String(k === st.view));
    if (info) {
      b.classList.toggle("held", info.held);
      b.setAttribute("aria-label", `View ${k + 1}${info.held ? ", held out" : ""}`);
    }
  });
}

function describeView(k, info) {
  if (!info) return `View ${k + 1}: still being drawn.`;
  const s = st.set;
  const e = Math.round(info.elevation);
  const height = e >= 0 ? `${e} degrees above` : `${-e} degrees below`;
  if (info.held) return `View ${k + 1}, ${height} the horizon, is held out: the fit never trains on it. Its fit is drawn from where its camera really was, at the middle exposure, and compared with the truth.`;
  const bits = [`View ${k + 1}, ${height} the horizon, is trained on.`];
  if (s.exposure) bits.push(`It is drawn at x${info.gain.toFixed(2)} exposure${st.current?.started && s.fix ? `; the fit says x${info.fitGain.toFixed(2)}` : ""}.`);
  if (s.camera && st.current?.started) bits.push(`Its given camera is ${info.camPxGiven.toFixed(1)} px off${s.lineup ? `; lined up, ${info.camPxNow.toFixed(1)} px` : ""}.`);
  if (s.shadow) bits.push(`The shadow adds ${(info.shadow * 100).toFixed(0)}% to its outline.`);
  return bits.join(" ");
}

function showView(k) {
  st.view = Math.max(0, Math.min(st.total - 1, k));
  ui.view.value = st.view;
  ui.viewOut.textContent = `${st.view + 1} of ${st.total}`;
  markThumbs();
  const info = st.infos[st.view];
  ui.givenCap.textContent = info?.held ? "Held out: the truth" : "What the fit is given";
  ui.info.textContent = describeView(st.view, info);
  st.worker.postMessage({ type: "view", view: st.view, panel: 1, frameMs: frameMs() });
}

function newScene() {
  const s = read();
  st.set = s;
  st.sceneKey = `${s.object}/${s.scene}/${s.res}`;
  st.state = "drawing";
  st.drawn = 0;
  st.infos = [];
  st.current = null;
  st.drawStart = performance.now();
  setButton();
  $("export").disabled = true;
  buildThumbs(st.total, s.res);
  Object.values(ui.canvases).forEach(blank);
  ui.status.textContent = `Drawing the views with the ray marcher: 0 of ${st.total}...`;
  st.worker.postMessage({ type: "scene", seed: s.scene, res: s.res, object: s.object });
}

function prepareRun(go) {
  const s = read();
  st.set = s;
  // a run that hardly trained is replaced, not kept on the chart
  if (st.current && (st.current.points.at(-1)?.step ?? 0) < 100) st.runs = st.runs.filter((r) => r !== st.current);
  st.run += 1;
  st.current = { id: st.run, slot: -1, name: `Run ${st.run}: ${describe(s)}`, goal: s.steps, points: [], started: false, settings: s };
  st.runs.push(st.current);
  st.worker.postMessage({
    type: "start", run: st.run, go,
    settings: { seed: s.seed, count: s.count, sh: s.sh, exposure: s.exposure, cameraError: s.camera, shadow: s.shadow, fixExposure: s.fix, lineup: s.lineup, planned: s.steps, goal: s.steps },
  });
  st.state = go ? "running" : "ready";
  setButton();
  $("export").disabled = false;
}

// Give a run that has started training a colour slot; past four runs the oldest leaves the chart.
function slotFor(run) {
  if (run.slot >= 0) return;
  let kept = st.runs.filter((r) => r.slot >= 0);
  while (kept.length >= SLOTS) {
    st.runs = st.runs.filter((r) => r !== kept[0]);
    kept = kept.slice(1);
  }
  const used = new Set(kept.map((r) => r.slot));
  run.slot = [0, 1, 2, 3].find((i) => !used.has(i));
}

function chartRuns() {
  plot.set(st.runs.filter((r) => r.slot >= 0 && r.points.length >= 2));
}

function onMessage({ data: m }) {
  switch (m.type) {
    case "view": {
      st.drawn = m.done;
      const b = ui.thumbs.querySelector(`[data-k="${m.k}"] canvas`);
      if (b) paint(b, m.rgba, st.set.res);
      if (m.k === st.view) paint(ui.canvases.given, m.rgba, st.set.res);
      ui.status.textContent = `Drawing the views with the ray marcher: ${m.done} of ${m.total}...`;
      break;
    }
    case "views-ready": {
      st.infos = m.infos;
      const sec = ((performance.now() - st.drawStart) / 1000).toFixed(1);
      const s = m.stats;
      ui.status.textContent = `${st.total} views drawn in ${sec} s, 4 held out. Press Start.`;
      st.shadow = { mean: s.shadowMean, max: s.shadowMax };
      prepareRun(false);
      showView(st.view);
      break;
    }
    case "started": {
      if (m.run !== st.current?.id) break;
      st.current.started = true;
      st.current.gaussians = m.gaussians;
      break;
    }
    case "frame": {
      if (m.run !== st.current?.id) break;
      const res = st.set.res;
      paint(ui.canvases.fit, m.fit, res);
      paint(ui.canvases.given, m.given, res);
      paint(ui.canvases.diff, m.diff, res);
      paint(ui.canvases.orbit, m.orbit, res);
      const s = m.stats;
      st.infos[m.view] = m.info;
      ui.nums.step.textContent = s.step.toLocaleString("en-US");
      ui.nums.rate.textContent = m.wallMs > 500 ? (m.wallSteps / m.wallMs * 1000).toFixed(1) : "-";
      if (m.trainMs > 500) ui.nums.rate.title = `Training alone: ${(s.step / m.trainMs * 1000).toFixed(1)} steps a second. The rest of the time goes to drawing these pictures and scoring the held-out views.`;
      ui.nums.cam.textContent = st.set.camera ? `${s.camPxGiven.toFixed(2)} to ${s.camPxNow.toFixed(2)} px` : "none";
      ui.nums.exp.textContent = st.set.exposure ? `${(s.expGiven * 100).toFixed(1)} to ${(s.expNow * 100).toFixed(1)}%` : "none";
      if (m.view === st.view) ui.info.textContent = describeView(st.view, m.info);
      break;
    }
    case "score": {
      const run = st.runs.find((r) => r.id === m.run);
      if (!run) break;
      run.points.push({ step: m.step, value: m.value, sec: m.trainMs / 1000 });
      if (run === st.current) ui.nums.held.textContent = m.value.toFixed(4);
      if (run.points.length >= 2) slotFor(run);
      chartRuns();
      break;
    }
    case "paused": {
      if (m.run !== st.current?.id) break;
      st.state = m.reason === "goal" ? "done" : "paused";
      setButton();
      const last = st.current.points.at(-1);
      if (m.reason === "goal") ui.status.textContent = `Run ${st.current.id} finished ${m.step.toLocaleString("en-US")} steps. Held-out difference ${last ? last.value.toFixed(4) : "-"}.`;
      else ui.status.textContent = `Paused at step ${m.step.toLocaleString("en-US")}.`;
      break;
    }
    case "file": {
      const s = st.current?.settings || st.set;
      const name = `splatweave-${OBJECTS[s.object]}-scene${s.scene}-fit${s.seed}-step${m.step}.ply`;
      const url = URL.createObjectURL(new Blob([m.bytes], { type: "application/octet-stream" }));
      const a = document.createElement("a");
      a.href = url;
      a.download = name;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 2000);
      ui.status.textContent = `Saved ${name}: ${m.count.toLocaleString("en-US")} Gaussians, ${Math.round(m.bytes.length / 1000).toLocaleString("en-US")} KB.`;
      break;
    }
    case "error": {
      ui.status.textContent = `Something went wrong: ${m.message}`;
      break;
    }
  }
}

function onGo() {
  if (st.state === "ready") {
    st.worker.postMessage({ type: "go" });
    st.state = "running";
    ui.status.textContent = `Run ${st.current.id} is training.`;
  } else if (st.state === "running") {
    st.worker.postMessage({ type: "pause" });
  } else if (st.state === "paused") {
    st.worker.postMessage({ type: "go" });
    st.state = "running";
    ui.status.textContent = `Run ${st.current.id} is training.`;
  } else if (st.state === "done") {
    prepareRun(true);
    ui.status.textContent = `Run ${st.current.id} is training.`;
  }
  setButton();
}

function onChange() {
  if (st.state === "loading" || st.state === "drawing") {
    // the views being drawn already follow the scene settings; anything else waits for them
    const s = read();
    if (`${s.object}/${s.scene}/${s.res}` !== st.sceneKey) newScene();
    return;
  }
  const s = read();
  if (`${s.object}/${s.scene}/${s.res}` !== st.sceneKey) {
    newScene();
    return;
  }
  const wasRunning = st.state === "running";
  prepareRun(wasRunning);
  showView(st.view);
  ui.status.textContent = wasRunning ? `Settings changed: run ${st.current.id} is training.` : `Settings changed: run ${st.current.id} is ready. Press Start.`;
}

function init() {
  if (!("WebAssembly" in window) || !("Worker" in window)) {
    ui.status.textContent = "This browser has no WebAssembly or workers, so the trainer cannot run here.";
    return;
  }
  st.worker = new Worker(new URL("worker.js", import.meta.url));
  st.worker.onmessage = onMessage;
  st.worker.onerror = (e) => { ui.status.textContent = `The trainer could not start: ${e.message || "worker error"}.`; };
  ui.go.addEventListener("click", onGo);
  $("settings").addEventListener("change", onChange);
  $("settings").addEventListener("submit", (e) => e.preventDefault());
  ui.view.addEventListener("input", () => showView(Number(ui.view.value)));
  ui.thumbs.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (b) showView(Number(b.dataset.k));
  });
  const orbit = () => {
    const az = Number($("o-az").value), el = Number($("o-el").value);
    $("o-az-out").textContent = `${az} degrees`;
    $("o-el-out").textContent = `${el} degrees`;
    st.worker.postMessage({ type: "orbit", az, el });
  };
  $("export").addEventListener("click", () => st.worker.postMessage({ type: "export" }));
  $("o-az").addEventListener("input", orbit);
  $("o-el").addEventListener("input", orbit);
  reduced.addEventListener("change", () => st.worker.postMessage({ type: "pace", frameMs: frameMs() }));
  newScene();
}

init();
