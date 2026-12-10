// The planner page: settings -> a weave in a worker -> playback on the sphere, counters, and three schedules compared.
import { createView } from "./view3d.js";
import { createCharts, METRICS } from "./charts.js";
import { SHAPES } from "./shapes.js";

const $ = (id) => document.getElementById(id);
const status = $("status");
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
const KIND = ["growing", "cross-linking", "repairing"];
const SCHEDULES = [
  { key: "s1", name: "Root first, cross-linking and repair (the reference run)", short: "Root first", order: 0, cross: 2 },
  { key: "s2", name: "Coverage first, cross-linking and repair (this lab's own)", short: "Coverage first", order: 1, cross: 2 },
  { key: "s3", name: "Root first, growing clips only", short: "Growing only", order: 0, cross: 0 },
];
const seedsFor = (views) => (views > 320 ? 1 : 3); // (a weave of 560 views takes seconds: one seed there)
const FLAG = { made: 1, root: 2, exists: 64 };

function worker() {
  const w = new Worker(new URL("worker.js", import.meta.url));
  const pending = new Map();
  let id = 0;
  w.onmessage = ({ data }) => {
    const p = pending.get(data.id);
    if (!p) return;
    pending.delete(data.id);
    data.error ? p.reject(new Error(data.error)) : p.resolve(data);
  };
  w.onerror = (e) => {
    for (const p of pending.values()) p.reject(new Error(e.message || "The planner could not start"));
    pending.clear();
  };
  return (params, record) => new Promise((resolve, reject) => {
    const key = ++id;
    pending.set(key, { resolve, reject });
    w.postMessage({ id: key, params, record });
  });
}
let runMain, runCompare;
try {
  runMain = worker();
  runCompare = worker();
} catch (error) {
  status.textContent = `The planner could not start: ${error.message}.`;
}

for (const [value, name] of SHAPES) $("shape").add(new Option(name, value));
const view = createView($("view"), { reducedMotion: reduced, shape: $("shape").value });
$("shape").addEventListener("change", () => view?.setShape($("shape").value));
if (!view) $("nogl").hidden = false;
const charts = createCharts($("charts"));
const legend = $("series-legend");
for (const s of SCHEDULES) {
  const item = document.createElement("span");
  const key = document.createElement("i");
  key.className = `pl-line ${s.key}`;
  item.append(key, document.createTextNode(s.name));
  legend.append(item);
}

const params = () => ({
  views: +$("views").value, link: +$("link").value, turn: +$("turn").value, roll: +$("roll").value, place: +$("place").value,
  order: +$("order").value, cross: +$("cross").value, start: +$("start").value, seed: Math.max(1, Math.min(9999, Math.floor(+$("seed").value || 1))),
});

function clipsOf(words) {
  const out = [];
  for (let i = 0; i < words.length;) {
    const kind = words[i], n = words[i + 1];
    const frames = [];
    for (let j = 0; j < n; j++) { const x = words[i + 2 + j]; frames.push({ v: x & 0x7fffffff, given: x >>> 31 === 1 }); }
    out.push({ kind, frames });
    i += 2 + n;
  }
  return out;
}

function decode({ summary: s, bufs }) {
  const [pos, flags, depth, mark, edges, state, stats, clips] = bufs;
  const run = {
    summary: s, stride: s.stride, steps: s.steps, edgeCount: s.edges,
    pos: new Float32Array(pos), flags: new Uint8Array(flags), depth: new Uint8Array(depth), mark: new Float32Array(mark),
    edges: new Uint32Array(edges), edgeState: new Uint8Array(state), stats: new Float32Array(stats), clips: clipsOf(new Uint32Array(clips)),
  };
  run.maxDepth = 1;
  const o = (run.steps - 1) * run.stride;
  for (let i = 0; i < run.stride; i++) if (run.depth[o + i] !== 255) run.maxDepth = Math.max(run.maxDepth, run.depth[o + i]);
  return run;
}

// ---- settings -------------------------------------------------------------------------------------------------
const outputs = {
  views: (v) => `${v}`, turn: (v) => `${v}°`, roll: (v) => `${v}°`, place: (v) => `${(+v).toFixed(2).replace(/0$/, "")}°`,
  link: (v) => (run ? `${(run.summary.step_deg * v).toFixed(1)}° (${(+v).toFixed(2)} × spacing)` : `${(+v).toFixed(2)} × spacing`),
};
function syncOutputs() { for (const [k, f] of Object.entries(outputs)) $(`${k}-out`).value = f($(k).value); }

let run = null, step = 0, playing = false, firstRun = true, wanted = null, busy = false, compareGen = 0;
let timer = 0;
for (const id of ["views", "link", "turn", "roll", "place", "order", "cross", "start", "seed"]) {
  $(id).addEventListener("input", () => { syncOutputs(); clearTimeout(timer); timer = setTimeout(replan, 250); });
}
$("minutes").addEventListener("input", () => { if (run) { showMetrics(); showComparison(); } });

function replan() {
  wanted = params();
  if (!busy) planNext();
}

async function planNext() {
  if (!wanted || !runMain) return;
  const p = wanted;
  wanted = null;
  busy = true;
  pause();
  status.textContent = `Planning ${p.views} views and weaving the clips…`;
  try {
    const r = await runMain(p, true);
    if (wanted) return; // (newer settings arrived meanwhile: plan those instead)
    run = decode(r);
    syncOutputs();
    view?.setRun(run);
    const s = run.summary;
    $("step").max = String(run.steps - 1);
    const added = s.added_holes + s.added_crossings;
    status.textContent = `Planned in ${r.ms.toFixed(0)} ms on this device: ${s.views} views${added ? `, ${added} more added in holes and at crossings,` : ""} and ${run.clips.length} clips.`;
    showMetrics();
    if (firstRun && !reduced) { setStep(0); play(); }
    else setStep(run.steps - 1);
    firstRun = false;
    compare(p);
  } catch (error) {
    status.textContent = `The planner failed: ${error.message}. Reload to try again.`;
  } finally {
    busy = false;
    if (wanted) planNext();
  }
}

// ---- playback -------------------------------------------------------------------------------------------------
function counts(k) {
  const o = k * run.stride;
  let made = 0, all = 0;
  for (let i = 0; i < run.stride; i++) {
    const f = run.flags[o + i];
    if (!(f & FLAG.exists)) continue;
    all++;
    if (f & FLAG.made) made++;
  }
  return { made, all };
}

function setStep(k) {
  if (!run) return;
  step = Math.max(0, Math.min(run.steps - 1, k));
  $("step").value = String(step);
  $("step-out").value = String(step);
  $("step-tag").textContent = `clip ${step} of ${run.steps - 1}`;
  view?.setStep(step);
  const { made, all } = counts(step);
  const st = run.stats.subarray(step * 4, step * 4 + 4);
  const now = `${made} of ${all} views made · far side ${Math.round(st[1] * 100)}% · linked views ${st[2].toFixed(2)} apart in the toy`;
  if (step === 0) {
    $("clip-line").textContent = `Before the first clip: only the root picture exists. ${now}.`;
    return;
  }
  const clip = run.clips[step - 1];
  const before = (step - 1) * run.stride;
  const held = clip.frames.filter((f) => f.given).length;
  const again = clip.frames.filter((f) => !f.given && run.flags[before + f.v] & FLAG.made).length;
  const fresh = clip.frames.length - held - again;
  const parts = [`${held} held`];
  if (fresh) parts.push(`${fresh} new`);
  if (again) parts.push(`${again} made again`);
  $("clip-line").textContent = `Clip ${step}, ${KIND[clip.kind]}: ${clip.frames.length} views (${parts.join(", ")}) and ${(clip.frames.length - 1) * 3} in-between frames that are thrown away. ${now}.`;
}

let raf = 0, lastT = 0, carry = 0;
function frame(t) {
  raf = 0;
  if (!playing) return;
  if (lastT) carry += ((t - lastT) / 1000) * +$("speed").value;
  lastT = t;
  if (carry >= 1) {
    const n = Math.floor(carry);
    carry -= n;
    setStep(step + n);
    if (step >= run.steps - 1) { pause(); return; }
  }
  raf = requestAnimationFrame(frame);
}
function play() {
  if (!run) return;
  if (step >= run.steps - 1) setStep(0);
  playing = true;
  lastT = 0; carry = 0;
  $("play").textContent = "Pause";
  $("play").setAttribute("aria-pressed", "true");
  if (!raf) raf = requestAnimationFrame(frame);
}
function pause() {
  playing = false;
  $("play").textContent = "Play";
  $("play").setAttribute("aria-pressed", "false");
}
$("play").addEventListener("click", () => (playing ? pause() : play()));
$("back").addEventListener("click", () => { pause(); setStep(step - 1); });
$("next").addEventListener("click", () => { pause(); setStep(step + 1); });
$("step").addEventListener("input", () => { pause(); setStep(+$("step").value); });
$("color-by").addEventListener("change", () => {
  const mark = $("color-by").value === "mark";
  view?.setMode(mark ? "mark" : "depth");
  $("ramp").classList.toggle("mark", mark);
  $("ramp-label").textContent = mark ? "The toy's mark: how far a view sits from its linked neighbors, from half the usual distance to twice it" : "Clips from the root picture, few to many";
});
$("spin").checked = !reduced;
$("spin").addEventListener("change", () => view?.setSpin($("spin").checked));
view?.setSpin(!reduced);
document.addEventListener("themechange", () => view?.themeChanged());
matchMedia("(prefers-color-scheme: light)").addEventListener("change", () => view?.themeChanged());

// ---- counters -------------------------------------------------------------------------------------------------
const pct = (v) => `${Math.round(v * 100)}%`;
function hours(clips) {
  const h = (clips * Math.max(1, +$("minutes").value || 13)) / 60;
  return { h, text: `${h < 10 ? h.toFixed(1) : Math.round(h).toLocaleString("en-US")} hours`, days: `${(h / 24).toFixed(1)} days` };
}
function showMetrics() {
  const s = run.summary, c = s.clips, total = c.grow + c.cross + c.repair;
  const t = hours(total);
  const rows = [
    ["Clips", total.toLocaleString("en-US"), `growing ${c.grow} · cross-linking ${c.cross} · repairing ${c.repair}`],
    ["Clip time, one at a time", t.text, `${t.days} at ${+$("minutes").value || 13} minutes a clip`],
    ["Clips per view", s.clips_per_view[0].toFixed(1), `fewest ${s.clips_per_view[1]}, most ${s.clips_per_view[2]}`],
    ["Given views per clip", s.given_per_clip.toFixed(1), `growing clips: ${s.given_per_grow.toFixed(1)}`],
    ["Views in clips along 2+ directions", pct(s.two_ways), "a view checked from one side only is in fewer"],
    ["Links walked", `${s.links_walked.toLocaleString("en-US")} of ${s.links.toLocaleString("en-US")}`, `${s.links_unwalkable} too rolled to walk`],
    ["Nodes added", String(s.added_holes + s.added_crossings), `in holes ${s.added_holes} · at crossings ${s.added_crossings} · refused ${s.refused}`],
    ["Half the far side made", s.far_half === null ? "never" : `clip ${s.far_half}`, s.far_all === null ? "not all of it is reached" : `all of it by clip ${s.far_all}`],
    ["Usual spacing", `${s.step_deg.toFixed(2)}°`, `links reach ${s.link_deg.toFixed(1)}° · nearest neighbor ${s.nearest_deg[0].toFixed(1)}° to ${s.nearest_deg[2].toFixed(1)}°`],
    ["The toy at the end", `${s.final.disagree.toFixed(2)} apart`, `linked views; ${s.final.drift.toFixed(2)} from the root picture`],
  ];
  if (s.unmade > 0) rows.push(["Views never made", String(s.unmade), "no walkable link reaches them at this roll limit", true]);
  const dl = $("metrics");
  dl.replaceChildren();
  for (const [label, value, note, wide] of rows) {
    const d = document.createElement("div");
    if (wide) d.className = "wide";
    const dt = document.createElement("dt"), dd = document.createElement("dd"), small = document.createElement("small");
    dt.textContent = label;
    dd.textContent = value;
    small.textContent = note;
    dd.append(small);
    d.append(dt, dd);
    dl.append(d);
  }
}

// ---- comparison -----------------------------------------------------------------------------------------------
let results = new Map();
async function compare(p) {
  const g = ++compareGen;
  results = new Map(SCHEDULES.map((s) => [s.key, []]));
  charts.update([]);
  const SEEDS = seedsFor(p.views);
  $("compare-note").textContent = `Three schedules on the plan above, each the mean of ${SEEDS === 1 ? "one seed" : `${SEEDS} seeds`}. They share every setting except the growth order and the cross-referencing. After a schedule finishes, its line carries on dotted: its views no longer change.`;
  $("finding").textContent = `Running the three schedules (0 of ${SEEDS * SCHEDULES.length})…`;
  $("table").replaceChildren();
  let done = 0;
  for (let k = 0; k < SEEDS; k++) {
    for (const s of SCHEDULES) {
      let r;
      try {
        r = await runCompare({ ...p, order: s.order, cross: s.cross, seed: p.seed + k }, false);
      } catch (error) {
        if (g === compareGen) $("finding").textContent = `The comparison failed: ${error.message}.`;
        return;
      }
      if (g !== compareGen) return;
      results.get(s.key).push({ stats: new Float32Array(r.bufs[0]), summary: r.summary });
      done++;
      showComparison(done < SEEDS * SCHEDULES.length ? `Running the three schedules (${done} of ${SEEDS * SCHEDULES.length})…` : null);
    }
  }
}

function meanSeries() {
  const out = [];
  for (const s of SCHEDULES) {
    const runs = results.get(s.key) || [];
    if (!runs.length) continue;
    const lens = runs.map((r) => r.stats.length / 4);
    const L = Math.max(...lens);
    const values = {};
    METRICS.forEach((m, j) => {
      const idx = { far: 1, disagree: 2, drift: 3 }[m.key];
      const v = new Float32Array(L);
      for (let k = 0; k < L; k++) {
        let sum = 0;
        for (let i = 0; i < runs.length; i++) sum += runs[i].stats[Math.min(k, lens[i] - 1) * 4 + idx];
        v[k] = sum / runs.length;
      }
      values[m.key] = v;
      void j;
    });
    const mean = (f) => runs.reduce((a, r) => a + f(r), 0) / runs.length;
    const first = (r, test) => { const n = r.stats.length / 4; for (let k = 0; k < n; k++) if (test(r.stats, k)) return k; return null; };
    const halves = runs.map((r) => first(r, (a, k) => a[k * 4 + 1] >= 0.5));
    const alls = runs.map((r) => first(r, (a, k) => a[k * 4] >= 0.999));
    out.push({
      ...s, values, runs: runs.length, end: mean((r) => r.stats.length / 4 - 1),
      half: halves.includes(null) ? null : halves.reduce((a, b) => a + b, 0) / runs.length,
      all: alls.includes(null) ? null : alls.reduce((a, b) => a + b, 0) / runs.length,
      disagree: mean((r) => r.summary.final.disagree), drift: mean((r) => r.summary.final.drift),
    });
  }
  return out;
}

function showComparison(progress = null) {
  const series = meanSeries();
  charts.update(series);
  const by = Object.fromEntries(series.map((s) => [s.key, s]));
  const r0 = (v) => (v === null ? "never" : String(Math.round(v)));
  if (progress) { $("finding").textContent = progress; }
  else if (by.s1 && by.s2 && by.s3) {
    const n = by.s1.runs;
    $("finding").textContent =
      `With these settings (${n === 1 ? "one seed" : `mean of ${n} seeds`}), half the far side existed after ${r0(by.s1.half)} clips with root first and after ${r0(by.s2.half)} with coverage first. ` +
      `Root first with cross-referencing took ${Math.round(by.s1.end)} clips, against ${Math.round(by.s3.end)} with growing clips only, and left linked views ${by.s1.disagree.toFixed(2)} apart instead of ${by.s3.disagree.toFixed(2)}. ` +
      `Coverage first ended ${by.s2.drift.toFixed(2)} from the root picture, root first ${by.s1.drift.toFixed(2)}. ` +
      `A unit is how far a new view one usual step from its given view wanders.`;
  }
  const table = document.createElement("table");
  const head = table.insertRow();
  for (const t of ["Schedule", "Clips", "Clip time", "Half the far side", "Every view", "Linked views apart", "From the root picture"]) {
    const th = document.createElement("th"); th.textContent = t; head.append(th);
  }
  for (const s of series) {
    const row = table.insertRow();
    for (const v of [s.name, String(Math.round(s.end)), hours(s.end).text, r0(s.half), r0(s.all), s.disagree.toFixed(2), s.drift.toFixed(2)]) row.insertCell().textContent = v;
  }
  $("table").replaceChildren(table);
}

syncOutputs();
replan();
