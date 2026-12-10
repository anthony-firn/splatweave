// The page: starts the run's worker and shows what it does. window.__run is for the headless test (tests/run_check.py).
const q = new URLSearchParams(location.search);
const setup = {
  settings: { lattice: +(q.get('lattice') || 300), budget_hours: +(q.get('budget') || 72) },
  stub: { w: 160, h: 90, fail: q.get('fail') ? JSON.parse(q.get('fail')) : [] },
  seed: +(q.get('seed') || 7),
};
const run = (window.__run = { state: 'starting', log: [], opens: [], result: null, events: 0 });
const out = document.getElementById('log');
const say = (s) => { out.textContent = `${s}\n${out.textContent}`.slice(0, 20000); };
const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
worker.onmessage = ({ data: m }) => {
  if (m.kind === 'open') { run.opens.push(m); run.state = 'running'; say(`opened: ${m.events} events (${m.replayed} replayed, ${m.torn} torn bytes cut), ${JSON.stringify(m.adapter)}`); }
  else if (m.kind === 'event') { run.events = m.events; if (m.t !== 'plan') say(`${m.events} ${m.t} ${m.clip || ''} coverage ${(100 * m.coverage).toFixed(1)}%`); }
  else if (m.kind === 'paused') { run.log.push(m); say(`paused: ${m.why}`); }
  else if (m.kind === 'done') { run.result = m; run.state = 'done'; say(`done: ${m.stopped}`); }
  else if (m.kind === 'error') { run.state = 'error'; run.log.push(m.error); say(`error: ${m.error}`); }
};
worker.onerror = (e) => { run.state = 'error'; run.log.push(String(e.message || e)); };
worker.postMessage({ wasm: q.get('wasm') || '/planner/run.wasm', setup, project: q.get('project') || 'stub-run', resume: q.get('resume') !== '0' });
