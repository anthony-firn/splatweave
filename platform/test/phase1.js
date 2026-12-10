// Phase 1 test page. tools/phase1_test.py opens it and reads window.__t.
//   ?test=run&project=NAME&seed=N&steps=N     run (or resume) the stand-in run loop
//   ?test=get&ids=a,b&accept=click|none        the licence screen (click: wait for the visitor's Accept), then download
//   ?test=status&ids=a,b                       each model's state, storage and the files under models/
//   ?test=tear&project=NAME                    leave half an event at the end of the project's log
// The manifest comes from /fx/manifest.json; `allowed` (the hosts downloads may use) from the same file.
import { askToKeep } from '../web/models.js';

const P = new URLSearchParams(location.search), T = (window.__t = { state: 'loading', log: [], committed: -1, result: null, errors: [] });
const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
const say = (m) => { T.log.push(m); document.getElementById('log').textContent = T.log.slice(-30).join('\n'); };
const call = (msg, until) => new Promise((resolve) => {
  const on = ({ data }) => {
    if (data.type === 'progress') { T.progress = data; return; }
    if (data.type === 'step') { T.committed = data.i; return; }
    if (data.type === 'opened') { T.opened = data; T.state = 'running'; say(`opened at step ${data.done} (${data.events} events, ${data.replayed} replayed, ${data.torn} torn bytes cut)`); return; }
    if (data.type === 'error' || until.includes(data.type)) { worker.removeEventListener('message', on); resolve(data); }
  };
  worker.addEventListener('message', on);
  worker.postMessage(msg);
});

function licenceScreen(s) { // what the visitor sees before a download; resolves when Accept is pressed
  const d = document.createElement('section');
  d.className = 'licence';
  d.innerHTML = `<h2></h2><p class="for"></p><dl><dt>Licence</dt><dd><a target="_blank" rel="noopener"></a></dd>
    <dt>Source</dt><dd class="src"></dd><dt>Download</dt><dd class="size"></dd></dl><p class="note"></p>
    <button type="button">Accept the licence and download</button>`;
  d.querySelector('h2').textContent = s.name;
  d.querySelector('.for').textContent = s.for;
  const a = d.querySelector('a'); a.textContent = `${s.licence} (${s.spdx})`; a.href = s.licence_url;
  d.querySelector('.src').textContent = s.source;
  d.querySelector('.size').textContent = `${(s.download_bytes / 1e6).toFixed(1)} MB, ${(s.stored_bytes / 1e6).toFixed(1)} MB kept`;
  d.querySelector('.note').textContent = s.refused ? `Not offered: ${s.refused}` : s.note;
  const b = d.querySelector('button'); b.id = `accept-${s.id}`; b.disabled = !!s.refused;
  document.body.append(d);
  return new Promise((r) => b.addEventListener('click', () => { b.disabled = true; r(); }, { once: true }));
}

(async () => {
  try {
    const test = P.get('test');
    if (test === 'run') {
      const r = await call({ op: 'run', project: P.get('project'), seed: +P.get('seed'), steps: +P.get('steps') }, ['done']);
      if (r.type === 'error') throw Object.assign(new Error(r.message), { name: r.name });
      T.result = r; T.state = 'done'; return;
    }
    const man = await (await fetch('/fx/manifest.json', { cache: 'no-store' })).json();
    const byId = Object.fromEntries(man.models.map((m) => [m.id, m])), ids = (P.get('ids') || '').split(',').filter(Boolean);
    const allowed = man.allowed;
    T.state = 'running';
    if (test === 'tear') { T.result = await call({ op: 'tear', project: P.get('project') }, ['torn']); T.state = 'done'; return; }
    if (test === 'status') {
      T.result = {};
      for (const id of ids) T.result[id] = await call({ op: 'status', m: byId[id], allowed }, ['status']);
      T.state = 'done'; return;
    }
    if (test === 'get') {
      T.persisted = await askToKeep(); // the page asks; workers cannot
      T.result = {};
      for (const id of ids) {
        const m = byId[id];
        const s = (await call({ op: 'describe', m, allowed }, ['describe'])).screen;
        T.screen = s;
        if (P.get('accept') === 'click' && !s.refused && !s.accepted) { // the screen, once per licence
          T.waiting = id;
          await licenceScreen(s);
          T.waiting = null;
          const a = await call({ op: 'accept', m, allowed }, ['accepted']);
          if (a.type === 'error') { T.result[id] = a; continue; }
        }
        T.result[id] = await call({ op: 'get', m, allowed }, ['got']);
        say(`${id}: ${T.result[id].type} ${T.result[id].message || ''}`);
      }
      T.state = 'done'; return;
    }
    throw new Error(`unknown test ${test}`);
  } catch (e) {
    T.errors.push(`${e.name}: ${e.message}`); T.state = 'error'; say(`${e.name}: ${e.message}`);
  }
})();
