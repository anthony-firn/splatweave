// Splatweave UI: projects, runs followed live, pictures, models, this machine, and the viewer.
// Every text from the server is set with textContent (never parsed as HTML); every request is same-origin.
import { SplatViewer } from './viewer.js';

const main = document.getElementById('main');
let csrf = '';
let live = null;      // the open event stream
let viewer = null;    // the open viewer

// ------------------------------------------------------------------------------------------------- helpers
function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? '' : String(v));
  }
  for (const c of children.flat()) if (c !== null && c !== undefined && c !== false) el.append(c instanceof Node ? c : String(c));
  return el;
}
const enc = encodeURIComponent;
const fileUrl = (name, rel) => `/api/projects/${enc(name)}/file/${rel.split('/').map(enc).join('/')}`;

async function api(path, opts = {}) {
  const r = await fetch(path, { credentials: 'same-origin', ...opts,
    headers: { ...(opts.headers || {}), ...(opts.method && opts.method !== 'GET' ? { 'X-Splatweave-CSRF': csrf } : {}) } });
  if (!r.ok) throw new Error((await r.text()).trim() || `HTTP ${r.status}`);
  return r.json();
}

function minutes(s) {
  if (s === null || s === undefined) return '';
  if (s < 90) return `${Math.round(s)} s left`;
  if (s < 5400) return `${Math.round(s / 60)} min left`;
  return `${(s / 3600).toFixed(1)} h left`;
}
const when = (t) => (t ? new Date(t * 1000).toLocaleString() : '');

function close() {
  if (live) { live.close(); live = null; }
  if (viewer) { viewer.dispose(); viewer = null; }
}

function setNav(name) {
  for (const a of document.querySelectorAll('[data-nav]')) {
    if (a.dataset.nav === name) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current');
  }
}

function show(...nodes) { main.replaceChildren(...nodes.filter((n) => n !== null && n !== undefined && n !== false)); main.focus({ preventScroll: true }); }

// ------------------------------------------------------------------------------------------------- projects
async function projectsPage() {
  setNav('projects');
  const { projects } = await api('/api/projects');
  const cards = projects.map((p) => h('a', { class: 'card link', href: `#/p/${enc(p.name)}` },
    p.picture ? h('img', { class: 'thumb', src: fileUrl(p.name, p.picture), alt: '' }) : null,
    h('h3', {}, p.name),
    p.describe ? h('p', { class: 'muted' }, p.describe) : null,
    h('div', { class: 'row' },
      h('span', { class: 'badge' }, `${p.stages_done} of ${p.stages} stages`),
      p.running.length ? h('span', { class: 'badge run' }, `running: ${p.running.join(', ')}`) : null,
      p.failed.length ? h('span', { class: 'badge bad' }, `failed: ${p.failed.join(', ')}`) : null,
      p.result ? h('span', { class: 'badge ok' }, 'result ready') : null)));
  show(
    h('div', { class: 'head' }, h('div', {}, h('p', { class: 'label' }, 'Projects'),
      h('h1', {}, 'A few words or one picture in, 3D Gaussians out'),
      h('p', { class: 'muted' }, 'Each project is a folder in the workspace. Runs go on where they stopped.'))),
    h('div', { class: 'grid' }, newProjectCard(), ...cards),
    projects.length ? null : h('p', { class: 'muted section' }, 'No projects yet.'));
}

function newProjectCard() {
  const error = h('p', { class: 'error', role: 'alert' });
  const preview = h('img', { class: 'preview', alt: '', hidden: true });
  const file = h('input', { type: 'file', name: 'picture', accept: 'image/png,image/jpeg,image/webp' });
  const name = h('input', { name: 'name', required: true, maxlength: 64, pattern: '[A-Za-z0-9][A-Za-z0-9 _.\\-]*', placeholder: 'e.g. desk-lamp' });
  const describe = h('textarea', { name: 'describe', maxlength: 300, rows: 2, placeholder: 'e.g. a blue ceramic mug with a chipped rim' });
  const quality = h('select', { name: 'quality' }, h('option', { value: 'fast' }, 'fast'), h('option', { value: 'full' }, 'full (slower, sharper)'));
  file.addEventListener('change', () => {
    const f = file.files[0];
    if (!f) return;
    preview.src = URL.createObjectURL(f); preview.hidden = false;
    if (!name.value) name.value = f.name.replace(/\.[^.]+$/, '').replace(/[^A-Za-z0-9 _.-]/g, '-').replace(/^[^A-Za-z0-9]+/, '').slice(0, 60);
  });
  const form = h('form', { class: 'new' },
    h('label', {}, 'What the object is and looks like', describe),
    h('label', {}, 'A picture of it (PNG, JPEG or WebP; without one, a picture is drawn from the words first)', file), preview,
    h('label', {}, 'Project name', name),
    h('label', {}, 'Quality', quality),
    h('button', { class: 'btn primary', type: 'submit' }, 'Make project'), error);
  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    error.textContent = '';
    const f = file.files[0];
    if (!f && !describe.value.trim()) { error.textContent = 'Say what the object is, or choose a picture of it.'; return; }
    const q = new URLSearchParams({ name: name.value.trim(), quality: quality.value });
    if (describe.value.trim()) q.set('describe', describe.value.trim());
    try {
      const p = await api(`/api/projects?${q}`, { method: 'POST', body: f || '', headers: { 'Content-Type': (f && f.type) || 'application/octet-stream' } });
      location.hash = `#/p/${enc(p.name)}`;
    } catch (err) { error.textContent = err.message; }
  });
  return h('div', { class: 'card' }, h('h3', {}, 'New project'), form);
}

// ------------------------------------------------------------------------------------------------- one project
async function projectPage(name) {
  setNav('projects');
  let p = await api(`/api/projects/${enc(name)}`);
  const stagesList = h('ol', { class: 'stages' });
  const log = h('div', { class: 'log', role: 'log', 'aria-live': 'polite' });
  const gallery = h('div', { class: 'gallery' });
  const result = h('div', {});
  const status = h('p', { class: 'muted' });
  const error = h('p', { class: 'error', role: 'alert' });
  const quality = h('select', { 'aria-label': 'Quality' }, h('option', { value: '' }, `quality: ${p.quality || 'fast'}`),
    h('option', { value: 'fast' }, 'fast'), h('option', { value: 'full' }, 'full'));
  const startBtn = h('button', { class: 'btn primary', type: 'button' }, 'Start run');
  const stopBtn = h('button', { class: 'btn', type: 'button' }, 'Stop');
  startBtn.addEventListener('click', async () => {
    error.textContent = '';
    try { await api(`/api/projects/${enc(name)}/run`, { method: 'POST', body: JSON.stringify(quality.value ? { quality: quality.value } : {}), headers: { 'Content-Type': 'application/json' } }); await refresh(); }
    catch (err) { error.textContent = err.message; }
  });
  stopBtn.addEventListener('click', async () => {
    try { await api(`/api/projects/${enc(name)}/stop`, { method: 'POST', body: '{}', headers: { 'Content-Type': 'application/json' } }); await refresh(); }
    catch (err) { error.textContent = err.message; }
  });

  function drawStages() {
    const stages = (p.state && p.state.stages) || {};
    stagesList.replaceChildren(...Object.entries(stages).map(([k, s]) => {
      const pr = s.state === 'done' ? 1 : (typeof s.progress === 'number' ? s.progress : 0);
      const fill = h('i');
      fill.style.width = `${Math.round(pr * 100)}%`; // (set through the DOM: the page's CSP allows no inline styles)
      return h('li', { class: s.state },
        h('span', {}, k), h('span', { class: 'bar', role: 'progressbar', 'aria-valuenow': Math.round(pr * 100), 'aria-valuemin': 0, 'aria-valuemax': 100, 'aria-label': k }, fill),
        h('span', { class: 'mono dim' }, s.state === 'running' ? minutes(s.eta_s) || `${Math.round(pr * 100)}%` : s.state),
        s.msg && s.state !== 'done' ? h('span', { class: 'msg' }, s.msg) : null);
    }));
    status.textContent = p.running.length ? `Running: ${p.running.join(', ')}` : p.failed.length ? `Stopped at: ${p.failed.join(', ')}` : `${p.stages_done} of ${p.stages} stages done`;
    startBtn.disabled = p.running_here; stopBtn.disabled = !p.running_here;
  }
  function drawPictures() {
    gallery.replaceChildren(...p.pictures.slice(0, 240).map((rel) => h('button', { type: 'button', title: rel, onclick: () => zoom(name, rel) },
      h('img', { src: fileUrl(name, rel), alt: rel, loading: 'lazy' }))));
    result.replaceChildren(p.outputs.length
      ? h('div', { class: 'row' }, p.outputs.includes('gaussians.splat') ? h('a', { class: 'btn primary', href: `#/p/${enc(name)}/view` }, 'Open in the viewer') : null,
        ...p.outputs.map((o) => h('a', { class: 'btn small', href: fileUrl(name, `out/${o}`), download: `${name}-${o}` }, `Download ${o}`)))
      : h('p', { class: 'muted' }, 'No result yet. The Gaussians appear here when the run has finished its fit.'));
  }
  let pending = null;
  async function refresh() { p = await api(`/api/projects/${enc(name)}`); drawStages(); drawPictures(); runLog(); }
  function runLog() { if (p.run_failed) error.textContent = `The run stopped with an error. The end of work/ui-run.log:\n${p.run_failed}`; }
  function soon() { if (!pending) pending = setTimeout(async () => { pending = null; try { await refresh(); } catch { /* next event retries */ } }, 1500); }

  show(
    h('div', { class: 'head' }, h('div', {}, h('p', { class: 'label' }, h('a', { href: '#/' }, 'Projects'), ' / ', p.name), h('h1', {}, p.name),
      p.describe ? h('p', { class: 'muted' }, p.describe) : null, status),
      h('div', { class: 'row' }, quality, startBtn, stopBtn)),
    error,
    h('div', { class: 'layout' },
      h('div', { class: 'card' }, p.picture ? h('img', { class: 'thumb', src: fileUrl(name, p.picture), alt: 'The picture this project starts from' }) : null,
        h('h2', {}, 'Stages'), stagesList),
      h('div', { class: 'card' }, h('h2', {}, 'What it is doing'), log)),
    h('section', { class: 'section card' }, h('h2', {}, 'Result'), result),
    h('section', { class: 'section card' }, h('h2', {}, 'Pictures in this project'), gallery));
  drawStages(); drawPictures(); runLog();

  live = new EventSource(`/api/projects/${enc(name)}/events`);
  let lastKey = null, lastLine = null; // (the same message again, with new progress: the line is updated, not repeated)
  live.onmessage = (ev) => {
    let e; try { e = JSON.parse(ev.data); } catch { return; }
    const line = `${new Date((e.t || 0) * 1000).toLocaleTimeString()}  [${e.stage}] ${e.msg}` +
      (typeof e.progress === 'number' ? `  ${Math.round(e.progress * 100)}%` : '') + (e.eta_s ? `  (${minutes(e.eta_s)})` : '');
    const atEnd = log.scrollTop + log.clientHeight >= log.scrollHeight - 4;
    const key = `${e.stage}\u0000${e.msg}`;
    if (key === lastKey && lastLine && lastLine.parentNode === log) lastLine.textContent = line + '\n';
    else { lastLine = document.createTextNode(line + '\n'); log.append(lastLine); lastKey = key; }
    while (log.childNodes.length > 600) log.firstChild.remove();
    if (atEnd) log.scrollTop = log.scrollHeight;
    soon();
  };
}

function zoom(name, rel) {
  const d = document.getElementById('lightbox');
  document.getElementById('lightbox-img').src = fileUrl(name, rel);
  document.getElementById('lightbox-cap').textContent = rel;
  d.showModal();
}

async function viewerPage(name) {
  setNav('projects');
  const canvas = h('canvas', { 'aria-label': `The Gaussians of ${name}; drag to turn, scroll to zoom` });
  const note = h('p', { class: 'muted' }, 'Loading the Gaussians…');
  show(h('div', { class: 'head' }, h('div', {}, h('p', { class: 'label' }, h('a', { href: '#/' }, 'Projects'), ' / ', h('a', { href: `#/p/${enc(name)}` }, name), ' / viewer'),
    h('h1', {}, name), note)),
  h('div', { class: 'viewer' }, canvas, h('span', { class: 'hint' }, 'drag: turn · shift-drag or right-drag: move · wheel: zoom')));
  try {
    const r = await fetch(fileUrl(name, 'out/gaussians.splat'), { credentials: 'same-origin' });
    if (!r.ok) throw new Error('No gaussians.splat in this project yet.');
    viewer = new SplatViewer(canvas, await r.arrayBuffer());
    note.textContent = `${viewer.count.toLocaleString()} Gaussians, drawn by WebGL2 on this computer.`;
  } catch (err) { note.textContent = err.message; }
}

// ------------------------------------------------------------------------------------------------- models, machine
async function modelsPage() {
  setNav('models');
  const m = await api('/api/models');
  const rows = m.models.map((x) => h('tr', {},
    h('td', {}, h('strong', {}, x.id), h('br'), h('span', { class: 'muted' }, x.for || '')),
    h('td', { class: 'mono' }, `${x.gb} GB`),
    h('td', {}, h('a', { href: x.licence_url, rel: 'noreferrer noopener', target: '_blank' }, x.licence), x.restricted ? h('div', { class: 'badge bad' }, 'opt-in only') : null),
    h('td', {}, h('span', { class: `badge ${x.state === 'here' ? 'ok' : ''}` }, x.state), x.default ? h('div', { class: 'dim mono' }, 'default') : null)));
  show(h('div', { class: 'head' }, h('div', {}, h('p', { class: 'label' }, 'Models'), h('h1', {}, 'Open models, downloaded once'),
    h('p', { class: 'muted' }, 'Ungated, with open licences; each file is checked by SHA-256. Kept in ', h('code', {}, m.dir || '?'), '.'))),
  m.error ? h('p', { class: 'error' }, m.error) : null,
  h('div', { class: 'card' }, h('table', {}, h('thead', {}, h('tr', {}, h('th', {}, 'Model'), h('th', {}, 'Size'), h('th', {}, 'Licence'), h('th', {}, 'Here'))), h('tbody', {}, rows))),
  h('p', { class: 'section muted' }, 'Downloads run in a terminal, where each licence is shown before it is accepted: ', h('code', {}, 'splatweave models get --default'),
    '. To keep models elsewhere: ', h('code', {}, 'splatweave models dir PATH'), '.'));
}

async function machinePage() {
  setNav('machine');
  show(h('p', { class: 'muted' }, 'Checking this machine…'));
  const d = await api('/api/doctor');
  const marks = { ok: ['ok', 'ok'], warn: ['note', ''], no: ['no', 'bad'] };
  show(h('div', { class: 'head' }, h('div', {}, h('p', { class: 'label' }, 'This machine'), h('h1', {}, 'What will and will not work'),
    h('p', { class: 'muted' }, 'From ', h('code', {}, 'splatweave doctor'), ' (without starting the GPU; run it in a terminal for the full test).'))),
  h('div', { class: 'card' }, h('ul', { class: 'verdict' }, d.verdict.map(([lvl, text]) => h('li', {}, h('span', { class: `badge ${marks[lvl][1]}` }, marks[lvl][0]), h('span', {}, text))))),
  h('div', { class: 'card section' }, h('h2', {}, `Reference times (${d.reference.machine})`),
    h('table', {}, h('tbody', {}, d.reference.times.map(([what, t]) => h('tr', {}, h('td', {}, what), h('td', { class: 'mono' }, t))),
      Object.entries(d.presets || {}).map(([k, v]) => h('tr', {}, h('td', {}, `preset “${k}”: ${v.size}, ${v.steps} steps`), h('td', { class: 'mono' }, `about ${v.clip_minutes} min a clip`)))))));
}

// ------------------------------------------------------------------------------------------------- routing
async function route() {
  close();
  const parts = location.hash.replace(/^#\/?/, '').split('/').map(decodeURIComponent);
  try {
    if (parts[0] === 'p' && parts[1] && parts[2] === 'view') await viewerPage(parts[1]);
    else if (parts[0] === 'p' && parts[1]) await projectPage(parts[1]);
    else if (parts[0] === 'models') await modelsPage();
    else if (parts[0] === 'machine') await machinePage();
    else await projectsPage();
  } catch (err) {
    show(h('p', { class: 'error' }, err.message));
  }
}

document.getElementById('lightbox-close').addEventListener('click', () => document.getElementById('lightbox').close());
window.addEventListener('hashchange', route);
api('/api/session').then((s) => {
  csrf = s.csrf;
  document.getElementById('workspace').textContent = s.workspace;
  route();
}).catch((err) => show(h('p', { class: 'error' }, err.message)));
