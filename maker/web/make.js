// The maker: a photo of one object (or, where this browser can run the picture model, a few words) in; 3D Gaussians
// out, stage by stage, on this device. Every download needs the visitor's yes, is checked by SHA-256 and kept in the
// browser's own storage. Nothing chosen, typed or made leaves the device, except to the visitor's own computer when
// their phone uses it (pair.js), directly and encrypted.
import { MODELS, RUNTIME, fileUrl, repoUrl, totalBytes, storedFolder, storedName } from './models.js';
import { sphereCameras, lookAt, drawGaussians } from './cameras.js';

const $ = (id) => document.getElementById(id);
const gb = (bytes) => (bytes >= 1e9 ? `${(bytes / 1e9).toFixed(2)} GB` : `${(bytes / 1e6).toFixed(1)} MB`);
const seconds = (s) => (s < 1 ? `${Math.round(s * 1000)} ms` : s < 90 ? `${s.toFixed(1)} s` : `${(s / 60).toFixed(1)} min`);
const el = (tag, props = {}, ...kids) => {
  const e = Object.assign(document.createElement(tag), props);
  for (const k of kids) e.append(k);
  return e;
};
const reduced = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
const VIEW_SIZE = 160, GRID = 128, FIT = { size: 96, gaussians: 4000, steps: 1500 };
const PROTOCOL = 'splatweave-maker/1';
const MAX_PHOTO = 20 << 20;

// A page opened from a computer's "use this computer from your phone" link (#remote=CODE) runs no model itself: it
// sends its photo to that computer and shows what comes back.
// The code is read once, then taken out of the address bar and this page's history entry.
const REMOTE = (() => {
  const c = new URLSearchParams(location.hash.slice(1)).get('remote');
  if (c === null) return null;
  try { history.replaceState(null, '', location.pathname + location.search); } catch { /* the address keeps it */ }
  return c.toUpperCase().replace(/[^A-Z0-9]/g, '').slice(0, 32) || '-'; // '-': a link with no code, said so below
})();
const CODE_LENGTH = 16;

/** Text that came from the other device, shown as plain text: printable characters only, and not too long. */
const fromPeer = (text, most) => String(text ?? '').replace(/[^\x20-\x7e]/g, '').slice(0, most);

// What each stage does, and times: measured here (where, on what), or estimated from the plan (est.). The visitor's
// own times appear as each stage finishes.
const STAGES = [
  { key: 'picture', title: 'The picture', model: null,
    what: 'Your photo of one object. Where this browser can run it, FLUX.2 klein 4B can draw the picture from your words instead, on a plain light grey background, in 4 passes.',
    eta: 'A photo takes no time. Words to picture has not been timed: no graphics card it was tried on offered half precision in the browser.' },
  { key: 'cutout', title: 'Cut-out', model: 'cutout',
    what: 'BiRefNet lite separates the object from its background, at 512 x 512 pixels.',
    eta: 'Measured: 10 to 20 s on a laptop processor (Core i7-13620H, Chrome, one thread). Est.: about 3 s, plus 2 to 3 s to load the model, on a laptop RTX 3050 (Chrome, WebGPU)' },
  { key: 'views', title: 'Rough shape and 32 views', model: 'shape',
    what: `TripoSR guesses a rough 3D shape from the cut-out, and ${sphereCameras().length} views of it are drawn all round, at ${VIEW_SIZE} x ${VIEW_SIZE} pixels. Coarse: it looks like a rough model.`,
    eta: 'Measured: 2 to 3 min on a laptop processor (Core i7-13620H, Chrome, one thread). Est.: 15 to 25 s on a laptop RTX 3050 (Chrome, WebGPU)' },
  { key: 'cameras', title: 'Cameras', model: null,
    what: 'Each view was drawn from a known camera, so the cameras are exact and nothing has to be estimated.',
    eta: 'Instant.' },
  { key: 'fit', title: '3D Gaussians', model: null,
    what: `${FIT.gaussians.toLocaleString('en')} Gaussians are fitted to all the views at once by this site's trainer, in WebAssembly on the processor: ${FIT.steps.toLocaleString('en')} steps at ${FIT.size} x ${FIT.size} pixels. One view in eight is held out to score the fit. You can turn the result and download it as a .ply file.`,
    eta: 'Measured: 1,500 steps in 23 to 37 s (40 to 67 steps a second) on laptop processors' },
];
const stage = (key) => STAGES.find((s) => s.key === key);

const state = { engine: null, backend: 'gpu', picture: null, pictureMade: false, photo: null, cut: null, views: null, ply: null, plyName: 'object', plyCredentials: null, stamps: [],
  running: false, times: {}, host: null };

// ---- the store worker: downloads and what is kept ------------------------------------------------------------------

const store = new Worker(new URL('./store-worker.js', import.meta.url), { type: 'module' });
let asked = 0;
const pending = new Map();
store.onmessage = ({ data }) => pending.get(data.id)?.(data);
function ask(message, onMessage) {
  const id = ++asked;
  return new Promise((resolve, reject) => {
    pending.set(id, (m) => {
      if (m.type === 'progress') return onMessage?.(m);
      pending.delete(id);
      (m.type === 'error' ? reject(new Error(m.message)) : resolve(m));
    });
    store.postMessage({ ...message, id });
  });
}

// ---- the engine: graphics card or processor --------------------------------------------------------------------------

async function checkEngine() {
  const e = { webgpu: false, f16: false, name: '', maxBuffer: 0, why: '' };
  if (!('gpu' in navigator)) { e.why = 'This browser does not let web pages use the graphics card (WebGPU).'; return e; }
  let adapter = null;
  try { adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }); } catch { adapter = null; }
  if (!adapter) { e.why = 'This browser has WebGPU but offered no graphics card: the card or its driver may be blocked, or it is switched off in the settings.'; return e; }
  const info = adapter.info || {};
  return { ...e, webgpu: true, name: [info.vendor, info.architecture, info.description].filter(Boolean).join(', ') || 'a graphics card',
    maxBuffer: adapter.limits.maxBufferSize, f16: adapter.features.has('shader-f16') };
}

/** Words to picture runs only on WebGPU with half precision (its graphs take and give half-precision numbers). */
const canDraw = (e) => Boolean(e?.webgpu && e.f16);

function showEngine() {
  const box = $('engine'), e = state.engine;
  box.replaceChildren();
  if (REMOTE) return;
  box.append(el('p', { textContent: e.webgpu
    ? `This browser offers the graphics card through WebGPU: ${e.name}, half precision ${e.f16 ? 'yes' : 'no'}.`
    : `${e.why} The models can still run on the processor, more slowly.` }));
  const pick = el('select', { id: 'backend' },
    el('option', { value: 'gpu', textContent: 'the graphics card (WebGPU)', disabled: !e.webgpu }),
    el('option', { value: 'cpu', textContent: 'the processor (WebAssembly, one thread)' }));
  pick.value = state.backend;
  pick.addEventListener('change', () => { state.backend = pick.value; document.body.dataset.backend = state.backend; });
  box.append(el('p', { className: 'mk-row mk-pick' }, el('label', { htmlFor: 'backend', textContent: 'Run the models on' }), pick));
}

// ---- the stage list, the model table and storage ------------------------------------------------------------------

function stageList() {
  const list = $('stages');
  list.replaceChildren();
  for (const [i, s] of STAGES.entries()) {
    const m = s.model && MODELS[s.model];
    list.append(el('li', { id: `st-${s.key}`, className: 'mk-stage' },
      el('div', { className: 'mk-stage-head' },
        el('h3', { textContent: `${i + 1}. ${s.title}` }),
        el('span', { className: 'mk-badge', id: `badge-${s.key}`, textContent: REMOTE ? 'Runs on your computer' : 'Runs on this device' })),
      el('p', { textContent: s.what + (m ? ` Download: ${gb(totalBytes(m))}, ${m.licence.name}.` : '') }),
      el('progress', { id: `bar-${s.key}`, max: 1, value: 0, hidden: true }),
      el('p', { className: 'mk-status', id: `status-${s.key}`, role: 'status' }),
      el('p', { className: 'mk-eta', textContent: s.eta }),
      el('div', { className: 'mk-out', id: `out-${s.key}` })));
  }
}

async function showStorage() {
  const p = $('storage');
  if (!navigator.storage?.estimate) { p.textContent = 'This browser does not report its storage.'; return; }
  const { usage = 0, quota = 0 } = await navigator.storage.estimate();
  const kept = navigator.storage.persisted ? await navigator.storage.persisted() : false;
  p.textContent = `This site uses ${gb(usage)} of this browser's storage, out of ${gb(quota)} it may use. ${kept ? 'The browser has agreed to keep it until you remove it.' : 'The browser may clear it when the disk runs low.'}`;
}

function modelTable() {
  const t = $('models');
  t.replaceChildren(el('thead', {}, el('tr', {}, ...['Stage', 'Model', 'Size', 'Licence', 'Source'].map((h) => el('th', { scope: 'col', textContent: h })))));
  const body = el('tbody');
  const row = (stageName, m, note) => body.append(el('tr', {}, el('td', { textContent: stageName }),
    el('td', {}, m.name, el('small', { className: 'mk-note', textContent: note ?? m.licence.note })), el('td', { textContent: gb(totalBytes(m)) }),
    el('td', {}, el('a', { href: m.licence.url, textContent: m.licence.name })),
    el('td', {}, m === RUNTIME ? el('a', { href: 'https://github.com/microsoft/onnxruntime', textContent: 'github.com/microsoft/onnxruntime' })
      : el('a', { href: repoUrl(m), textContent: `${m.repo} @ ${m.revision.slice(0, 7)}` }))));
  row('All model stages', RUNTIME, 'Page code, not a model: it runs the models. Fetched once, when you press Make it, from this site\'s CDN; Microsoft\'s MIT notice is kept in the file.');
  row('The picture, from words (only where it can run)', MODELS.picture);
  row('Cut-out', MODELS.cutout);
  row('Rough shape and views', MODELS.shape);
  body.append(el('tr', {}, el('td', { textContent: '3D Gaussians' }), el('td', { textContent: 'This site\'s trainer (no model weights)' }),
    el('td', { textContent: '175 kB' }), el('td', { textContent: 'Apache License 2.0' }), el('td', {}, el('a', { href: '../trainer/', textContent: 'the trainer page' }))));
  const photo = totalBytes(RUNTIME) + totalBytes(MODELS.cutout) + totalBytes(MODELS.shape);
  body.append(el('tr', { className: 'mk-total' }, el('td', { textContent: 'From a photo' }), el('td'), el('td', { textContent: gb(photo) }), el('td'), el('td')));
  body.append(el('tr', { className: 'mk-total' }, el('td', { textContent: 'From words' }), el('td'), el('td', { textContent: gb(photo + totalBytes(MODELS.picture)) }), el('td'), el('td')));
  t.append(body);
}

// ---- what the stages show (and, while a phone uses this computer, send it) -------------------------------------------

function setStage(key, patch = {}) {
  const { status, progress, mode } = patch;
  if (status !== undefined) $(`status-${key}`).textContent = status;
  const bar = $(`bar-${key}`);
  if (progress === null) bar.hidden = true;
  else if (progress !== undefined) { bar.hidden = false; bar.value = progress; }
  if (mode) $(`st-${key}`).dataset.mode = mode;
  hostSend({ t: 'stage', key, status, progress, mode });
}

// ---- Content Credentials ---------------------------------------------------------------------------------------------
// Every picture the models make is shown, and saved, as a PNG with Content Credentials (a signed C2PA manifest) and a
// watermark in its pixels; the .ply says the same in its header and in a .c2pa.json file. See credentials.js.

const MADE = {
  picture: { made: 'created', what: 'drawn from words by a picture model' },
  cutout: { made: 'altered', what: 'the background of the visitor\'s photo removed by a cut-out model' },
  views: { made: 'created', what: 'drawn from a 3D shape that a model guessed from one picture' },
  fit: { made: 'created', what: 'drawn from 3D Gaussians fitted to views of a 3D shape that a model guessed from one picture' },
};
const OFFER = { picture: 'Download the picture (.png)', fit: 'Download a picture of it (.png)' };
let credentialsModule = null;
const credentials = () => (credentialsModule ||= import('./credentials.js'));

function modelsFor(key) {
  const list = state.pictureMade || key === 'picture' ? ['FLUX.2 klein 4B (picture from words)'] : [];
  if (key !== 'picture') list.push('BiRefNet lite (cut-out)');
  if (key === 'views' || key === 'fit') list.push('TripoSR (shape and views)');
  if (key === 'fit') list.push('a 3D Gaussian fit');
  return list;
}

/** An AI-made picture as a PNG with Content Credentials and a watermark: { blob, disclosure }. */
async function stamped(key, picture, title) {
  const { stampPng, disclosure } = await credentials();
  const image = new ImageData(new Uint8ClampedArray(picture.data), picture.width, picture.height);
  return stampPng(image, disclosure({ ...MADE[key], models: modelsFor(key), title }));
}

/** Pictures side by side, four to a row. */
function sheetOf(pictures) {
  const cols = Math.min(4, pictures.length), w = pictures[0].width, h = pictures[0].height;
  const c = new OffscreenCanvas(cols * w, Math.ceil(pictures.length / cols) * h), ctx = c.getContext('2d');
  pictures.forEach((p, k) => ctx.putImageData(new ImageData(new Uint8ClampedArray(p.data), p.width, p.height), (k % cols) * w, Math.floor(k / cols) * h));
  const d = ctx.getImageData(0, 0, c.width, c.height);
  return { width: d.width, height: d.height, data: d.data };
}

function saveBlob(blob, name) {
  const a = el('a', { href: URL.createObjectURL(blob), download: name });
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}

/** Shows pictures in a stage: [{ width, height, data, caption }]. ai: made by AI models, so labelled and stamped. */
function show(key, pictures, { className = '', sheet = false, ai = true } = {}) {
  const out = $(`out-${key}`);
  out.replaceChildren(...pictures.map((p, k) => {
    const c = el('canvas', { width: p.width, height: p.height, className });
    c.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(p.data), p.width, p.height), 0, 0);
    if (ai && MADE[key]) {
      const job = stamped(key, p, `Splatweave maker, ${key} ${k + 1} of ${pictures.length} (AI-generated picture)`).then(({ blob }) => {
        if (!c.isConnected) return;
        c.replaceWith(el('img', { src: URL.createObjectURL(blob), width: p.width, height: p.height, className, alt: `${p.caption || key}, AI-generated` }));
      });
      state.stamps.push(job.catch(() => {}));
    }
    return p.caption ? el('figure', {}, c, el('figcaption', { textContent: p.caption })) : c;
  }));
  out.classList.toggle('mk-sheet', sheet);
  $(`ai-${key}`)?.remove(); $(`png-${key}`)?.remove();
  if (ai) out.after(el('p', { className: 'mk-ai', id: `ai-${key}`, textContent: 'AI-generated' }));
  if (ai && OFFER[key]) {
    const picture = pictures.length > 1 ? sheetOf(pictures) : pictures[0];
    const ready = stamped(key, picture, `Splatweave maker, ${key} (AI-generated picture)`);
    const button = el('button', { className: 'btn', type: 'button', id: `save-${key}-png`, textContent: OFFER[key] });
    button.addEventListener('click', async () => saveBlob((await ready).blob, `${state.plyName}-ai-generated.png`));
    out.after(el('div', { className: 'mk-row', id: `png-${key}` }, button));
    state.stamps.push(ready.catch(() => {}));
  }
  if (state.host?.link) {
    const items = pictures.map((p) => ({ width: p.width, height: p.height, caption: p.caption || '' }));
    const payload = new Uint8Array(pictures.reduce((n, p) => n + p.data.length, 0));
    let at = 0;
    for (const p of pictures) { payload.set(p.data, at); at += p.data.length; }
    hostSend({ t: 'show', key, items, className, sheet, ai }, payload);
  }
  return out;
}

function timed(key, value) {
  state.times[key] = Math.round(value * 10) / 10;
  document.body.dataset.times = JSON.stringify(state.times);
}

// ---- consent and downloads -------------------------------------------------------------------------------------------

let consentDone = null;
function consent(model, stageKey) {
  const box = $('consent');
  $(`st-${stageKey}`).append(box); // shown inside the stage that needs the model
  const facts = $('consent-facts');
  facts.replaceChildren();
  const add = (k, v) => facts.append(el('dt', { textContent: k }), el('dd', {}, v));
  add('Model', model.name);
  add('What it does', model.role);
  add('Licence', el('span', {}, el('a', { href: model.licence.url, textContent: model.licence.name }), ` ${model.licence.note}`));
  add('Size', `${gb(totalBytes(model))} in ${model.files.length} file${model.files.length > 1 ? 's' : ''}`);
  add('Source', el('a', { href: repoUrl(model), textContent: `huggingface.co/${model.repo}, revision ${model.revision}` }));
  $('consent-files').replaceChildren(...model.files.map(([path, size, sha]) => el('li', {}, el('code', { textContent: path }), ` ${gb(size)} `, el('code', { className: 'mk-sha', textContent: sha }))));
  $('agree').textContent = `Download ${gb(totalBytes(model))}`;
  $('consent-where').textContent = REMOTE ? 'Your computer downloads it and keeps it in its browser; nothing is stored on this phone.' : '';
  box.hidden = false;
  box.scrollIntoView({ block: 'nearest', behavior: reduced() ? 'auto' : 'smooth' });
  box.focus({ preventScroll: true });
  return new Promise((resolve) => {
    consentDone = (yes) => { box.hidden = true; consentDone = null; $('agree').onclick = $('decline').onclick = null; resolve(yes); };
    $('agree').onclick = () => consentDone(true);
    $('decline').onclick = () => consentDone(false);
  });
}

/** The visitor's answer: on this device, or on the phone that is using it, whichever answers first. */
function askConsent(key, stageKey) {
  const model = MODELS[key];
  if (!state.host?.link) return consent(model, stageKey);
  const id = ++state.host.asks;
  const local = consent(model, stageKey);
  const remote = new Promise((resolve) => state.host.answers.set(id, resolve));
  hostSend({ t: 'ask', id, model: key, stage: stageKey });
  return Promise.race([local, remote]).then((yes) => {
    state.host?.answers.delete(id);
    consentDone?.(yes);
    hostSend({ t: 'asked', id });
    return yes;
  });
}

const downloading = new Map();
function ensure(key, stageKey) {
  if (!downloading.has(key)) downloading.set(key, fetchModel(key, stageKey).finally(() => downloading.delete(key)));
  return downloading.get(key);
}

async function download(model, urls, stageKey, what) {
  const began = performance.now();
  try {
    await ask({ type: 'download', model, urls }, (m) => {
      const s = (performance.now() - began) / 1000, rate = m.fetched / Math.max(s, 0.5);
      const left = rate > 0 ? (m.total - m.done) / rate : 0;
      setStage(stageKey, { progress: m.done / m.total, status: `${what}: ${gb(m.done)} of ${gb(m.total)}, ${gb(rate)}/s, about ${seconds(left)} left.` });
    });
  } catch (error) {
    setStage(stageKey, { progress: null, status: `Download failed: ${error.message}`, mode: 'failed' });
    return false;
  }
  setStage(stageKey, { progress: null, status: `Downloaded and checked in ${seconds((performance.now() - began) / 1000)}.` });
  showStorage();
  return true;
}

async function fetchModel(key, stageKey) {
  const model = MODELS[key];
  const have = await ask({ type: 'present', model });
  if (have.files === model.files.length) return true;
  setStage(stageKey, { status: `Needs ${gb(totalBytes(model) - have.have)} downloaded first.` });
  if (!(await askConsent(key, stageKey))) { setStage(stageKey, { status: 'Not downloaded. Nothing was fetched.', mode: 'idle' }); return false; }
  if (navigator.storage?.persist) await navigator.storage.persist().catch(() => false);
  const urls = Object.fromEntries(model.files.map(([path]) => [path, fileUrl(model, path)]));
  if (!(await download(model, urls, stageKey, 'Downloading from Hugging Face'))) return false;
  document.body.dataset[`have_${key}`] = 'yes';
  return true;
}

/** ONNX Runtime's WebAssembly file, from the site's CDN, the first time someone presses Make it. */
async function ensureRuntime(stageKey) {
  const have = await ask({ type: 'present', model: RUNTIME });
  if (have.files === RUNTIME.files.length) return true;
  const urls = { [RUNTIME.files[0][0]]: RUNTIME.url };
  const ok = await download(RUNTIME, urls, stageKey, `Loading ONNX Runtime Web (${gb(totalBytes(RUNTIME))}, MIT licence) from this site's CDN, once`);
  if (ok) document.body.dataset.have_runtime = 'yes';
  return ok;
}

// ---- the stages, in order ------------------------------------------------------------------------------------------

function inWorker(file, message, transfer, stageKey) {
  const worker = new Worker(new URL(file, import.meta.url), { type: 'module' });
  return new Promise((resolve, reject) => {
    worker.onmessage = ({ data }) => {
      if (data.type === 'status') setStage(stageKey, { status: data.text });
      else if (data.type === 'result') resolve(data);
      else if (data.type === 'error') reject(new Error(data.message));
    };
    worker.onerror = (e) => reject(new Error(e.message || 'a worker failed to start'));
    worker.postMessage(message, transfer);
  }).finally(() => worker.terminate());
}

function words() {
  return { object: $('object').value.trim().replace(/\s+/g, ' '), detail: $('detail').value.trim().replace(/\s+/g, ' ') };
}

function picturePrompt({ object, detail }) {
  return `${object}${detail ? `, ${detail}` : ''}. One whole object in the middle of the picture, nothing else, on a plain light grey background, soft even light, no shadow, a sharp photograph.`;
}

const slug = (s) => s.toLowerCase().normalize('NFKD').replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 40) || 'object';

async function stagePicture() {
  if (!canDraw(state.engine) || state.backend !== 'gpu') throw new Error('the picture model needs WebGPU with half precision, which this browser does not offer: start from a photo');
  if (!(await ensure('picture', 'picture'))) return false;
  const { drawPicture } = await import('./picture.js');
  const t0 = performance.now();
  const pic = await drawPicture({ prompt: picturePrompt(words()), seed: 1, status: (text) => setStage('picture', { status: text }) });
  state.picture = pic; state.pictureMade = true;
  show('picture', [{ ...pic, caption: 'Drawn from your words' }]);
  const s = (performance.now() - t0) / 1000;
  timed('picture', s);
  setStage('picture', { mode: 'done', status: `Drawn in ${seconds(s)}: text encoder ${seconds(pic.times.textLoad + pic.times.text)}, image model ${seconds(pic.times.denoiseLoad)} to load and ${seconds(pic.times.denoise)} for 4 passes, decoder ${seconds(pic.times.decode)}.` });
  return true;
}

async function stageCutout() {
  const m = MODELS.cutout;
  if (!(await ensure('cutout', 'cutout'))) return false;
  const t0 = performance.now();
  const bitmap = await createImageBitmap(new ImageData(new Uint8ClampedArray(state.picture.data), state.picture.width, state.picture.height));
  const r = await inWorker('./cutout-worker.js', { id: 1, backend: state.backend, bitmap, size: m.size, folder: storedFolder(m), file: storedName(m.graphs.cut.file) }, [bitmap], 'cutout');
  state.cut = { width: r.width, height: r.height, data: new Uint8ClampedArray(r.rgba) };
  show('cutout', [{ ...state.cut, caption: `The object covers ${Math.round(r.covered * 100)}% of the square the model saw` }], { className: 'mk-checker' });
  const s = (performance.now() - t0) / 1000;
  timed('cutout', s); timed('cutoutLoad', r.loadMs / 1000); timed('cutoutRun', r.runMs / 1000);
  setStage('cutout', { mode: 'done', status: `Done in ${seconds(s)} on ${where()}: ${seconds(r.loadMs / 1000)} to load the model, ${seconds(r.runMs / 1000)} to cut out.` });
  if (r.covered < 0.002) throw new Error('the cut-out found almost no object in the picture');
  return true;
}

async function stageViews() {
  const m = MODELS.shape;
  if (!(await ensure('shape', 'views'))) return false;
  const t0 = performance.now(), cameras = sphereCameras();
  const r = await inWorker('./shape-worker.js', {
    backend: state.backend, folder: storedFolder(m), files: { triplane: m.graphs.triplane.file, triplaneData: m.graphs.triplane.data[0], decoder: m.graphs.decoder.file },
    cutout: state.cut, grid: GRID, size: VIEW_SIZE, cameras,
  }, [], 'views');
  state.views = r.views;
  show('views', r.views.map((v) => v.image), { className: 'mk-thumb', sheet: true });
  const s = (performance.now() - t0) / 1000;
  timed('views', s);
  for (const [k, v] of Object.entries(r.times)) timed(`views_${k}`, v);
  setStage('views', { mode: 'done', status: `${r.views.length} views in ${seconds(s)} on ${where()}: TripoSR ${seconds(r.times.load)} to load and ${seconds(r.times.triplane)} to run, the shape measured on a ${GRID} x ${GRID} x ${GRID} grid in ${seconds(r.times.grid)}, the views drawn in ${seconds(r.times.views)}.` });
  if (r.filled < 0.0005) throw new Error('TripoSR found almost no shape in the cut-out');
  return true;
}

function stageCameras() {
  // Where the cameras are: from above (left) and from the side (right).
  const size = 220, c = new OffscreenCanvas(2 * size, size), ctx = c.getContext('2d');
  ctx.fillStyle = '#f2f3f6'; ctx.fillRect(0, 0, 2 * size, size);
  ctx.strokeStyle = '#c3c7cd'; ctx.strokeRect(0.5, 0.5, size - 1, size - 1); ctx.strokeRect(size + 0.5, 0.5, size - 1, size - 1);
  ctx.fillStyle = '#9aa0aa'; ctx.fillRect(size / 2 - 3, size / 2 - 3, 6, 6); ctx.fillRect(1.5 * size - 3, size / 2 - 3, 6, 6);
  const scale = size / 5.2;
  state.views.forEach((v, k) => {
    const m = v.camera.toWorld;
    ctx.fillStyle = k % 8 === 0 ? '#d9541e' : '#2a6fdb';
    ctx.beginPath(); ctx.arc(size / 2 + m[3] * scale, size / 2 - m[7] * scale, 3.5, 0, 2 * Math.PI); ctx.fill();
    ctx.beginPath(); ctx.arc(1.5 * size + m[3] * scale, size / 2 - m[11] * scale, 3.5, 0, 2 * Math.PI); ctx.fill();
  });
  show('cameras', [{ width: 2 * size, height: size, data: ctx.getImageData(0, 0, 2 * size, size).data, caption: 'From above and from the side. Blue: used to fit; orange: held out to score the fit.' }], { className: 'mk-diagram', ai: false });
  setStage('cameras', { mode: 'done', status: `${state.views.length} cameras, exact: each view was drawn from its own.` });
}

/** The .ply says in its header that it was made by AI models, by whom, when and how; the sidecar says it signed. */
async function markPly(ply) {
  const { stampPly, disclosure } = await credentials();
  const what = `a 3D object from ${state.pictureMade ? 'a picture drawn from words' : 'one photo'}, with a guessed shape`;
  return stampPly(ply, disclosure({ made: 'created', what, models: modelsFor('fit'), title: 'Splatweave maker, 3D object (AI-generated .ply)' }));
}

async function stageFit() {
  const { trainInWorker } = await import('../trainer/splatweave.js');
  setStage('fit', { mode: 'running', status: 'Loading the trainer...' });
  const t0 = performance.now(), views = state.views.map((v, k) => ({ ...v, heldOut: k % 8 === 0 }));
  const result = await trainInWorker(views, {
    ...FIT, lineUp: false, exposure: false, preview: 0,
    onProgress: (p) => setStage('fit', { progress: p.step / p.steps, status: `Step ${p.step} of ${p.steps}, ${Math.round(p.stepsPerSecond)} a second${p.heldOut === null ? '' : `, held-out difference ${(p.heldOut * 100).toFixed(1)}%`}.` }),
  });
  const marked = await markPly(result.ply);
  const s = (performance.now() - t0) / 1000;
  timed('fit', s); timed('stepsPerSecond', result.steps / s);
  const g = result.gaussians, turns = [0, 45, 90, 135, 180, 225, 270, 315].map((az) => ({ width: 200, height: 200, data: drawGaussians(g, lookAt(20, az, 2.2, 40), 200), caption: `${az} degrees` }));
  show('fit', turns, { className: 'mk-turn', sheet: true });
  timed('heldOut', result.heldOut);
  setStage('fit', { progress: null, mode: 'done', status: `${g.count.toLocaleString('en')} Gaussians in ${seconds(s)} (${result.steps} steps, ${Math.round(result.steps / s)} a second, on this computer's processor). Held-out difference: ${result.heldOut === null ? 'none held out' : `${(result.heldOut * 100).toFixed(1)}%`}.` });
  await keepPly(marked.ply, state.plyName, marked.sidecar);
  if (state.host?.link) hostSend({ t: 'ply', name: state.plyName, credentials: state.plyCredentials }, state.ply);
}

/** The .ply on this device: a download button, and the viewer reading it from this browser's storage. */
async function keepPly(ply, name, sidecar) {
  state.ply = ply; state.plyName = name; state.plyCredentials = sidecar || null;
  try {
    const root = await navigator.storage.getDirectory();
    const dir = await root.getDirectoryHandle('made', { create: true });
    const w = await (await dir.getFileHandle('latest.ply', { create: true })).createWritable();
    await w.write(ply); await w.close();
  } catch { /* the viewer link then says it found nothing */ }
  const save = el('button', { className: 'btn primary', type: 'button', id: 'save-ply', textContent: `Download the .ply (${gb(ply.length)})` });
  save.addEventListener('click', savePly);
  const card = el('button', { className: 'btn', type: 'button', id: 'save-credentials', textContent: 'Its Content Credentials (.c2pa.json)', hidden: !state.plyCredentials });
  card.addEventListener('click', () => saveBlob(new Blob([state.plyCredentials], { type: 'application/json' }), `${state.plyName}-ai-generated.c2pa.json`));
  $('fit-actions')?.remove();
  ($('png-fit') || $('out-fit')).after(el('div', { className: 'mk-row', id: 'fit-actions' }, save, card,
    el('a', { className: 'btn', href: '../viewer/#made', textContent: 'Turn it in the viewer' }),
    el('p', { className: 'mk-hint', textContent: 'The .ply says in its header that it is AI-generated, by whom, when and how, and the .c2pa.json file says the same, signed. The viewer reads it from this browser; nothing is uploaded.' })));
  document.body.dataset.ply = String(ply.length);
}

function savePly() {
  if (state.ply) saveBlob(new Blob([state.ply], { type: 'application/octet-stream' }), `${state.plyName}-ai-generated.ply`);
}

const where = () => (state.backend === 'cpu' ? 'the processor' : 'the graphics card');

/** Runs the stages from `from` on, stopping at the first that fails or is declined. */
async function run(from) {
  if (state.running) return false;
  state.running = true;
  document.body.dataset.run = 'running';
  hostSend({ t: 'run', state: 'running' });
  keepAwake(true);
  setInputs(false);
  const order = ['picture', 'cutout', 'views', 'cameras', 'fit'];
  const steps = { picture: stagePicture, cutout: stageCutout, views: stageViews, cameras: stageCameras, fit: stageFit };
  for (const key of order.slice(order.indexOf(from))) { // what an earlier run left in these stages
    setStage(key, { mode: 'idle', status: '', progress: null });
    $(`out-${key}`).replaceChildren(); $(`ai-${key}`)?.remove(); $(`png-${key}`)?.remove();
  }
  $('fit-actions')?.remove();
  let key = from, outcome = 'done';
  try {
    if (!(await ensureRuntime(from))) { outcome = `stopped:${from}`; return false; }
    for (key of order.slice(order.indexOf(from))) {
      setStage(key, { mode: 'running', status: 'Starting...' });
      if ((await steps[key]()) === false) { outcome = `stopped:${key}`; return false; }
    }
    return true;
  } catch (error) {
    const memory = /validation failed|out of memory|invalid buffer|device (was )?lost|memory access out of bounds|Aborted|allocation failed/i.test(error.message);
    setStage(key, { mode: 'failed', status: `This stage failed${memory ? ': it probably ran out of memory. Close other tabs or programs and try again, or choose the other engine above' : ''}. (${error.message})` });
    outcome = `failed:${key}`;
    return false;
  } finally {
    state.running = false;
    document.body.dataset.run = outcome;
    hostSend({ t: 'run', state: outcome });
    keepAwake(false);
    setInputs(true);
  }
}

function setInputs(on) {
  for (const id of ['go', 'photo', 'draw']) { const e = $(id); if (e) e.disabled = !on; }
  if (on && !state.photo) $('go').disabled = true;
}

// ---- starting: a photo, or words -----------------------------------------------------------------------------------

/** A photo, as a picture of at most 1024 pixels a side. bytes: the file as it came (a phone sends these). */
async function readPhoto(blob) {
  if (!/^image\/(png|jpeg|webp)$/.test(blob.type)) throw new Error('Please choose a PNG, JPEG or WebP picture.');
  if (blob.size > MAX_PHOTO) throw new Error(`That picture is ${gb(blob.size)}; the limit is ${gb(MAX_PHOTO)}.`);
  let bitmap;
  try { bitmap = await createImageBitmap(blob); } catch { throw new Error('That file could not be read as a picture.'); }
  const scale = Math.min(1, 1024 / Math.max(bitmap.width, bitmap.height)), w = Math.max(1, Math.round(bitmap.width * scale)), h = Math.max(1, Math.round(bitmap.height * scale));
  const c = new OffscreenCanvas(w, h), ctx = c.getContext('2d');
  ctx.drawImage(bitmap, 0, 0, w, h);
  return { width: w, height: h, data: ctx.getImageData(0, 0, w, h).data, original: [bitmap.width, bitmap.height] };
}

async function choosePhoto(file) {
  if (!file) return;
  try {
    const pic = await readPhoto(file);
    state.photo = file; state.picture = pic; state.pictureMade = false;
    state.plyName = slug(file.name.replace(/\.[a-z0-9]+$/i, ''));
    show('picture', [{ ...pic, caption: 'Your photo' }], { ai: false });
    setStage('picture', { mode: 'done', status: `Your photo, ${pic.original[0]} x ${pic.original[1]} pixels. ${REMOTE ? 'It goes only to your computer, when you press Make it.' : 'It stays on this device.'}` });
    $('go').disabled = false;
    $('photo-hint').textContent = 'Ready. Press Make it.';
  } catch (error) {
    state.photo = null;
    $('photo-hint').textContent = error.message;
  }
}

async function makeFromPhoto() {
  if (!state.photo) { $('photo-hint').textContent = 'Choose a photo first.'; return; }
  $('st-cutout').scrollIntoView({ behavior: reduced() ? 'auto' : 'smooth', block: 'nearest' });
  if (REMOTE) return remoteSend({ t: 'photo', type: state.photo.type, name: state.plyName }, new Uint8Array(await state.photo.arrayBuffer()));
  return run('cutout');
}

function makeFromWords(event) {
  event.preventDefault();
  const w = words();
  if (!w.object) { $('form-hint').textContent = 'Say what the object is first.'; $('object').focus(); return; }
  $('form-hint').textContent = REMOTE ? 'The words go to your computer\'s picture model.' : 'The words go to the picture model, on this device.';
  const p = $('prompt');
  p.hidden = false;
  p.textContent = `The picture model will be asked for: "${picturePrompt(w)}"`;
  state.plyName = slug(w.object.replace(/^(a|an|the)\s+/i, ''));
  $('st-picture').scrollIntoView({ behavior: reduced() ? 'auto' : 'smooth', block: 'nearest' });
  if (REMOTE) return remoteSend({ t: 'words', object: w.object, detail: w.detail });
  return run('picture');
}

/** Words to picture is offered only where it can run; everyone else is told to start from a photo. */
function showWords(engine, onComputer = false) {
  const ok = canDraw(engine);
  if (!engine) { $('describe').hidden = true; $('words-note').textContent = ''; return; }
  $('describe').hidden = !ok;
  $('words-note').textContent = ok
    ? `${onComputer ? 'Your computer\'s' : 'This browser\'s'} graphics card offers half precision, so the picture can also be drawn from your words (a ${gb(totalBytes(MODELS.picture))} download, not timed yet).`
    : `Drawing the picture from words needs a graphics card with half precision in the browser (WebGPU shader-f16), and ${onComputer ? 'your computer\'s browser' : 'this browser'} does not offer it. Start from a photo: it needs no graphics card.`;
}

// ---- keeping the screen on while working --------------------------------------------------------------------------

let wakeLock = null, wantAwake = false;
async function keepAwake(on) {
  wantAwake = on;
  try {
    if (on && !wakeLock && navigator.wakeLock && document.visibilityState === 'visible') {
      wakeLock = await navigator.wakeLock.request('screen');
      wakeLock.addEventListener('release', () => { wakeLock = null; });
    } else if (!on && wakeLock) { await wakeLock.release(); wakeLock = null; }
  } catch { /* not allowed now */ }
}
document.addEventListener('visibilitychange', () => { if (document.visibilityState === 'visible' && wantAwake) keepAwake(true); });

// ---- this computer, used from the owner's phone ----------------------------------------------------------------------

function hostSend(msg, payload = null) {
  const h = state.host;
  if (!h?.link?.open) return;
  h.link.send(msg, payload).catch(() => {});
}

async function startHosting() {
  if (state.host) return;
  const { Pairing, newCode } = await import('./pair.js');
  const code = newCode(); // a new code, and so a new relay topic, for every link; it is kept nowhere
  try { localStorage.removeItem('splatweave-host-code'); } catch { /* an earlier version kept one there */ }
  const host = { link: null, asks: 0, answers: new Map(), pairing: null };
  state.host = host;
  host.pairing = new Pairing({
    code, role: 'host',
    onLink: (link) => {
      host.link?.close();
      host.link = link;
      link.onMessage = (m, bytes) => fromPhone(m, bytes).catch(() => {});
      $('pair-status').textContent = 'Your phone is connected. It can send a photo; this computer runs every stage and sends the result back.';
      document.body.dataset.paired = 'host';
      keepAwake(true);
    },
    onClose: () => {
      host.link = null;
      $('pair-status').textContent = 'Your phone disconnected. Keep this page open; it can connect again with the same link until you press Stop.';
      document.body.dataset.paired = 'waiting';
      if (!state.running) keepAwake(false);
    },
  });
  await host.pairing.start();
  const link = `${location.origin}${location.pathname}#remote=${code}`;
  $('pair-link').value = link;
  $('pair-qr').innerHTML = (await import('./qr.js')).qrSvg(link, { title: 'Link for your phone' });
  $('pair-info').hidden = false;
  $('pair-start').hidden = true;
  $('pair-status').textContent = 'Waiting for your phone. Scan the code with its camera, or open the link on it.';
  document.body.dataset.paired = 'waiting';
}

function stopHosting() {
  state.host?.pairing?.stop();
  state.host = null;
  $('pair-info').hidden = true;
  $('pair-start').hidden = false;
  delete document.body.dataset.paired;
  if (!state.running) keepAwake(false);
}

function hostHello() {
  const e = state.engine;
  return { t: 'host', v: PROTOCOL, engine: { webgpu: e.webgpu, f16: e.f16, name: e.name }, backend: state.backend, running: state.running,
    have: Object.fromEntries(Object.keys(document.body.dataset).filter((k) => k.startsWith('have_')).map((k) => [k.slice(5), true])) };
}

/** What the phone may ask: hello, a photo (bytes, read as a picture), words (plain text), an answer to a download
 * question. Nothing else is read; no file, path or code from the phone is used. */
async function fromPhone(m, bytes) {
  const h = state.host;
  if (!h) return;
  if (m.t === 'hello' && m.v === PROTOCOL) {
    hostSend(hostHello());
    if (state.ply && !state.running) hostSend({ t: 'ply', name: state.plyName, credentials: state.plyCredentials }, state.ply);
  } else if (m.t === 'answer') {
    h.answers.get(Number(m.id))?.(Boolean(m.yes));
  } else if (state.running) {
    hostSend({ t: 'busy' });
  } else if (m.t === 'photo' && bytes && bytes.byteLength <= MAX_PHOTO) {
    try {
      const blob = new Blob([bytes], { type: String(m.type) });
      const pic = await readPhoto(blob);
      state.photo = blob; state.picture = pic; state.pictureMade = false;
      state.plyName = slug(String(m.name || 'object'));
      show('picture', [{ ...pic, caption: 'The photo from your phone' }], { ai: false });
      setStage('picture', { mode: 'done', status: `The photo from your phone, ${pic.original[0]} x ${pic.original[1]} pixels.` });
      $('go').disabled = false;
      await run('cutout');
    } catch (error) {
      hostSend({ t: 'error', message: error.message });
    }
  } else if (m.t === 'words' && typeof m.object === 'string' && canDraw(state.engine)) {
    $('object').value = m.object.slice(0, 80);
    $('detail').value = String(m.detail || '').slice(0, 400);
    state.plyName = slug(m.object.replace(/^(a|an|the)\s+/i, ''));
    await run('picture');
  }
}

// ---- this phone, using its owner's computer ------------------------------------------------------------------------

const remote = { link: null, pairing: null, host: null };

function remoteSend(msg, payload = null) {
  if (!remote.link?.open || !remote.host) { $('remote-status').textContent = 'Not connected to your computer yet. Keep this page open.'; return; }
  remote.link.send(msg, payload).catch((e) => { $('remote-status').textContent = e.message; });
}

async function startRemote() {
  if (REMOTE.length !== CODE_LENGTH) {
    $('remote-status').textContent = 'This link\'s code is incomplete or wrong. On your computer, press "Show a link for my phone" and scan the new code.';
    document.body.dataset.paired = 'bad-code';
    return;
  }
  const { Pairing } = await import('./pair.js');
  setTimeout(() => {
    if (remote.host) return;
    $('remote-status').textContent = 'No computer has answered this code yet. Check that the maker is open on your computer with its phone link showing. Each "Show a link" makes a new code, so scan the newest one.';
    document.body.dataset.paired = 'no-answer';
  }, 45000);
  remote.pairing = new Pairing({
    code: REMOTE, role: 'remote',
    onLink: (link) => {
      remote.link = link;
      link.onMessage = (m, bytes) => fromComputer(m, bytes);
      link.send({ t: 'hello', v: PROTOCOL }).catch(() => {});
    },
    onClose: () => {
      remote.link = null; remote.host = null;
      $('remote-status').textContent = 'Lost the connection to your computer. Reconnecting... Keep this page open and the screen on.';
      document.body.dataset.paired = 'waiting';
    },
  });
  await remote.pairing.start();
  $('remote-status').textContent = 'Connecting to your computer... Keep the maker open on it, with its phone link showing.';
  document.body.dataset.paired = 'waiting';
}

function fromComputer(m, bytes) {
  if (m.t === 'host' && m.v === PROTOCOL) {
    remote.host = m;
    const e = { webgpu: m.engine?.webgpu === true, f16: m.engine?.f16 === true };
    $('remote-status').textContent = `Connected to your computer. The models run there, on ${m.backend === 'cpu' ? 'its processor' : 'its graphics card'}; your photo goes only to it, directly and encrypted.`;
    document.body.dataset.paired = 'remote';
    showWords(e, true);
    setInputs(!m.running);
  } else if (m.t === 'stage' && stage(m.key)) {
    const { status, progress, mode } = m;
    if (status !== undefined) $(`status-${m.key}`).textContent = fromPeer(status, 300);
    const bar = $(`bar-${m.key}`);
    if (progress === null) bar.hidden = true; else if (typeof progress === 'number') { bar.hidden = false; bar.value = progress; }
    if (typeof mode === 'string') $(`st-${m.key}`).dataset.mode = mode;
  } else if (m.t === 'show' && stage(m.key) && bytes && Array.isArray(m.items)) {
    let at = 0;
    const pictures = [];
    for (const it of m.items.slice(0, 64)) {
      const w = Math.min(4096, it.width | 0), h = Math.min(4096, it.height | 0), n = 4 * w * h;
      if (!w || !h || at + n > bytes.length) return;
      pictures.push({ width: w, height: h, data: bytes.subarray(at, at + n), caption: fromPeer(it.caption, 120) });
      at += n;
    }
    show(m.key, pictures, { className: String(m.className || '').replace(/[^a-z- ]/g, ''), sheet: Boolean(m.sheet), ai: m.ai !== false });
  } else if (m.t === 'ask' && MODELS[m.model] && stage(m.stage)) {
    consent(MODELS[m.model], m.stage).then((yes) => remote.link?.send({ t: 'answer', id: m.id, yes }).catch(() => {}));
  } else if (m.t === 'asked') {
    consentDone?.(true);
  } else if (m.t === 'ply' && bytes) {
    keepPly(bytes, slug(String(m.name || 'object')), typeof m.credentials === 'string' ? m.credentials.slice(0, 1e6) : null);
  } else if (m.t === 'run' && /^(running|done|stopped:[a-z]+|failed:[a-z]+)$/.test(String(m.state))) {
    document.body.dataset.run = String(m.state);
    setInputs(m.state !== 'running');
    keepAwake(m.state === 'running');
  } else if (m.t === 'busy') {
    $('remote-status').textContent = 'Your computer is still working on the last one. Wait for it to finish.';
  } else if (m.t === 'error') {
    $('photo-hint').textContent = 'Your computer could not use that photo. Try another: a PNG, JPEG or WebP picture of up to 20 MB.';
  }
}

// ---- checking a file ------------------------------------------------------------------------------------------------

function facts(pairs) {
  const dl = el('dl', { className: 'mk-facts' });
  for (const [k, v] of pairs) if (v) dl.append(el('dt', { textContent: k }), el('dd', { textContent: String(v) }));
  return dl;
}

function describeManifest(m) {
  const f = m.fields || {}, a = (m.actions || []).find((x) => x.digitalSourceType) || {};
  return [
    el('p', { textContent: m.issues.length ? `Content Credentials: found, but ${m.issues.join('; ')}.` : `Content Credentials: found and signed${m.bound ? ', and the file is unchanged since it was signed' : ''}.` }),
    facts([['Made by', f.system ? `${f.system} ${f.version || ''}, an AI system` : m.generator?.name], ['Provider', f.provider], ['When', f.time || a.when],
      ['ID', f.id], ['Created or altered', f.content], ['Source type', f.digitalSourceType || a.digitalSourceType], ['Models', (f.models || []).join(', ')]]),
    el('p', { className: 'mk-hint', textContent: 'The signer is a key made in the browser that made the file; no certificate authority vouches for it.' }),
  ];
}

async function checkFiles(files) {
  const out = $('check-result');
  out.replaceChildren(el('p', { textContent: 'Checking, on this device...' }));
  const { checkFile, checkPair } = await credentials();
  const sidecar = files.find((f) => /\.json$/i.test(f.name));
  const parts = [], summary = [];
  for (const file of files.slice(0, 8)) {
    let r, box;
    try {
      r = await checkFile(file);
      if (r.kind === 'ply' && sidecar) {
        try { r.pair = await checkPair(file, sidecar); r.notes = []; } catch { r.notes.push('Its .c2pa.json file could not be read.'); }
      }
      box = el('div', { className: 'mk-check-item' }, el('h3', { textContent: r.name }));
      if (r.manifest) box.append(...describeManifest(r.manifest));
    } catch (e) {
      r = { name: file.name, kind: 'unreadable', notes: [`It could not be read: ${fromPeer(e?.message, 200) || 'it is damaged'}.`], comments: [] };
      box = el('div', { className: 'mk-check-item' }, el('h3', { textContent: r.name }));
    }
    if (r.pair) box.append(el('p', { textContent: r.pair.bound && r.pair.signed ? 'Its .c2pa.json file: signed, and this .ply is unchanged since then.' : `Its .c2pa.json file: ${r.pair.issues.join('; ')}.` }));
    if (r.kind === 'ply' && r.comments.length) box.append(el('ul', {}, ...r.comments.map((c) => el('li', { textContent: c }))));
    if (r.kind === 'picture') {
      box.append(el('p', { textContent: r.watermark
        ? `Watermark: found. Made by the ${r.watermark.system}, an AI system (${r.watermark.made}, ${r.watermark.date}, ID starting ${r.watermark.idStart}).`
        : 'Watermark: none from this maker found. It does not survive resizing, cropping or rotating.' }));
    }
    for (const n of r.notes || []) box.append(el('p', { className: 'mk-hint', textContent: n }));
    parts.push(box);
    summary.push({ name: r.name, kind: r.kind, signed: r.manifest?.signed ?? null, bound: r.manifest?.bound ?? null, watermark: r.watermark?.value ?? null, made: r.watermark?.made ?? r.manifest?.fields?.content ?? null, pair: r.pair ? r.pair.bound && r.pair.signed : null, comments: (r.comments || []).length });
  }
  out.replaceChildren(...parts);
  document.body.dataset.checked = JSON.stringify(summary);
}

// ---- start ----------------------------------------------------------------------------------------------------------

async function main() {
  stageList();
  modelTable();
  $('photo').addEventListener('change', (e) => choosePhoto(e.target.files[0]));
  $('go').addEventListener('click', makeFromPhoto);
  $('check-file').addEventListener('change', (e) => { if (e.target.files.length) checkFiles([...e.target.files]); });
  $('describe').addEventListener('submit', makeFromWords);
  $('forget').addEventListener('click', async () => {
    await ask({ type: 'remove' });
    $('storage-note').textContent = 'The downloaded models were removed from this browser.';
    for (const k of Object.keys(document.body.dataset)) if (k.startsWith('have_')) delete document.body.dataset[k];
    showStorage();
  });
  $('pair-start').addEventListener('click', () => startHosting().catch((e) => { $('pair-status').textContent = `Could not start: ${e.message}`; }));
  $('pair-stop').addEventListener('click', stopHosting);
  $('pair-copy').addEventListener('click', async () => {
    try { await navigator.clipboard.writeText($('pair-link').value); $('pair-status').textContent = 'Link copied.'; } catch { $('pair-link').select(); }
  });
  showStorage();

  if (REMOTE) {
    document.body.dataset.mode = 'remote';
    $('remote').hidden = false;
    $('pair').hidden = true;
    $('engine').hidden = true;
    showWords(null, true);
    $('describe').hidden = true;
    setInputs(false);
    $('photo').disabled = false;
    await startRemote();
    document.body.dataset.ready = 'remote';
    return;
  }

  state.engine = await checkEngine();
  state.backend = state.engine.webgpu ? 'gpu' : 'cpu';
  document.body.dataset.backend = state.backend;
  showEngine();
  showWords(state.engine);
  setInputs(true);
  for (const [key, m] of Object.entries(MODELS)) {
    const have = await ask({ type: 'present', model: m });
    if (have.files === m.files.length) document.body.dataset[`have_${key}`] = 'yes';
  }
  for (const s of STAGES) if (s.model && document.body.dataset[`have_${s.model}`]) setStage(s.key, { status: 'Model already in this browser.' });
  document.body.dataset.ready = state.engine.webgpu ? (state.engine.f16 ? 'gpu-f16' : 'gpu') : 'cpu';
}

main();
