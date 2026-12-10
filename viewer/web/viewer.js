// The Splatweave viewer: open a 3D Gaussian file (.ply or .splat) or build a sample, and turn it. The file is read in
// this tab by a worker; it is never uploaded.
import { SplatRenderer, lookAt } from './render.js';
import { SAMPLES } from './procedural.js';

const $ = (id) => document.getElementById(id);
const statusLine = $('status'), stage = $('stage'), canvas = $('canvas'), picker = $('file'), colorBox = $('color');
const root = document.documentElement;
const MAX_WIDTH = 1600, ASPECT = 9 / 16, FOCAL = 1.1, FIRST = 'robot';
// Which way is up in the file: the columns are the world directions of the orbit's x, y (up) and z axes.
const UP = { y: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], '-y': [[1, 0, 0], [0, -1, 0], [0, 0, -1]], z: [[1, 0, 0], [0, 0, 1], [0, -1, 0]] };

const state = { up: 'y', center: [0, 0, 0], size: 1, yaw: 0.65, pitch: 0.3, distance: 2, loaded: false, loading: false, count: 0,
  background: [0.87, 0.88, 0.9], what: '' };
let renderer = null;

function say(text, kind) {
  statusLine.textContent = text;
  if (kind) root.dataset.swState = kind;
}

try {
  renderer = new SplatRenderer(canvas);
} catch (error) {
  say(`${error.message} The viewer needs WebGL2 to draw.`, 'error');
}

// ---- camera ----
function camera(width, height) {
  const U = UP[state.up], c = state.center, cp = Math.cos(state.pitch);
  const o = [state.distance * cp * Math.sin(state.yaw), state.distance * Math.sin(state.pitch), state.distance * cp * Math.cos(state.yaw)];
  const eye = [0, 1, 2].map((k) => c[k] + U[0][k] * o[0] + U[1][k] * o[1] + U[2][k] * o[2]);
  return { ...lookAt(eye, c, FOCAL * width, width, height, U[1]), near: 0.01 * state.distance };
}

function home() {
  state.yaw = 0.65; state.pitch = 0.3; state.distance = 2.5 * state.size;
}

// ---- drawing and sorting ----
const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
let frame = 0, frames = 0, sortBusy = false, sortWanted = false, spare = null, sorts = 0, firstSortMs = 0;

function size() {
  const width = Math.max(160, Math.min(MAX_WIDTH, Math.round(stage.clientWidth * (window.devicePixelRatio || 1))));
  return [width, Math.round(width * ASPECT)];
}

function draw() {
  frame = 0;
  if (!renderer || !state.loaded) return;
  if (renderer.busy()) { request(); return; } // (the last picture is not finished: draw the newest view once it is)
  const [width, height] = size();
  if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
  renderer.draw(camera(width, height), width, height, state.background);
  root.dataset.swFrames = String(++frames);
}

function request() {
  if (!frame) frame = requestAnimationFrame(draw);
}

function sort() {
  if (!state.loaded) return;
  if (sortBusy) { sortWanted = true; return; }
  sortBusy = true; sortWanted = false;
  const [width, height] = size(), cam = camera(width, height);
  worker.postMessage({ type: 'sort', eye: cam.eye, forward: cam.forward, order: spare }, spare ? [spare.buffer] : []);
  spare = null;
}

function moved() { request(); sort(); }

const mb = (bytes) => `${(bytes / 1e6).toFixed(1)} MB`;

worker.onmessage = (event) => {
  const m = event.data;
  if (m.type === 'error') { state.loading = false; say(`Could not open ${state.what}: ${m.message}`, 'error'); return; }
  if (m.type === 'loaded') {
    state.loading = false;
    try {
      renderer.setData(m.data.tex, m.data.width, m.data.height, m.count);
      renderer.setColor(m.sh);
    } catch (error) { state.loaded = false; say(`Could not draw ${m.name}: ${error.message}`, 'error'); return; }
    Object.assign(state, { loaded: true, count: m.count, center: m.center, size: m.size });
    colorBox.disabled = !m.sh; colorBox.checked = Boolean(m.sh);
    root.dataset.swCount = String(m.count); root.dataset.swDegree = String(m.sh ? m.degree : 0); root.dataset.swReadMs = String(Math.round(m.readMs));
    const color = m.sh ? `color that changes with direction to degree ${m.degree}` : m.colorDropped
      ? 'base color only (its color that changes with direction does not fit in the textures of this device)' : 'base color only';
    state.summary = `${m.name}: ${m.count.toLocaleString('en-US')} Gaussians, ${mb(m.bytes)}, ${color}. Read in ${Math.max(1, Math.round(m.readMs))} ms`;
    say(`${state.summary}.`, 'sorting');
    spare = null; sortBusy = false; sorts = 0; firstSortMs = 0;
    home(); moved();
  } else if (m.type === 'sorted') {
    sortBusy = false;
    if (m.stale || !m.order || m.order.length !== state.count) { if (state.loaded) sort(); return; }
    renderer.setOrder(m.order);
    spare = m.order; sorts++;
    request();
    if (sorts === 1) { firstSortMs = m.ms; say(`${state.summary}; sorted for each new viewpoint in ${Math.max(1, Math.round(firstSortMs))} ms.`, 'drawn'); }
    root.dataset.swSorts = String(sorts); root.dataset.swSortMs = String(Math.round(m.ms));
    if (sortWanted) sort();
  }
};
worker.onerror = (event) => { state.loading = false; say(`The worker failed: ${event.message || 'unknown error'}`, 'error'); };

function load(message, what) {
  if (!renderer) return;
  state.loaded = false; state.loading = true; state.what = what;
  say(`Reading ${what}...`, 'loading');
  request();
  worker.postMessage({ ...message, maxTexture: renderer.maxTexture });
}

function openFile(file) {
  if (file) load({ type: 'open', file }, `${file.name} (${mb(file.size)})`);
}

// ---- controls ----
function press(row, button) {
  for (const b of row.querySelectorAll('button')) b.setAttribute('aria-pressed', String(b === button));
}

function chip(label, onClick) {
  const b = document.createElement('button');
  b.type = 'button'; b.className = 'sw-chip'; b.setAttribute('aria-pressed', 'false');
  b.textContent = label;
  b.addEventListener('click', () => onClick(b));
  return b;
}

const sampleRow = $('samples'), upRow = $('up');
for (const kind of SAMPLES) {
  sampleRow.append(chip(kind[0].toUpperCase() + kind.slice(1), (b) => { press(sampleRow, b); load({ type: 'sample', kind }, `the ${kind} example`); }));
}
for (const [key, label] of [['y', '+Y'], ['-y', '-Y'], ['z', '+Z']]) {
  const b = chip(label, (button) => { state.up = key; press(upRow, button); moved(); });
  b.setAttribute('aria-label', `Up is ${label}`);
  upRow.append(b);
}
press(upRow, upRow.querySelector('button'));

picker.addEventListener('change', () => { press(sampleRow, null); openFile(picker.files[0]); picker.value = ''; });
colorBox.addEventListener('change', () => { if (renderer) { renderer.shOn = colorBox.checked && !colorBox.disabled; request(); } });
$('reset').addEventListener('click', () => { home(); moved(); });

// Drop a file anywhere on the page (and never let the browser navigate to it).
let dragDepth = 0;
window.addEventListener('dragenter', (e) => { e.preventDefault(); dragDepth++; stage.classList.add('dropping'); });
window.addEventListener('dragleave', () => { if (--dragDepth <= 0) { dragDepth = 0; stage.classList.remove('dropping'); } });
window.addEventListener('dragover', (e) => { e.preventDefault(); if (e.dataTransfer) e.dataTransfer.dropEffect = 'copy'; });
window.addEventListener('drop', (e) => {
  e.preventDefault(); dragDepth = 0; stage.classList.remove('dropping');
  const file = e.dataTransfer && e.dataTransfer.files[0];
  if (file) { press(sampleRow, null); openFile(file); }
});

// ---- turning ----
const pointers = new Map();
let pinch = 0;

stage.addEventListener('pointerdown', (e) => {
  if (!state.loaded) return;
  stage.setPointerCapture(e.pointerId);
  pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (pointers.size === 2) { const [a, b] = [...pointers.values()]; pinch = Math.hypot(a.x - b.x, a.y - b.y); }
});
stage.addEventListener('pointermove', (e) => {
  const p = pointers.get(e.pointerId);
  if (!p) return;
  if (pointers.size === 2) {
    p.x = e.clientX; p.y = e.clientY;
    const [a, b] = [...pointers.values()], now = Math.hypot(a.x - b.x, a.y - b.y);
    if (pinch > 0 && now > 0) zoom(pinch / now);
    pinch = now;
    return;
  }
  state.yaw -= (e.clientX - p.x) * 0.006;
  state.pitch = Math.max(-1.5, Math.min(1.5, state.pitch + (e.clientY - p.y) * 0.006));
  p.x = e.clientX; p.y = e.clientY;
  moved();
});
for (const type of ['pointerup', 'pointercancel']) stage.addEventListener(type, (e) => { pointers.delete(e.pointerId); pinch = 0; });

function zoom(factor) {
  state.distance = Math.max(0.05 * state.size, Math.min(20 * state.size, state.distance * factor));
  moved();
}

stage.addEventListener('wheel', (e) => {
  if (!state.loaded) return;
  e.preventDefault();
  zoom(Math.exp(e.deltaY * 0.001));
}, { passive: false });

canvas.addEventListener('keydown', (e) => {
  if (!state.loaded) return;
  const step = 0.1;
  if (e.key === 'ArrowLeft') state.yaw += step; else if (e.key === 'ArrowRight') state.yaw -= step;
  else if (e.key === 'ArrowUp') state.pitch = Math.min(1.5, state.pitch + step); else if (e.key === 'ArrowDown') state.pitch = Math.max(-1.5, state.pitch - step);
  else if (e.key === '+' || e.key === '=') { e.preventDefault(); zoom(0.85); return; } else if (e.key === '-') { e.preventDefault(); zoom(1.18); return; }
  else if (e.key.toLowerCase() === 'r') home(); else return;
  e.preventDefault(); moved();
});

new ResizeObserver(() => request()).observe(stage);
canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); state.loaded = false; say('The 3D context was lost. Reload the page to draw again.', 'error'); });

// From the maker (#made): the last object it made, read from this browser's storage, with z up as the maker writes it.
async function openMade() {
  try {
    const root = await navigator.storage.getDirectory();
    const file = await (await (await root.getDirectoryHandle('made')).getFileHandle('latest.ply')).getFile();
    state.up = 'z'; press(upRow, upRow.querySelector('button:last-child'));
    load({ type: 'open', file }, `the object you made (${mb(file.size)}, AI-generated)`);
  } catch {
    say('No object made in the maker was found in this browser.', 'error');
  }
}

if (renderer) {
  if (location.hash === '#made') openMade();
  else sampleRow.querySelector('button:nth-child(' + (SAMPLES.indexOf(FIRST) + 1) + ')').click();
}
