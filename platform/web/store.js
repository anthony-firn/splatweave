// The project store in the origin private file system (OPFS). For a dedicated worker: it writes through synchronous
// access handles, which only workers have.
//
// A project is a folder, projects/<name>/, laid out as the runner's: project.json, events.jsonl, state.json, work/, out/.
// - events.jsonl is the truth. Appending one complete line, then flushing, commits it. A torn last line (the tab died
//   while writing it) was never committed: opening the project cuts it off.
// - state.json is a snapshot, {events: n, state}, written atomically every few events. Opening loads it and replays
//   the events after it with the same reduce function, so the state after a crash is the state of the committed events.
// - Files are written atomically: a temporary file, flushed, then moved over the old one; a reader sees the old or the
//   new content, never a mix.
// - A Web Lock held while the project is open keeps a second tab from running it; the browser lets go of it when the
//   tab closes or dies.

const enc = new TextEncoder(), dec = new TextDecoder();

export class Busy extends Error { constructor(m) { super(m); this.name = 'Busy'; } }

export async function folder(root, path, create = true) {
  let d = root;
  for (const p of path.split('/').filter(Boolean)) d = await d.getDirectoryHandle(p, { create });
  return d;
}

function split(path) {
  const i = path.lastIndexOf('/');
  return [path.slice(0, i + 1), path.slice(i + 1)];
}

// A synchronous access handle on `fh`. Another context's handle on the same file (a tab that just closed or died) is
// let go of a moment later, so this waits up to about two seconds for it.
export async function syncHandle(fh) {
  for (let i = 0; ; i++) {
    try { return await fh.createSyncAccessHandle(); } catch (e) {
      if (e.name !== 'NoModificationAllowedError' || i >= 20) throw e;
      await new Promise((r) => setTimeout(r, 100));
    }
  }
}

// Write `bytes` to `name` in `dir` atomically.
export async function writeAtomic(dir, name, bytes) {
  if (typeof bytes === 'string') bytes = enc.encode(bytes);
  const tmp = await dir.getFileHandle(`${name}.tmp`, { create: true });
  const h = await syncHandle(tmp);
  try {
    h.truncate(0);
    let at = 0;
    while (at < bytes.length) at += h.write(bytes.subarray(at), { at });
    h.flush();
  } finally { h.close(); }
  await tmp.move(dir, name);
}

export async function readBytes(dir, name) {
  let fh;
  try { fh = await dir.getFileHandle(name); } catch (e) { if (e.name === 'NotFoundError') return null; throw e; }
  return new Uint8Array(await (await fh.getFile()).arrayBuffer());
}

export async function readJSON(dir, name) {
  const b = await readBytes(dir, name);
  if (!b) return null;
  try { return JSON.parse(dec.decode(b)); } catch { return null; }
}

// Hold the Web Lock `name` until release() is called; null if another tab holds it.
export function holdLock(name) {
  return new Promise((resolve, reject) => {
    let release;
    const held = new Promise((r) => { release = r; });
    navigator.locks.request(name, { ifAvailable: true }, (lock) => {
      resolve(lock ? release : null);
      return lock ? held : undefined;
    }).catch(reject);
  });
}

export class Project {
  // Open (or create) projects/<name>. `reduce(state, event)` must be pure: the state is rebuilt from events with it.
  static async open(name, reduce, { initial = {}, snapshotEvery = 16, meta = {} } = {}) {
    if (!/^[\w.-]+$/.test(name)) throw new Error(`bad project name ${name}`);
    const release = await holdLock(`splatweave:project:${name}`);
    if (!release) throw new Busy(`project ${name} is open in another tab`);
    try {
      const root = await navigator.storage.getDirectory();
      const dir = await folder(root, `projects/${name}`);
      const p = new Project(name, dir, reduce, snapshotEvery, release);
      if (!(await readJSON(dir, 'project.json'))) await writeAtomic(dir, 'project.json', JSON.stringify({ name, format: 'splatweave-project/1', ...meta }));
      p.meta = await readJSON(dir, 'project.json');
      await p.#load(initial);
      return p;
    } catch (e) { release(); throw e; }
  }

  constructor(name, dir, reduce, snapshotEvery, release) {
    Object.assign(this, { name, dir, reduce, snapshotEvery, release });
  }

  async #load(initial) {
    const fh = await this.dir.getFileHandle('events.jsonl', { create: true });
    this.log = await syncHandle(fh);
    const size = this.log.getSize(), all = new Uint8Array(size);
    let at = 0;
    while (at < size) { const n = this.log.read(all.subarray(at), { at }); if (!n) break; at += n; }
    const end = all.lastIndexOf(10) + 1; // after the last complete line
    this.torn = size - end;
    if (this.torn) { this.log.truncate(end); this.log.flush(); }
    this.size = end;
    const lines = end ? dec.decode(all.subarray(0, end - 1)).split('\n') : [];
    const snap = await readJSON(this.dir, 'state.json');
    let state = structuredClone(initial), from = 0;
    if (snap && Number.isInteger(snap.events) && snap.events <= lines.length) { state = snap.state; from = snap.events; }
    for (let i = from; i < lines.length; i++) state = this.reduce(state, JSON.parse(lines[i]));
    this.state = state;
    this.events = lines.length;
    this.replayed = lines.length - from;
  }

  // Commit one event: append it (the commit point), then fold it into the state. Returns the new state.
  async commit(event) {
    const line = enc.encode(JSON.stringify(event) + '\n');
    let at = 0;
    while (at < line.length) at += this.log.write(line.subarray(at), { at: this.size + at });
    this.log.flush();
    this.size += line.length;
    this.state = this.reduce(this.state, event);
    this.events++;
    if (this.events % this.snapshotEvery === 0) await this.snapshot();
    return this.state;
  }

  snapshot() { return writeAtomic(this.dir, 'state.json', JSON.stringify({ events: this.events, state: this.state })); }

  // Files under the project folder, by path ('work/clip-3/step-2.bin'); written atomically.
  async writeFile(path, bytes) { const [d, n] = split(path); return writeAtomic(await folder(this.dir, d), n, bytes); }
  async readFile(path) {
    const [d, n] = split(path);
    try { return await readBytes(await folder(this.dir, d, false), n); } catch (e) { if (e.name === 'NotFoundError') return null; throw e; }
  }

  async eventsList() {
    const all = new Uint8Array(this.size);
    this.log.read(all, { at: 0 });
    return this.size ? dec.decode(all.subarray(0, this.size - 1)).split('\n').map((l) => JSON.parse(l)) : [];
  }

  close() {
    if (this.log) { this.log.flush(); this.log.close(); this.log = null; }
    this.release();
  }
}
