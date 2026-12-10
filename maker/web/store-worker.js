// Model files in this browser's private storage (the origin-private file system). Downloads stream straight to disk,
// are checked with SHA-256 as they arrive, and resume from where they stopped. A file counts as present only once its
// checksum matched; that is recorded in a small ".ok" file beside it.
import { Sha256 } from './sha256.js';

const PIECE = 8 << 20; // write and hash in pieces of 8 MB
let abort = null;

const folderName = (model) => `${model.repo.replace('/', '__')}@${model.revision}`;
const fileName = (path) => path.replaceAll('/', '__');

async function folder(model, create) {
  const root = await navigator.storage.getDirectory();
  const models = await root.getDirectoryHandle('models', { create });
  return models.getDirectoryHandle(folderName(model), { create });
}

async function exists(dir, name) {
  try { await dir.getFileHandle(name); return true; } catch { return false; }
}

async function readText(dir, name) {
  try { return await (await (await dir.getFileHandle(name)).getFile()).text(); } catch { return null; }
}

async function present(model) {
  let dir;
  try { dir = await folder(model, false); } catch { return { have: 0, files: 0 }; }
  let have = 0, files = 0;
  for (const [path, size, sha] of model.files) {
    if ((await readText(dir, fileName(path) + '.ok')) === sha) { have += size; files++; }
  }
  return { have, files };
}

async function download(model, urls, post) {
  abort = new AbortController();
  const dir = await folder(model, true);
  const total = model.files.reduce((s, f) => s + f[1], 0);
  let done = 0, fetched = 0; // fetched: bytes that came over the network this time, for the speed shown
  const began = performance.now();
  for (const [path, size, sha] of model.files) {
    const name = fileName(path);
    if ((await readText(dir, name + '.ok')) === sha) { done += size; post({ type: 'progress', done, total, fetched, began }); continue; }
    const handle = await (await dir.getFileHandle(name, { create: true })).createSyncAccessHandle();
    try {
      let hash = new Sha256();
      let at = handle.getSize();
      if (at > size) { handle.truncate(0); at = 0; }
      // What is already on disk from an earlier, interrupted download: hash it, then ask only for the rest.
      for (let off = 0; off < at; off += PIECE) {
        const part = new Uint8Array(Math.min(PIECE, at - off));
        handle.read(part, { at: off });
        hash.update(part);
      }
      done += at;
      if (at < size) {
        const response = await fetch(urls[path], { signal: abort.signal, headers: at ? { Range: `bytes=${at}-` } : {}, credentials: 'omit', referrerPolicy: 'no-referrer' });
        if (!(response.ok || response.status === 206)) throw new Error(`${path}: the server answered ${response.status}`);
        if (at && response.status !== 206) { handle.truncate(0); hash = new Sha256(); done -= at; at = 0; }
        const reader = response.body.getReader();
        for (;;) {
          const { done: end, value } = await reader.read();
          if (end) break;
          handle.write(value, { at });
          hash.update(value);
          at += value.length; done += value.length; fetched += value.length;
          if (at > size) throw new Error(`${path}: more bytes than the ${size} expected`);
          post({ type: 'progress', done, total, fetched, began });
        }
      }
      handle.flush();
      if (at !== size) throw new Error(`${path}: ${at} of ${size} bytes arrived`);
      const got = hash.hex();
      if (got !== sha) {
        handle.truncate(0);
        throw new Error(`${path}: the checksum does not match (expected ${sha.slice(0, 12)}..., got ${got.slice(0, 12)}...); the file was deleted`);
      }
    } finally {
      handle.close();
    }
    const ok = await (await dir.getFileHandle(name + '.ok', { create: true })).createSyncAccessHandle();
    const text = new TextEncoder().encode(sha);
    ok.truncate(0); ok.write(text, { at: 0 }); ok.flush(); ok.close();
  }
  return total;
}

async function remove() {
  const root = await navigator.storage.getDirectory();
  try { await root.removeEntry('models', { recursive: true }); } catch { /* nothing kept */ }
}

self.onmessage = async ({ data }) => {
  const post = (m) => self.postMessage({ ...m, id: data.id });
  try {
    if (data.type === 'present') post({ type: 'present', ...(await present(data.model)) });
    else if (data.type === 'download') post({ type: 'done', bytes: await download(data.model, data.urls, post) });
    else if (data.type === 'cancel') abort?.abort();
    else if (data.type === 'remove') { await remove(); post({ type: 'removed' }); }
  } catch (error) {
    post({ type: 'error', message: error.name === 'AbortError' ? 'Stopped. What arrived is kept, and the download goes on from there next time.' : String(error.message || error) });
  }
};
