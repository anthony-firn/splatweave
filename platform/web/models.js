// The model manager, for a dedicated worker: the manifest (the runner's models.json schema), the licence rules, storage
// quota, and downloads that resume after a reload, hash as they stream and quantize on arrival.
//
// - Licences: only ungated models under a permissive licence with no limits (as the runner's PERMISSIVE); anything
//   else is refused. Each model's licence is accepted once, by the visitor, before its first byte is fetched; the
//   acceptance is kept with a fingerprint, and a changed licence asks again.
// - Downloads: HTTPS from the allowed hosts at pinned revisions; Range requests resume where the last checkpoint
//   stopped; SHA-256 runs over the original bytes as they arrive and its state is saved with every checkpoint; a
//   mismatch at the end rejects the download and removes its parts.
// - Quantize on arrival (a file's `quantize: "q8_0"`): a safetensors file's 16-bit weight tensors become Q8_0 blocks
//   as they stream in, the rest is copied; the original is not kept, so a 2-byte weight needs 34/64 of its size here.
//
// OPFS: models/<id>/<path>          the finished file (<path>.q8_0 when quantized)
//       models/<id>/<path>.part     bytes so far (and <path>.q8_0.part)
//       models/<id>/<path>.dl.json  the checkpoint, then the record of the finished file
//       models/accepted.json        licences accepted
import { folder, readJSON, syncHandle, writeAtomic } from './store.js';

export const PERMISSIVE = new Set(['apache-2.0', 'mit', 'bsd-2-clause', 'bsd-3-clause', 'isc', 'zlib', 'cc0-1.0', 'unlicense']);
export const ALLOWED_HOSTS = ['huggingface.co', '.huggingface.co', '.hf.co', 'github.com', '.githubusercontent.com'];
export const QUANTIZE = ['q8_0']; // a file's optional `quantize` (as the runner's QUANTIZE); absent: kept as downloaded
const CHECKPOINT_BYTES = 8 << 20, CHECKPOINT_MS = 1000, MARGIN = 64 << 20, MAX_HEADER = 100 << 20;

export class ModelError extends Error { constructor(m) { super(m); this.name = this.constructor.name; } }
export class LicenceError extends ModelError {}
export class QuotaError extends ModelError {}
export class IntegrityError extends ModelError {}

const HEX40 = /^[0-9a-f]{40}$/, HEX64 = /^[0-9a-f]{64}$/, ID = /^[a-z0-9][a-z0-9._-]{0,63}$/;
const safePath = (p) => typeof p === 'string' && p && !p.startsWith('/') && !/[\\\0]/.test(p) && p.split('/').every((s) => s && s !== '.' && s !== '..');
const b64 = (u) => btoa(String.fromCharCode(...u));
const unb64 = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));

// `allowed`: host names (a leading dot: any subdomain), HTTPS only; an entry with '://' is one exact origin (tests).
export function hostAllowed(url, allowed = ALLOWED_HOSTS) {
  let u;
  try { u = new URL(url); } catch { return false; }
  if (u.username || u.password) return false;
  return allowed.some((h) => (h.includes('://') ? u.origin === h
    : u.protocol === 'https:' && (u.hostname === h || (h.startsWith('.') && u.hostname.endsWith(h)))));
}

export function fileUrl(m, f) {
  if (m.source.kind === 'url') return f.url;
  const enc = (s) => s.split('/').map(encodeURIComponent).join('/');
  return `https://huggingface.co/${enc(m.source.repo)}/resolve/${m.source.revision}/${enc(f.path)}`;
}

export function validate(m, allowed = ALLOWED_HOSTS) {
  const need = (ok, what) => { if (!ok) throw new ModelError(`manifest entry ${JSON.stringify(m?.id)}: ${what}`); };
  need(typeof m.id === 'string' && ID.test(m.id), 'id must be lower-case letters, digits, . _ -');
  const s = m.source || {};
  need(s.kind === 'huggingface' || s.kind === 'url', 'source.kind must be huggingface or url');
  if (s.kind === 'huggingface') {
    need(typeof s.repo === 'string' && /^[\w.-]+\/[\w.-]+$/.test(s.repo), 'source.repo');
    need(HEX40.test(s.revision || ''), 'source.revision must be a commit');
  }
  const l = m.licence || {};
  need(typeof l.spdx === 'string' && typeof l.url === 'string' && l.url.startsWith('https://'), 'licence needs spdx and an https url');
  need(Array.isArray(m.files) && m.files.length, 'files');
  for (const f of m.files) {
    need(safePath(f.path), `unsafe file path ${JSON.stringify(f.path)}`);
    need(Number.isSafeInteger(f.size) && f.size > 0, `${f.path}: size`);
    need(HEX64.test(f.sha256 || ''), `${f.path}: sha256`);
    need(f.quantize == null || (QUANTIZE.includes(f.quantize) && f.path.endsWith('.safetensors')), `${f.path}: quantize must be one of ${QUANTIZE.join(', ')}, on a .safetensors file`);
    need(hostAllowed(fileUrl(m, f), allowed), `${f.path}: url must be https on an allowed host`);
  }
  return m;
}

// Why a model falls outside the licence rules, or null.
export function restricted(m) {
  const l = m.licence || {};
  if (m.gated) return 'gated on its hosting site (needs a login or a licence click)';
  if (!PERMISSIVE.has((l.spdx || '').toLowerCase())) return `licence ${l.spdx} is not one of ${[...PERMISSIVE].join(', ')}`;
  if (l.limits?.length) return `licence limits: ${l.limits.join('; ')}`;
  return null;
}

export const fingerprint = (m) => [m.licence.spdx, m.licence.url, (m.licence.limits || []).join(';'), String(!!m.gated)].join('|');

// What the licence screen shows before a download.
export function describe(m) {
  const bytes = m.files.reduce((a, f) => a + (f.quantize === 'q8_0' ? Math.ceil((f.size * 34) / 64) : f.size), 0);
  return {
    id: m.id, name: m.name || m.id, for: m.for || '', licence: m.licence.name || m.licence.spdx, spdx: m.licence.spdx,
    licence_url: m.licence.url, note: m.licence.note || '', gated: !!m.gated, refused: restricted(m),
    source: m.source.kind === 'huggingface' ? `https://huggingface.co/${m.source.repo} at ${m.source.revision}` : m.files.map((f) => f.url).join(' '),
    download_bytes: m.files.reduce((a, f) => a + f.size, 0), stored_bytes: bytes,
  };
}

// safetensors (8-byte little-endian length, JSON header, data) to the Q8_0 layout: which byte ranges of the input
// become which of the output, and the output's own header.
export function q8Layout(header, headerBytes, f) {
  const SIZE = { BF16: 2, F16: 2, F32: 4, F64: 8, I64: 8, I32: 4, I16: 2, I8: 1, U8: 1, BOOL: 1 };
  const start = headerBytes, tensors = Object.entries(header).filter(([k]) => k !== '__metadata__')
    .sort((a, b) => a[1].data_offsets[0] - b[1].data_offsets[0]);
  const segs = [], out = {};
  let off = 0, prev = 0;
  for (const [name, t] of tensors) {
    const [a, b] = t.data_offsets || [], numel = (t.shape || []).reduce((x, y) => x * y, 1);
    if (!(t.dtype in SIZE) || !Number.isSafeInteger(a) || !Number.isSafeInteger(b) || a < prev || b - a !== numel * SIZE[t.dtype] || start + b > f.size)
      throw new IntegrityError(`${f.path}: header entry ${name} does not fit the file`);
    prev = b;
    const q = (t.dtype === 'BF16' || t.dtype === 'F16') && t.shape.length >= 2 && numel % 32 === 0;
    const len = q ? (numel / 32) * 34 : b - a;
    segs.push({ in: start + a, end: start + b, kind: q ? t.dtype : 'copy', out: off });
    out[name] = { dtype: q ? 'Q8_0' : t.dtype, shape: t.shape, data_offsets: [off, off + len] };
    off += len;
  }
  if (start + prev !== f.size) throw new IntegrityError(`${f.path}: header and file size disagree`);
  const meta = { format: 'splatweave-q8_0/1', source_sha256: f.sha256 };
  let json = JSON.stringify({ __metadata__: meta, ...out });
  json += ' '.repeat((8 - ((8 + json.length) % 8)) % 8);
  const hdr = new Uint8Array(8 + json.length);
  new DataView(hdr.buffer).setBigUint64(0, BigInt(json.length), true);
  hdr.set(new TextEncoder().encode(json), 8);
  for (const s of segs) s.out += hdr.length;
  return { segs, header: hdr, size: hdr.length + off };
}

// The last position at or before `p` where the input can be cut: whole Q8_0 blocks only.
function cleanBefore(segs, p) {
  for (const s of segs) if (p >= s.in && p < s.end) return s.kind === 'copy' ? p : p - ((p - s.in) % 64);
  return p;
}

class Sink { // a .part file written at increasing positions through a synchronous handle
  static async open(dir, name, at) {
    const h = await syncHandle(await dir.getFileHandle(name, { create: true }));
    if (h.getSize() < at) { h.close(); return null; }
    h.truncate(at);
    return Object.assign(new Sink(), { h, at });
  }
  write(bytes) { let n = 0; while (n < bytes.length) n += this.h.write(bytes.subarray(n), { at: this.at + n }); this.at += bytes.length; }
  flush() { this.h.flush(); }
  close() { if (this.h) { this.h.flush(); this.h.close(); this.h = null; } }
}

async function remove(dir, name) { try { await dir.removeEntry(name); } catch (e) { if (e.name !== 'NotFoundError') throw e; } }

export class Models {
  // `core`: loadCore()'s result. `allowed`: hosts (tests pass their own origin). `fetch`: for tests.
  static async open(core, { allowed = ALLOWED_HOSTS, root = null } = {}) {
    const dir = root || await folder(await navigator.storage.getDirectory(), 'models');
    return Object.assign(new Models(), { core, allowed, dir });
  }

  async accepted(m) { const a = (await readJSON(this.dir, 'accepted.json')) || {}; return a[m.id]?.fingerprint === fingerprint(m); }

  // The visitor accepted the licence on the screen describe(m) filled.
  async accept(m) {
    validate(m, this.allowed);
    const why = restricted(m);
    if (why) throw new LicenceError(`${m.id}: ${why}`);
    const a = (await readJSON(this.dir, 'accepted.json')) || {};
    a[m.id] = { licence: m.licence.spdx, url: m.licence.url, fingerprint: fingerprint(m), at: new Date().toISOString() };
    await writeAtomic(this.dir, 'accepted.json', JSON.stringify(a, null, 1));
  }

  async storage() {
    const { quota, usage } = await navigator.storage.estimate();
    return { quota, usage, free: quota - usage, persisted: await navigator.storage.persisted() };
  }

  async ensureSpace(bytes, what) {
    const s = await this.storage();
    if (bytes + MARGIN > s.free)
      throw new QuotaError(`${what} needs ${(bytes / 1e9).toFixed(2)} GB more; this browser lets the site use ${(s.free / 1e9).toFixed(2)} GB more`);
  }

  // Per file: ready (finished and present), partial (bytes so far) or missing (never fetched, rejected or evicted).
  async status(m) {
    const out = [];
    for (const f of m.files) {
      const { dir, name } = await this.#where(m, f, false).catch(() => ({}));
      const ck = dir ? await readJSON(dir, `${name}.dl.json`) : null;
      let state = 'missing';
      if (ck?.stage === 'done') {
        const final = await dir.getFileHandle(ck.out_name).then((h) => h.getFile()).catch(() => null);
        state = final && final.size === ck.out_size ? 'ready' : 'missing';
      } else if (ck) state = 'partial';
      out.push({ path: f.path, state, pos: ck?.pos ?? 0, size: f.size, file: ck?.stage === 'done' ? ck.out_name : null, sha256: ck?.out_sha256 ?? null });
    }
    return out;
  }

  async #where(m, f, create = true) {
    const i = f.path.lastIndexOf('/');
    return { dir: await folder(this.dir, `${m.id}/${f.path.slice(0, i + 1)}`, create), name: f.path.slice(i + 1) };
  }

  // Download (or finish downloading) every file of `m`. onProgress({path, pos, size, resumed_from}).
  async get(m, { onProgress = () => {}, signal } = {}) {
    validate(m, this.allowed);
    const why = restricted(m);
    if (why) throw new LicenceError(`${m.id}: ${why}`);
    if (!(await this.accepted(m))) throw new LicenceError(`${m.id}: its licence (${m.licence.spdx}, ${m.licence.url}) has not been accepted here`);
    const done = [];
    for (const f of m.files) done.push(await this.#file(m, f, onProgress, signal));
    return done;
  }

  async #file(m, f, onProgress, signal) {
    const { dir, name } = await this.#where(m, f);
    const q = f.quantize || null, outName = q ? `${name}.${q}` : name, ckName = `${name}.dl.json`;
    let ck = await readJSON(dir, ckName);
    if (ck && (ck.sha256 !== f.sha256 || ck.size !== f.size || ck.quantize !== q)) ck = null; // the pin changed
    if (ck?.stage === 'done') {
      const have = await dir.getFileHandle(outName).then((h) => h.getFile()).catch(() => null);
      if (have && have.size === ck.out_size) return { path: f.path, file: outName, sha256: ck.out_sha256, size: ck.out_size };
      ck = null; // evicted or removed: fetch again
    }
    if (!ck || ck.stage !== 'verified') {
      const pos0 = ck?.pos || 0;
      await this.ensureSpace((q ? Math.ceil(((f.size - pos0) * 34) / 64) : f.size - pos0), `${m.id}/${f.path}`);
      ck = await this.#stream(m, f, dir, name, outName, q, ck, onProgress, signal);
    }
    // verified: move the part into place, then record it as done
    if (ck.stage === 'verified') {
      const part = await dir.getFileHandle(`${outName}.part`).catch(() => null);
      if (part) await part.move(dir, outName);
      ck.stage = 'done';
      await writeAtomic(dir, ckName, JSON.stringify(ck));
    }
    return { path: f.path, file: outName, sha256: ck.out_sha256, size: ck.out_size };
  }

  async #stream(m, f, dir, name, outName, q, ck, onProgress, signal) {
    const C = this.core, url = fileUrl(m, f), ckName = `${name}.dl.json`;
    const fresh = () => ({ v: 1, url, size: f.size, sha256: f.sha256, quantize: q, out_name: outName, stage: 'downloading', pos: 0, out_pos: 0, header: null, sha_state: null, out_sha_state: null });
    ck = ck || fresh();
    let sink, hash, ohash, layout, pending, sinceCk, lastCk;
    const start = async (c) => {
      ck = c;
      sink?.close(); hash?.free(); ohash?.free();
      sink = await Sink.open(dir, `${outName}.part`, ck.out_pos);
      if (!sink) { ck = fresh(); sink = await Sink.open(dir, `${outName}.part`, 0); } // the part was evicted: start again
      hash = ck.sha_state ? new C.Sha256(unb64(ck.sha_state)) : new C.Sha256();
      ohash = ck.out_sha_state ? new C.Sha256(unb64(ck.out_sha_state)) : new C.Sha256();
      layout = q && ck.header ? q8Layout(ck.header.json, ck.header.bytes, f) : null;
      pending = new Uint8Array(0); sinceCk = 0; lastCk = performance.now();
    };
    const checkpoint = async () => {
      sink.flush();
      Object.assign(ck, { sha_state: b64(hash.save()), out_sha_state: b64(ohash.save()), out_pos: sink.at });
      await writeAtomic(dir, ckName, JSON.stringify(ck));
      sinceCk = 0; lastCk = performance.now();
    };
    const emit = (bytes) => { sink.write(bytes); ohash.update(bytes); };
    const feed = () => { // hash, quantize and write what has arrived, up to the last clean cut
      if (q && !layout) {
        if (pending.length < 8) return;
        const n = Number(new DataView(pending.buffer, pending.byteOffset, 8).getBigUint64(0, true));
        if (n > MAX_HEADER || 8 + n > f.size) throw new IntegrityError(`${f.path}: not a safetensors file`);
        if (pending.length < 8 + n) return;
        let json;
        try { json = JSON.parse(new TextDecoder().decode(pending.subarray(8, 8 + n))); } catch { throw new IntegrityError(`${f.path}: unreadable safetensors header`); }
        ck.header = { json, bytes: 8 + n };
        layout = q8Layout(json, 8 + n, f);
        hash.update(pending.subarray(0, 8 + n));
        emit(layout.header);
        ck.pos = 8 + n; pending = pending.slice(8 + n);
      }
      const end = layout ? cleanBefore(layout.segs, ck.pos + pending.length) : ck.pos + pending.length;
      if (end <= ck.pos) return;
      const data = pending.subarray(0, end - ck.pos);
      if (ck.pos + data.length > f.size) throw new IntegrityError(`${f.path}: more bytes than the manifest's ${f.size}`);
      hash.update(data);
      if (!layout) emit(data);
      else for (const s of layout.segs) {
        const lo = Math.max(ck.pos, s.in), hi = Math.min(end, s.end);
        if (lo >= hi) continue;
        const piece = data.subarray(lo - ck.pos, hi - ck.pos);
        const at = s.kind === 'copy' ? s.out + (lo - s.in) : s.out + ((lo - s.in) / 64) * 34;
        if (at !== sink.at) throw new Error(`internal: output at ${sink.at}, expected ${at}`);
        emit(s.kind === 'copy' ? piece : C.q8_0(piece, s.kind === 'F16'));
      }
      sinceCk += data.length;
      ck.pos = end; pending = pending.slice(data.length);
    };
    try {
      await start(ck);
      const resumedFrom = ck.pos;
      for (let attempt = 0; ck.pos < f.size; attempt++) {
        if (signal?.aborted) throw signal.reason;
        if (attempt > 8) throw new ModelError(`${f.path}: the download keeps stopping at ${ck.pos} of ${f.size} bytes`);
        let res;
        try {
          res = await fetch(url, { headers: ck.pos ? { Range: `bytes=${ck.pos}-` } : {}, cache: 'no-store', signal });
        } catch (e) {
          if (attempt >= 5 || signal?.aborted) throw new ModelError(`${f.path}: download failed: ${e.message}`);
          await new Promise((r) => setTimeout(r, 1000 * 2 ** attempt));
          continue;
        }
        if (!hostAllowed(res.url, this.allowed)) throw new ModelError(`${f.path}: redirected to ${new URL(res.url).origin}, not an allowed host`);
        if (ck.pos && res.status === 200) { sink.close(); await this.#discard(dir, outName, ckName); await start(fresh()); } // no Range support: from the start
        else if (ck.pos && res.status !== 206) throw new ModelError(`${f.path}: HTTP ${res.status}`);
        else if (!ck.pos && res.status !== 200) throw new ModelError(`${f.path}: HTTP ${res.status}`);
        if (res.status === 206 && !(res.headers.get('Content-Range') || '').startsWith(`bytes ${ck.pos}-`))
          throw new ModelError(`${f.path}: the server answered another range (${res.headers.get('Content-Range')})`);
        const reader = res.body.getReader();
        try {
          for (;;) {
            const { done, value } = await reader.read();
            if (done) break;
            const p = new Uint8Array(pending.length + value.length);
            p.set(pending); p.set(value, pending.length); pending = p;
            feed();
            if (sinceCk >= CHECKPOINT_BYTES || performance.now() - lastCk >= CHECKPOINT_MS) {
              await checkpoint();
              onProgress({ path: f.path, pos: ck.pos, size: f.size, resumed_from: resumedFrom });
            }
          }
        } catch (e) {
          if (e instanceof ModelError || signal?.aborted || attempt >= 5) throw e;
          pending = new Uint8Array(0); // the stream broke: go on from the last cut
          continue;
        }
        pending = new Uint8Array(0);
      }
      if (ck.pos !== f.size) throw new IntegrityError(`${f.path}: ${ck.pos} bytes, expected ${f.size}`);
      const got = hash.hex(); hash = null;
      if (got !== f.sha256) throw new IntegrityError(`${f.path}: SHA-256 ${got}, the pin says ${f.sha256}; the download is rejected`);
      sink.close();
      Object.assign(ck, { stage: 'verified', out_size: sink.at, out_pos: sink.at, out_sha256: ohash.hex(), sha_state: null, out_sha_state: null });
      ohash = null;
      await writeAtomic(dir, ckName, JSON.stringify(ck));
      onProgress({ path: f.path, pos: ck.pos, size: f.size, resumed_from: resumedFrom });
      return ck;
    } catch (e) {
      sink?.close(); hash?.free(); ohash?.free();
      if (e instanceof IntegrityError) await this.#discard(dir, outName, ckName);
      throw e;
    }
  }

  async #discard(dir, outName, ckName) {
    await remove(dir, `${outName}.part`);
    await remove(dir, ckName);
  }
}

// Page side (persist() is not offered to workers): ask the browser to keep the site's storage from eviction.
export async function askToKeep() { return navigator.storage?.persist ? navigator.storage.persist() : false; }
