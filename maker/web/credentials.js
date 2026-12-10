// Content Credentials for everything the maker makes, written in this browser: nothing is uploaded.
//
// California's AI Transparency Act (Business and Professions Code 22757 and following, as amended by SB 1000) asks a
// provider of a generative AI system to put a latent disclosure in the pictures it makes: the provider's name, the
// system's name and version, the time and date, a unique identifier and whether the content was created or altered.
// Here that is:
//   - a C2PA manifest (Content Credentials, version 2 claims) embedded in every PNG, with the IPTC
//     trainedAlgorithmicMedia source type and the fields above;
//   - a watermark in the pixels (watermark.js) carrying a short form of the same, which survives metadata stripping;
//     in tests it survives JPEG at quality 50 to 95 and WebP at 80; not resizing, cropping or WebP at 60;
//   - for the .ply, the same fields as header comments, and a .c2pa.json sidecar holding a signed C2PA manifest.
// Anyone reusing this code to offer a generative AI system in California takes on the same duties; see the README.
//
// The manifests are signed with a key made in this browser for the session, under a certificate it issues itself:
// a checker can confirm that a file is unchanged since it was signed and read what it says, but no certificate
// authority vouches for who signed it, so C2PA tools show the signer as unrecognised. A trusted signature would need
// a private key on a server, which this page does not have.

import { embedWatermark, readWatermark, WATERMARK_ALG } from './watermark.js';

export const SYSTEM = {
  provider: 'Anthony Firn (evolvetech.dev)',
  name: 'Splatweave maker',
  version: '0.1.0',
  url: 'https://www.evolvetech.dev/play/splatweave/make/',
};
export const AI_SOURCE = 'http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia';
export const DISCLOSURE_LABEL = 'dev.evolvetech.ai-disclosure';

const enc = new TextEncoder();
const dec = new TextDecoder();

// ---- bytes -----------------------------------------------------------------------------------------------------------

function concat(...parts) {
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of parts) { out.set(p, at); at += p.length; }
  return out;
}
const u32 = (n) => new Uint8Array([n >>> 24, (n >>> 16) & 255, (n >>> 8) & 255, n & 255]);
const sha256 = async (bytes) => new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
const hex = (bytes) => Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
const b64 = (bytes) => btoa(Array.from(bytes, (b) => String.fromCharCode(b)).join(''));
const unb64 = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));

// ---- CBOR (RFC 8949), the subset C2PA uses ---------------------------------------------------------------------------

class Tag { constructor(tag, value) { this.tag = tag; this.value = value; } }

function head(major, n) {
  if (n < 24) return [(major << 5) | n];
  if (n < 256) return [(major << 5) | 24, n];
  if (n < 65536) return [(major << 5) | 25, n >> 8, n & 255];
  return [(major << 5) | 26, ...u32(n)];
}

export function cbor(v) {
  const out = [];
  const put = (x) => {
    if (x === null || x === undefined) out.push(0xf6);
    else if (x === true) out.push(0xf5);
    else if (x === false) out.push(0xf4);
    else if (typeof x === 'number') {
      if (!Number.isInteger(x)) throw new Error('CBOR: only integers here');
      out.push(...(x >= 0 ? head(0, x) : head(1, -1 - x)));
    } else if (typeof x === 'string') { const b = enc.encode(x); out.push(...head(3, b.length)); for (const c of b) out.push(c); }
    else if (x instanceof Uint8Array) { out.push(...head(2, x.length)); for (const c of x) out.push(c); }
    else if (x instanceof Tag) { out.push(...head(6, x.tag)); put(x.value); }
    else if (Array.isArray(x)) { out.push(...head(4, x.length)); x.forEach(put); }
    else if (x instanceof Map) { out.push(...head(5, x.size)); for (const [k, val] of x) { put(k); put(val); } }
    else { const e = Object.entries(x).filter(([, val]) => val !== undefined); out.push(...head(5, e.length)); for (const [k, val] of e) { put(k); put(val); } }
  };
  put(v);
  return new Uint8Array(out);
}

/** Reads CBOR from a file someone chose, so every length is checked against the bytes left and nesting is capped. */
export function uncbor(bytes, maxDepth = 32) {
  let at = 0;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const need = (n) => { if (!(n >= 0) || at + n > bytes.length) throw new Error('CBOR: a length runs past the end'); };
  const take = (info) => {
    if (info < 24) return info;
    if (info === 24) { need(1); return bytes[at++]; }
    if (info === 25) { need(2); const n = view.getUint16(at); at += 2; return n; }
    if (info === 26) { need(4); const n = view.getUint32(at); at += 4; return n; }
    if (info === 27) { need(8); const n = Number(view.getBigUint64(at)); at += 8; return n; }
    throw new Error('CBOR: indefinite lengths are not read here');
  };
  const get = (depth) => {
    if (depth > maxDepth) throw new Error('CBOR: nested too deeply');
    need(1);
    const b = bytes[at++], major = b >> 5, info = b & 31;
    if (major === 7) {
      if (info === 20) return false; if (info === 21) return true; if (info === 22 || info === 23) return null;
      if (info === 25) { need(2); at += 2; return NaN; }
      if (info === 26) { need(4); const f = view.getFloat32(at); at += 4; return f; }
      if (info === 27) { need(8); const f = view.getFloat64(at); at += 8; return f; }
      throw new Error('CBOR: unknown simple value');
    }
    const n = take(info);
    if (major === 0) return n;
    if (major === 1) return -1 - n;
    if (major === 2) { need(n); const s = bytes.subarray(at, at + n); at += n; return s; }
    if (major === 3) { need(n); const s = dec.decode(bytes.subarray(at, at + n)); at += n; return s; }
    if (major === 4) { need(n); const a = []; for (let k = 0; k < n; k++) a.push(get(depth + 1)); return a; } // each item takes a byte or more
    if (major === 5) { need(2 * n); const m = new Map(); for (let k = 0; k < n; k++) { const key = get(depth + 1); m.set(key, get(depth + 1)); } return m; }
    return new Tag(n, get(depth + 1));
  };
  return get(0);
}

/** CBOR maps with text keys as plain objects, for showing. */
function plain(v) {
  if (v instanceof Map) return Object.fromEntries([...v].map(([k, x]) => [String(k), plain(x)]));
  if (Array.isArray(v)) return v.map(plain);
  if (v instanceof Tag) return plain(v.value);
  if (v instanceof Uint8Array) return hex(v);
  return v;
}

// ---- JUMBF (ISO/IEC 19566-5) -------------------------------------------------------------------------------------

const box = (type, payload) => concat(u32(8 + payload.length), enc.encode(type), payload);
const UUID_TAIL = [0x00, 0x11, 0x00, 0x10, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71];
const jtype = (four) => new Uint8Array([...enc.encode(four), ...UUID_TAIL]);
const T = { store: jtype('c2pa'), manifest: jtype('c2ma'), assertions: jtype('c2as'), claim: jtype('c2cl'), signature: jtype('c2cs'), cbor: jtype('cbor'), json: jtype('json') };

function superbox(type, label, ...children) {
  const jumd = box('jumd', concat(type, new Uint8Array([0x03]), enc.encode(label), new Uint8Array([0])));
  return box('jumb', concat(jumd, ...children));
}

/** Boxes in `bytes`: [{ type, start (of the payload), end }]. */
function boxes(bytes, from = 0, to = bytes.length) {
  const out = [], view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let at = from; at + 8 <= to;) {
    const size = view.getUint32(at), type = dec.decode(bytes.subarray(at + 4, at + 8));
    if (size < 8 || at + size > to) throw new Error('JUMBF: a box runs past its end');
    out.push({ type, start: at + 8, end: at + size, boxStart: at });
    at += size;
  }
  return out;
}

/** A JUMBF superbox as { label, type, children, content, bytes }. */
function readSuperbox(bytes, b, depth = 0) {
  if (depth > 8) throw new Error('JUMBF: nested too deeply');
  const [jumd, ...rest] = boxes(bytes, b.start, b.end);
  if (!jumd || jumd.type !== 'jumd' || jumd.end - jumd.start < 17) throw new Error('JUMBF: a superbox without its description');
  const d = bytes.subarray(jumd.start, jumd.end), toggles = d[16];
  let label = '';
  if (toggles & 2) {
    const z = d.indexOf(0, 17);
    if (z < 0) throw new Error('JUMBF: a label without its end');
    label = dec.decode(d.subarray(17, z));
  }
  const node = { label, type: dec.decode(d.subarray(0, 4)), children: [], content: null, inner: bytes.subarray(b.start, b.end) };
  for (const r of rest) {
    if (r.type === 'jumb') node.children.push(readSuperbox(bytes, r, depth + 1));
    else if (!node.content) node.content = bytes.subarray(r.start, r.end);
  }
  return node;
}

// ---- a signing key and certificates made in this browser ----------------------------------------------------------

const der = {
  len(n) { return n < 128 ? [n] : n < 256 ? [0x81, n] : [0x82, n >> 8, n & 255]; },
  tlv(tag, ...parts) { const c = concat(...parts); return new Uint8Array([tag, ...der.len(c.length), ...c]); },
  seq: (...p) => der.tlv(0x30, ...p),
  set: (...p) => der.tlv(0x31, ...p),
  int(bytes) {
    let i = 0;
    while (i < bytes.length - 1 && bytes[i] === 0 && !(bytes[i + 1] & 0x80)) i++;
    const b = bytes.subarray(i);
    return der.tlv(0x02, b[0] & 0x80 ? new Uint8Array([0]) : new Uint8Array(0), b);
  },
  oid(s) {
    const [a, b, ...rest] = s.split('.').map(Number), out = [40 * a + b];
    for (const n of rest) {
      const seven = [];
      let x = n;
      do { seven.unshift(x & 127); x = Math.floor(x / 128); } while (x > 0);
      out.push(...seven.map((v, k) => (k < seven.length - 1 ? v | 128 : v)));
    }
    return der.tlv(0x06, new Uint8Array(out));
  },
  utf8: (s) => der.tlv(0x0c, enc.encode(s)),
  time(d) { const s = d.toISOString(); return der.tlv(0x17, enc.encode(s.slice(2, 4) + s.slice(5, 7) + s.slice(8, 10) + s.slice(11, 13) + s.slice(14, 16) + s.slice(17, 19) + 'Z')); },
  octets: (b) => der.tlv(0x04, b),
  bits: (b) => der.tlv(0x03, new Uint8Array([0]), b),
  bool: () => new Uint8Array([0x01, 0x01, 0xff]),
  ext(oid, critical, value) { return der.seq(der.oid(oid), critical ? der.bool() : new Uint8Array(0), der.octets(value)); },
};
const ECDSA_SHA256 = der.seq(der.oid('1.2.840.10045.4.3.2'));
const SIGN = { name: 'ECDSA', hash: 'SHA-256' };
const name = (cn) => der.seq(der.set(der.seq(der.oid('2.5.4.10'), der.utf8(`${SYSTEM.name}, unverified signer made in the visitor's browser`))), der.set(der.seq(der.oid('2.5.4.3'), der.utf8(cn))));
const rawToDer = (sig) => der.seq(der.int(sig.subarray(0, 32)), der.int(sig.subarray(32)));

async function certificate({ subject, issuer, spki, keyId, issuerKeyId, signer, ca }) {
  const now = Date.now(), serial = crypto.getRandomValues(new Uint8Array(16));
  serial[0] &= 0x7f; serial[0] |= 0x01;
  const extensions = ca
    ? [der.ext('2.5.29.19', true, der.seq(der.bool())), der.ext('2.5.29.15', true, new Uint8Array([0x03, 0x02, 0x01, 0x06])), der.ext('2.5.29.14', false, der.octets(keyId))]
    : [der.ext('2.5.29.19', true, der.seq()), der.ext('2.5.29.15', true, new Uint8Array([0x03, 0x02, 0x07, 0x80])),
      der.ext('2.5.29.37', false, der.seq(der.oid('1.3.6.1.5.5.7.3.4'))), der.ext('2.5.29.14', false, der.octets(keyId)),
      der.ext('2.5.29.35', false, der.seq(der.tlv(0x80, issuerKeyId)))];
  const tbs = der.seq(der.tlv(0xa0, der.int(new Uint8Array([2]))), der.int(serial), ECDSA_SHA256, name(issuer),
    der.seq(der.time(new Date(now - 3600e3)), der.time(new Date(now + 3 * 365 * 86400e3))), name(subject), spki,
    der.tlv(0xa3, der.seq(...extensions)));
  const sig = new Uint8Array(await crypto.subtle.sign(SIGN, signer, tbs));
  return der.seq(tbs, ECDSA_SHA256, der.bits(rawToDer(sig)));
}

let session = null;
/** One key and certificate chain for this page: made the first time something is signed, never stored or sent. */
function signingKey() {
  session ||= (async () => {
    const gen = () => crypto.subtle.generateKey({ name: 'ECDSA', namedCurve: 'P-256' }, false, ['sign', 'verify']);
    const [ca, ee] = await Promise.all([gen(), gen()]);
    const [caSpki, eeSpki] = await Promise.all([ca, ee].map(async (k) => new Uint8Array(await crypto.subtle.exportKey('spki', k.publicKey))));
    const caId = (await sha256(caSpki)).subarray(0, 20), eeId = (await sha256(eeSpki)).subarray(0, 20);
    const caCert = await certificate({ subject: 'Splatweave maker session authority', issuer: 'Splatweave maker session authority', spki: caSpki, keyId: caId, signer: ca.privateKey, ca: true });
    const eeCert = await certificate({ subject: 'Splatweave maker session signer', issuer: 'Splatweave maker session authority', spki: eeSpki, keyId: eeId, issuerKeyId: caId, signer: ca.privateKey });
    return { key: ee.privateKey, chain: [eeCert, caCert] };
  })();
  return session;
}

// ---- the manifest ----------------------------------------------------------------------------------------------------

/**
 * What a file says about itself. made: 'created' (made by the system) or 'altered' (the visitor's photo, changed by
 * it). what: a sentence on how. models: the model names used.
 */
export function disclosure({ made = 'created', what, models, title, format }) {
  // title is a generic description chosen by the page, never the visitor's file name or words.
  const id = crypto.randomUUID();
  return { id, urn: `urn:uuid:${id}`, time: new Date().toISOString().replace(/\.\d+Z$/, 'Z'), made, what, models, title, format };
}

function assertions(d, watermark) {
  const agent = { name: SYSTEM.name, version: SYSTEM.version };
  const out = [];
  const ingredient = d.made === 'altered'
    ? { label: 'c2pa.ingredient.v3', data: { relationship: 'parentOf', 'dc:title': 'the photo the visitor chose (not included)', 'dc:format': 'image/png' } }
    : null;
  const edit = { action: d.made === 'altered' ? 'c2pa.edited' : 'c2pa.created', digitalSourceType: AI_SOURCE, softwareAgent: agent, when: d.time, description: d.what };
  out.push({ label: 'c2pa.actions.v2', data: { actions: ingredient ? [{ action: 'c2pa.opened' }, edit] : [edit] }, ingredient });
  if (ingredient) out.push(ingredient);
  out.push({ label: DISCLOSURE_LABEL, data: {
    statement: `AI-generated: ${d.made} by an AI system, the ${SYSTEM.name}.`,
    provider: SYSTEM.provider, system: SYSTEM.name, version: SYSTEM.version, url: SYSTEM.url,
    time: d.time, id: d.urn, content: d.made, digitalSourceType: AI_SOURCE, models: d.models,
    ...(watermark ? { watermark: { alg: WATERMARK_ALG, value: watermark } } : {}),
  } });
  return out;
}

async function assertionBox(label, data) { return superbox(T.cbor, label, box('cbor', cbor(data))); }
// A hashed reference covers the superbox's description and content, not its own 8-byte header.
async function hashedUri(label, boxBytes) { return { url: `self#jumbf=c2pa.assertions/${label}`, hash: await sha256(boxBytes.subarray(8)) }; }

/**
 * A C2PA manifest store for `d`, bound to an asset by a data hash: `hash` is the SHA-256 of the asset without the
 * bytes [start, start + length) where this store will sit. layout(size) gives { start, length } for a store of `size`
 * bytes, and the store is built until its size and the exclusion agree.
 */
async function manifestStore(d, assetHash, layout, watermark) {
  const { key, chain } = await signingKey();
  const manifestLabel = `urn:c2pa:${crypto.randomUUID()}`;
  const build = async (exclusion, hash) => {
    const list = assertions(d, watermark);
    const made = [];
    // Ingredients first, so the actions can point at them by hash.
    const byLabel = new Map();
    for (const a of list.filter((x) => x.label.startsWith('c2pa.ingredient'))) byLabel.set(a.label, await assertionBox(a.label, a.data));
    for (const a of list) {
      if (byLabel.has(a.label)) continue;
      if (a.label === 'c2pa.actions.v2' && a.ingredient) {
        const ref = await hashedUri(a.ingredient.label, byLabel.get(a.ingredient.label));
        a.data.actions[0].parameters = { ingredients: [ref] };
      }
      byLabel.set(a.label, await assertionBox(a.label, a.data));
    }
    const hashBox = await assertionBox('c2pa.hash.data', { exclusions: exclusion ? [exclusion] : [], name: 'jumbf manifest', alg: 'sha256', hash, pad: new Uint8Array(0) });
    const all = [...list.filter((a) => a.label.startsWith('c2pa.ingredient')).map((a) => [a.label, byLabel.get(a.label)]),
      ...list.filter((a) => !a.label.startsWith('c2pa.ingredient')).map((a) => [a.label, byLabel.get(a.label)]), ['c2pa.hash.data', hashBox]];
    for (const [label, b] of all) made.push(await hashedUri(label, b));
    const claim = cbor({
      instanceID: `xmp:iid:${d.id}`, 'dc:title': d.title,
      claim_generator_info: { name: SYSTEM.name, version: SYSTEM.version },
      signature: 'self#jumbf=c2pa.signature', created_assertions: made, alg: 'sha256',
    });
    const protectedHeader = cbor(new Map([[1, -7], [33, chain]]));
    const toSign = cbor(['Signature1', protectedHeader, new Uint8Array(0), claim]);
    const sig = new Uint8Array(await crypto.subtle.sign(SIGN, key, toSign));
    const cose = cbor(new Tag(18, [protectedHeader, new Map(), null, sig]));
    return superbox(T.store, 'c2pa', superbox(T.manifest, manifestLabel,
      superbox(T.assertions, 'c2pa.assertions', ...all.map(([, b]) => b)),
      superbox(T.claim, 'c2pa.claim.v2', box('cbor', claim)),
      superbox(T.signature, 'c2pa.signature', box('cbor', cose))));
  };
  let size = 0, store = null;
  for (let k = 0; k < 4; k++) {
    store = await build(layout && layout(size), assetHash);
    if (store.length === size) return store;
    size = store.length;
  }
  throw new Error('the manifest size did not settle');
}

// ---- PNG -------------------------------------------------------------------------------------------------------------

const CRC = new Uint32Array(256).map((_, n) => { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; return c >>> 0; });
function crc32(bytes) { let c = ~0; for (const b of bytes) c = CRC[(c ^ b) & 255] ^ (c >>> 8); return ~c >>> 0; }
const PNG_HEAD = 33; // signature (8) and the IHDR chunk (25): the manifest goes right after them

/**
 * A PNG of `image` (ImageData) with a watermark in its pixels and Content Credentials embedded: returns
 * { blob, disclosure }. `d` comes from disclosure().
 */
export async function stampPng(image, d) {
  const mark = embedWatermark(image, { made: d.made, id: d.id, time: d.time });
  const canvas = new OffscreenCanvas(image.width, image.height);
  canvas.getContext('2d').putImageData(image, 0, 0);
  const png = new Uint8Array(await (await canvas.convertToBlob({ type: 'image/png' })).arrayBuffer());
  const store = await manifestStore({ ...d, format: 'image/png' }, await sha256(png), (size) => ({ start: PNG_HEAD, length: size + 12 }), mark.value);
  const type = enc.encode('caBX'), chunk = concat(u32(store.length), type, store, u32(crc32(concat(type, store))));
  return { blob: new Blob([png.subarray(0, PNG_HEAD), chunk, png.subarray(PNG_HEAD)], { type: 'image/png' }), disclosure: d, watermark: mark };
}

// ---- the .ply --------------------------------------------------------------------------------------------------------

/** The disclosure as .ply header comments (one line each, no line breaks inside). */
export function plyComments(d) {
  return [
    `AI-generated: ${d.made} by an AI system, the ${SYSTEM.name} (${SYSTEM.url}), with ${d.models.join(', ')}`,
    `provider: ${SYSTEM.provider}`,
    `system: ${SYSTEM.name} ${SYSTEM.version}`,
    `time: ${d.time}`,
    `id: ${d.urn}`,
    `content: ${d.made} by the system (${d.what})`,
    `digital source type: ${AI_SOURCE}`,
    `credentials: a C2PA manifest in the .c2pa.json file made with this one`,
  ].map((s) => `comment ${s.replace(/[\r\n]+/g, ' ')}\n`).join('');
}

/** Puts the comments in a .ply's header (after its format line) and returns { ply, sidecar (JSON text) }. */
export async function stampPly(ply, d) {
  const head = dec.decode(ply.subarray(0, 400));
  const at = head.indexOf('\n', head.indexOf('format ')) + 1;
  const out = concat(ply.subarray(0, at), enc.encode(plyComments(d)), ply.subarray(at));
  const hash = await sha256(out);
  const store = await manifestStore({ ...d, format: 'application/x-ply' }, hash, null, null);
  const sidecar = {
    about: `Content Credentials for a .ply file (${d.title}): it was ${d.made} by an AI system. The manifest below is a standard C2PA manifest store (base64), bound to the .ply by its SHA-256.`,
    provider: SYSTEM.provider, system: `${SYSTEM.name} ${SYSTEM.version}`, url: SYSTEM.url,
    time: d.time, id: d.urn, content: d.made, digitalSourceType: AI_SOURCE, models: d.models,
    file: { bytes: out.length, sha256: hex(hash) },
    c2pa: { format: 'application/c2pa', manifest_store_base64: b64(store) },
  };
  return { ply: out, sidecar: JSON.stringify(sidecar, null, 1) };
}

// ---- checking a file -------------------------------------------------------------------------------------------------

/** Reads a manifest store: { fields, signed (claim signature checks out), bound (the asset hash matches), issues }. */
async function readStore(store, assetBytes, where) {
  const issues = [];
  const first = boxes(store)[0];
  if (!first || first.type !== 'jumb') throw new Error('not a C2PA manifest store');
  const top = readSuperbox(store, first);
  const manifest = top.children.at(-1);
  const pick = (node, label) => node?.children.find((c) => c.label === label || c.label.startsWith(`${label}.`));
  const assertionStore = pick(manifest, 'c2pa.assertions'), claimNode = pick(manifest, 'c2pa.claim'), sigNode = pick(manifest, 'c2pa.signature');
  if (!assertionStore || !claimNode || !sigNode) throw new Error('the manifest is missing a part');
  const claimBytes = boxes(claimNode.inner).map((b) => claimNode.inner.subarray(b.start, b.end))[1];
  if (!claimBytes) throw new Error('the manifest has no claim');
  const claim = uncbor(claimBytes);
  if (!(claim instanceof Map)) throw new Error('the claim is not a map');
  const found = new Map(assertionStore.children.map((a) => [a.label, a]));
  const refs = claim.get('created_assertions') || claim.get('assertions') || [];
  for (const ref of Array.isArray(refs) ? refs.slice(0, 64) : []) {
    if (!(ref instanceof Map) || typeof ref.get('url') !== 'string' || !(ref.get('hash') instanceof Uint8Array)) { issues.push('a reference in the claim is malformed'); continue; }
    const label = ref.get('url').split('/').pop(), node = found.get(label);
    if (!node || hex(await sha256(node.inner)) !== hex(ref.get('hash'))) issues.push(`the ${label} part does not match its hash`);
  }
  const read = (label) => (found.get(label)?.content ? uncbor(found.get(label).content) : null);
  const fields = plain(read(DISCLOSURE_LABEL) || new Map());
  const actions = plain(read('c2pa.actions.v2') || read('c2pa.actions') || new Map()).actions || [];
  const data = read('c2pa.hash.data');
  let bound = false;
  if (data instanceof Map && assetBytes) {
    const ex = (data.get('exclusions') || [])[0];
    if (ex && !(ex instanceof Map && Number.isSafeInteger(ex.get('start')) && Number.isSafeInteger(ex.get('length')))) throw new Error('the data hash is malformed');
    const kept = ex ? concat(assetBytes.subarray(0, ex.get('start')), assetBytes.subarray(ex.get('start') + ex.get('length'))) : assetBytes;
    bound = hex(await sha256(kept)) === hex(data.get('hash'));
    if (!bound) issues.push(`the ${where} was changed after it was signed`);
  }
  let signed = false;
  try {
    const sigBytes = boxes(sigNode.inner).map((b) => sigNode.inner.subarray(b.start, b.end))[1];
    const cose = uncbor(sigBytes).value;
    const [protectedHeader, , , sig] = cose;
    const chain = uncbor(protectedHeader).get(33);
    const spki = certSpki(Array.isArray(chain) ? chain[0] : chain);
    const pub = await crypto.subtle.importKey('spki', spki, { name: 'ECDSA', namedCurve: 'P-256' }, false, ['verify']);
    signed = await crypto.subtle.verify(SIGN, pub, sig, cbor(['Signature1', protectedHeader, new Uint8Array(0), claimBytes]));
  } catch { /* reported below */ }
  if (!signed) issues.push('the signature does not check out');
  return { fields, actions, generator: plain(claim.get('claim_generator_info')), signed, bound, issues };
}

/** The SubjectPublicKeyInfo of a DER certificate. */
function certSpki(cert) {
  const read = (b, at) => {
    let len = b[at + 1], h = 2;
    if (len & 0x80) { const n = len & 0x7f; len = 0; for (let k = 0; k < n; k++) len = len * 256 + b[at + 2 + k]; h = 2 + n; }
    return { tag: b[at], start: at + h, end: at + h + len, at };
  };
  const tbs = read(cert, read(cert, 0).start);
  let at = tbs.start;
  const fields = [];
  while (at < tbs.end) { const f = read(cert, at); fields.push(f); at = f.end; }
  const offset = fields[0].tag === 0xa0 ? 1 : 0;
  const spki = fields[offset + 5];
  return cert.subarray(spki.at, spki.end);
}

/** Width and height from a PNG, JPEG or WebP header, without decoding it; null when they cannot be read. */
function pictureSize(bytes) {
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength), n = bytes.length;
  if (bytes[0] === 0x89 && n >= 24) return { width: v.getUint32(16), height: v.getUint32(20) };
  if (bytes[0] === 0xff && bytes[1] === 0xd8) {
    for (let at = 2; at + 9 < n;) {
      if (bytes[at] !== 0xff) return null;
      const marker = bytes[at + 1], len = v.getUint16(at + 2);
      if (marker >= 0xc0 && marker <= 0xcf && ![0xc4, 0xc8, 0xcc].includes(marker)) return { width: v.getUint16(at + 7), height: v.getUint16(at + 5) };
      at += 2 + len;
    }
    return null;
  }
  if (n >= 30 && dec.decode(bytes.subarray(12, 16)) === 'VP8X') return { width: 1 + (bytes[24] | (bytes[25] << 8) | (bytes[26] << 16)), height: 1 + (bytes[27] | (bytes[28] << 8) | (bytes[29] << 16)) };
  if (n >= 30 && dec.decode(bytes.subarray(12, 16)) === 'VP8 ') return { width: v.getUint16(26, true) & 0x3fff, height: v.getUint16(28, true) & 0x3fff };
  if (n >= 25 && dec.decode(bytes.subarray(12, 16)) === 'VP8L') {
    const b = v.getUint32(21, true);
    return { width: 1 + (b & 0x3fff), height: 1 + ((b >> 14) & 0x3fff) };
  }
  return null;
}
const MOST_PIXELS = 40e6, MOST_BYTES = 64 << 20;

function pngStore(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let at = 8; at + 12 <= bytes.length;) {
    const len = view.getUint32(at), type = dec.decode(bytes.subarray(at + 4, at + 8));
    if (type === 'caBX') return bytes.subarray(at + 8, at + 8 + len);
    at += 12 + len;
  }
  return null;
}

/** What a file says about where it came from: { kind, manifest, watermark, comments, notes }. Nothing is uploaded. */
export async function checkFile(file) {
  const out = { name: file.name, kind: 'other', manifest: null, watermark: null, comments: [], notes: [] };
  if (file.size > MOST_BYTES) { out.notes.push('This file is larger than 64 MB; this page does not check files that large.'); return out; }
  const bytes = new Uint8Array(await file.arrayBuffer());
  const isPng = bytes[0] === 0x89 && dec.decode(bytes.subarray(1, 4)) === 'PNG';
  const isJpeg = bytes[0] === 0xff && bytes[1] === 0xd8;
  const isWebp = dec.decode(bytes.subarray(0, 4)) === 'RIFF' && dec.decode(bytes.subarray(8, 12)) === 'WEBP';
  if (isPng || isJpeg || isWebp) {
    out.kind = 'picture';
    let store = null;
    try { store = isPng ? pngStore(bytes) : null; } catch { out.notes.push('This PNG is damaged.'); }
    if (store) {
      try { out.manifest = await readStore(store, bytes, 'picture'); } catch (e) { out.notes.push(`Its Content Credentials could not be read: ${e.message}.`); }
    } else if (!isPng) out.notes.push('This page reads Content Credentials only from PNG files; for other files, use the checker linked below.');
    else out.notes.push('No Content Credentials in this PNG.');
    const size = pictureSize(bytes);
    if (!size || !size.width || !size.height || size.width * size.height > MOST_PIXELS) {
      out.notes.push('Its size could not be read, or it is over 40 megapixels, so its watermark was not looked for.');
      return out;
    }
    try {
      const bitmap = await createImageBitmap(file, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
      if (bitmap.width * bitmap.height > MOST_PIXELS) throw new Error('too large');
      const c = new OffscreenCanvas(bitmap.width, bitmap.height), ctx = c.getContext('2d');
      ctx.drawImage(bitmap, 0, 0);
      out.watermark = readWatermark(ctx.getImageData(0, 0, bitmap.width, bitmap.height));
    } catch { out.notes.push('This browser could not read the picture\'s pixels.'); }
  } else if (dec.decode(bytes.subarray(0, 4)) === 'ply\n' || dec.decode(bytes.subarray(0, 4)) === 'ply\r') {
    out.kind = 'ply';
    const end = dec.decode(bytes.subarray(0, 8000)).indexOf('end_header');
    out.comments = dec.decode(bytes.subarray(0, end < 0 ? 0 : end)).split(/\r?\n/).filter((l) => l.startsWith('comment ')).slice(0, 40).map((l) => l.slice(8, 400));
    if (!out.comments.length) out.notes.push('No comments in this .ply\'s header.');
    out.notes.push('Choose its .c2pa.json file too, to check that the .ply is unchanged.');
  } else if (file.name.endsWith('.json')) {
    out.kind = 'sidecar';
    try {
      const j = JSON.parse(dec.decode(bytes));
      if (typeof j?.c2pa?.manifest_store_base64 !== 'string') throw new Error('no manifest');
      out.manifest = await readStore(unb64(j.c2pa.manifest_store_base64), null, '.ply');
      out.sidecar = j;
    } catch { out.notes.push('This is not a .c2pa.json file from the maker.'); }
  } else {
    out.notes.push('This page checks PNG, JPEG and WebP pictures, .ply files and .c2pa.json files.');
  }
  return out;
}

/** Checks a .ply against its .c2pa.json: true when the .ply is unchanged since the sidecar was signed. */
export async function checkPair(plyFile, sidecarFile) {
  const ply = new Uint8Array(await plyFile.arrayBuffer());
  const j = JSON.parse(await sidecarFile.text());
  const result = await readStore(unb64(j.c2pa.manifest_store_base64), ply, '.ply');
  return result;
}
