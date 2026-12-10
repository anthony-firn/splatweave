// "Use this computer from your phone": a person's phone drives the maker on their own computer. Ported from Evolve LLM
// (github.com/anthony-firn/evolve-llm, commit 017a9a7: web/devices.mjs Pairing and Link, web/swarm-signal.mjs,
// web/swarm-protocol.mjs frames, web/relay-directory.mjs event checks), with its own protocol name so the two never
// pair with each other.
//
// The computer shows a link holding a random code (80 bits), new for every link and kept nowhere. A page that opens
// it reads the code, takes it out of the address bar, and finds the computer through public
// Nostr relays, on a topic derived from the code. Each side proves it knows the code (an HMAC of its role and a key
// made for this visit), so seeing the topic on a relay is not enough to join, and only a computer ('host') and a phone
// ('remote') connect. Connection offers are encrypted to their one recipient (ECDH, then AES-GCM), so relays never see
// addresses; the data then goes device to device over a WebRTC data channel, encrypted end to end. STUN servers
// (Cloudflare, Google) tell each device its public address; there is no TURN relay, so some pairs of networks cannot
// connect. Relays and STUN servers see the devices' IP addresses, never the photo or the result.

import { getSharedSecret, schnorr } from './vendor/noble-secp256k1.js';

export const PAIR_PROTOCOL = 'splatweave-pair/1';
export const NOSTR_RELAYS = Object.freeze(['wss://relay.damus.io', 'wss://nos.lol', 'wss://relay.primal.net', 'wss://offchain.pub']);
export const ICE_SERVERS = [{ urls: ['stun:stun.cloudflare.com:3478', 'stun:stun.l.google.com:19302'] }];
const SIGNAL_KIND = 25075; // ephemeral: relays pass these to current subscribers and do not keep them
const PREFIX = 'splatweave-pair:';
const FRAME = 64 * 1024;   // data frames, under every browser's message size limit
const MAX_PAYLOAD = 64 << 20; // the largest message either side accepts (a photo, the views, the .ply)
const MAX_PENDING = 64 << 20; // all messages still arriving, together
const MAX_HEADER = 1 << 20;   // a message's JSON header
const ALPHABET = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789';

const enc = new TextEncoder();
const hexToBytes = (hex) => Uint8Array.from(hex.match(/../g) ?? [], (b) => parseInt(b, 16));
const bytesToHex = (bytes) => Array.from(new Uint8Array(bytes), (b) => b.toString(16).padStart(2, '0')).join('');
const b64 = (bytes) => btoa(String.fromCharCode(...bytes));
const unb64 = (text) => Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
const HEX64 = /^[0-9a-f]{64}$/, HEX128 = /^[0-9a-f]{128}$/;

/** A new pairing code: 16 characters (80 bits), shown in groups of four. */
export function newCode() {
  const r = crypto.getRandomValues(new Uint8Array(16));
  return Array.from(r, (b) => ALPHABET[b & 31]).join('').match(/.{4}/g).join('-');
}

export const normalizeCode = (c) => String(c || '').toUpperCase().replace(/[^A-Z0-9]/g, '').slice(0, 16);

async function hmac(code, text) {
  const key = await crypto.subtle.importKey('raw', enc.encode(`${PAIR_PROTOCOL}:${code}`), { name: 'HMAC', hash: 'SHA-256' }, false, ['sign']);
  return bytesToHex(await crypto.subtle.sign('HMAC', key, enc.encode(text)));
}

async function topicFor(code) {
  return bytesToHex(await crypto.subtle.digest('SHA-256', enc.encode(`${PAIR_PROTOCOL}:topic:${code}`)));
}

// ---- Nostr events (NIP-01) ------------------------------------------------------------------------------------------

async function eventId(ev) {
  return bytesToHex(await crypto.subtle.digest('SHA-256', enc.encode(JSON.stringify([0, ev.pubkey, ev.created_at, ev.kind, ev.tags, ev.content]))));
}

async function verifyEvent(ev) {
  if (!ev || typeof ev !== 'object') return false;
  const { id, pubkey, sig, created_at: createdAt, kind, tags, content } = ev;
  if (!HEX64.test(id ?? '') || !HEX64.test(pubkey ?? '') || !HEX128.test(sig ?? '')) return false;
  if (!Number.isSafeInteger(createdAt) || createdAt < 0 || !Number.isSafeInteger(kind) || typeof content !== 'string') return false;
  if (!Array.isArray(tags) || !tags.every((t) => Array.isArray(t) && t.every((v) => typeof v === 'string'))) return false;
  if ((await eventId(ev)) !== id) return false;
  try { return await schnorr.verifyAsync(hexToBytes(sig), hexToBytes(id), hexToBytes(pubkey)); } catch { return false; }
}

/** Finding the other device through public relays: presence on a topic, and messages encrypted to one recipient. */
class Signal {
  constructor({ relays = NOSTR_RELAYS, onEvent = () => {} } = {}) {
    this.relays = relays;
    this.onEvent = onEvent;
    this.secret = crypto.getRandomValues(new Uint8Array(32));
    this.pubkey = bytesToHex(schnorr.getPublicKey(this.secret));
    this.sockets = new Map();
    this.seen = new Set();
    this.topics = [];
    this.keys = new Map();
    this.closed = false;
  }

  now() { return Math.floor(Date.now() / 1000); }

  start(topics) {
    this.topics = topics.map((t) => PREFIX + t);
    for (const url of this.relays) this.connect(url, 0);
  }

  connect(url, attempt) {
    if (this.closed) return;
    let ws;
    try { ws = new WebSocket(url); } catch { return; }
    this.sockets.set(url, ws);
    ws.onopen = () => {
      const since = this.now() - 30;
      ws.send(JSON.stringify(['REQ', 'pair', { kinds: [SIGNAL_KIND], '#t': this.topics, since }, { kinds: [SIGNAL_KIND], '#p': [this.pubkey], since }]));
      if (this.presence !== undefined) this.publish(this.topics.map((t) => ['t', t]), this.presence, ws).catch(() => {});
    };
    ws.onmessage = (m) => this.receive(m.data);
    ws.onclose = () => {
      if (this.sockets.get(url) === ws) this.sockets.delete(url);
      if (!this.closed && attempt < 6) setTimeout(() => this.connect(url, attempt + 1), 2000 * 2 ** attempt);
    };
    ws.onerror = () => {};
  }

  async receive(raw) {
    if (typeof raw !== 'string' || raw.length > 262144) return;
    let msg;
    try { msg = JSON.parse(raw); } catch { return; }
    if (!Array.isArray(msg) || msg[0] !== 'EVENT' || !msg[2]) return;
    const ev = msg[2];
    if (ev.kind !== SIGNAL_KIND || ev.pubkey === this.pubkey || this.seen.has(ev.id)) return;
    if (Math.abs(this.now() - ev.created_at) > 120) return;
    // Only a correctly signed event is remembered, so a forged copy cannot hide the real one.
    if (!(await verifyEvent(ev).catch(() => false)) || this.seen.has(ev.id)) return;
    this.seen.add(ev.id);
    if (this.seen.size > 4096) this.seen.delete(this.seen.values().next().value);
    const to = ev.tags.find((t) => t[0] === 'p')?.[1];
    if (to === this.pubkey) {
      const data = await this.decrypt(ev.pubkey, ev.content).catch(() => null);
      if (data) this.onEvent('message', ev.pubkey, data);
    } else if (!to) {
      const topics = ev.tags.filter((t) => t[0] === 't' && t[1]?.startsWith(PREFIX)).map((t) => t[1].slice(PREFIX.length));
      if (topics.length) this.onEvent('presence', ev.pubkey, topics, typeof ev.content === 'string' ? ev.content : '');
    }
  }

  async key(peer) {
    if (!this.keys.has(peer)) {
      const shared = getSharedSecret(this.secret, hexToBytes('02' + peer)).subarray(1, 33);
      const base = await crypto.subtle.importKey('raw', shared, 'HKDF', false, ['deriveKey']);
      this.keys.set(peer, await crypto.subtle.deriveKey({ name: 'HKDF', hash: 'SHA-256', salt: enc.encode(PAIR_PROTOCOL), info: new Uint8Array() },
        base, { name: 'AES-GCM', length: 256 }, false, ['encrypt', 'decrypt']));
    }
    return this.keys.get(peer);
  }

  async encrypt(peer, data) {
    const iv = crypto.getRandomValues(new Uint8Array(12));
    const ct = new Uint8Array(await crypto.subtle.encrypt({ name: 'AES-GCM', iv }, await this.key(peer), enc.encode(JSON.stringify(data))));
    const out = new Uint8Array(12 + ct.length);
    out.set(iv); out.set(ct, 12);
    return b64(out);
  }

  async decrypt(peer, content) {
    const raw = unb64(content);
    const pt = await crypto.subtle.decrypt({ name: 'AES-GCM', iv: raw.subarray(0, 12) }, await this.key(peer), raw.subarray(12));
    return JSON.parse(new TextDecoder().decode(pt));
  }

  async publish(tags, content, only = null) {
    const ev = { pubkey: this.pubkey, created_at: this.now(), kind: SIGNAL_KIND, tags, content };
    ev.id = await eventId(ev);
    ev.sig = bytesToHex(await schnorr.signAsync(hexToBytes(ev.id), this.secret));
    const text = JSON.stringify(['EVENT', ev]);
    for (const ws of only ? [only] : this.sockets.values()) if (ws.readyState === 1) ws.send(text);
  }

  announce(content = '') {
    this.presence = content;
    return this.publish(this.topics.map((t) => ['t', t]), content);
  }

  async send(peer, data) {
    return this.publish([['p', peer]], await this.encrypt(peer, data));
  }

  close() {
    this.closed = true;
    for (const ws of this.sockets.values()) try { ws.close(); } catch { /* closed */ }
    this.sockets.clear();
  }
}

// ---- messages over the data channel ---------------------------------------------------------------------------------

function encodeFrame(id, at, bytes) {
  const out = new Uint8Array(8 + bytes.byteLength), v = new DataView(out.buffer);
  v.setUint32(0, id); v.setUint32(4, at);
  out.set(bytes, 8);
  return out;
}

function decodeFrame(buf) {
  const u = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
  const v = new DataView(u.buffer, u.byteOffset, u.byteLength);
  return { id: v.getUint32(0), at: v.getUint32(4), bytes: u.subarray(8) };
}

/** Messages over a data channel: a JSON header, then its payload (if any) in binary frames. Sends are queued so two
 * payloads never interleave. */
export class Link {
  constructor(dc, onMessage = () => {}) {
    this.dc = dc;
    this.onMessage = onMessage;
    this.incoming = new Map();
    this.pending = 0;
    this.seq = 0;
    this.queue = Promise.resolve();
    dc.binaryType = 'arraybuffer';
    dc.bufferedAmountLowThreshold = 1 << 20;
    dc.onmessage = (m) => this.receive(m.data);
  }

  get open() { return this.dc.readyState === 'open'; }

  send(msg, payload = null) {
    const body = payload ? new Uint8Array(payload.buffer ?? payload, payload.byteOffset ?? 0, payload.byteLength) : null;
    const run = async () => {
      if (!this.open) throw new Error('The other device is not connected.');
      const mid = ++this.seq;
      this.dc.send(JSON.stringify({ ...msg, mid, bytes: body ? body.byteLength : 0 }));
      for (let at = 0; body && at < body.byteLength; at += FRAME) {
        if (this.dc.bufferedAmount > 8 << 20) {
          await new Promise((r) => {
            this.dc.addEventListener('bufferedamountlow', r, { once: true });
            this.dc.addEventListener('close', r, { once: true });
          });
        }
        if (!this.open) throw new Error('The other device disconnected.');
        this.dc.send(encodeFrame(mid, at, body.subarray(at, Math.min(at + FRAME, body.byteLength))));
      }
    };
    const p = this.queue.then(run);
    this.queue = p.catch(() => {});
    return p;
  }

  receive(data) {
    if (typeof data === 'string') {
      if (data.length > MAX_HEADER) return;
      let m;
      try { m = JSON.parse(data); } catch { return; }
      if (!m || typeof m !== 'object' || typeof m.t !== 'string' || !Number.isSafeInteger(m.mid)) return;
      const n = Number(m.bytes) || 0;
      if (n === 0) { this.onMessage(m, null); return; }
      // Room is made for a payload only up to its own limit and to what all unfinished payloads may hold together.
      if (!Number.isSafeInteger(n) || n < 0 || n > MAX_PAYLOAD || this.incoming.has(m.mid) || this.pending + n > MAX_PENDING) return;
      this.incoming.set(m.mid, { msg: m, buf: new Uint8Array(n), got: 0 });
      this.pending += n;
      return;
    }
    if (!(data instanceof ArrayBuffer) || data.byteLength < 8 || data.byteLength > FRAME + 8) return;
    const f = decodeFrame(data);
    const r = this.incoming.get(f.id);
    if (!r || f.at + f.bytes.byteLength > r.buf.byteLength) return;
    r.buf.set(f.bytes, f.at);
    r.got += f.bytes.byteLength;
    if (r.got >= r.buf.byteLength) {
      this.incoming.delete(f.id);
      this.pending -= r.buf.byteLength;
      this.onMessage(r.msg, r.buf);
    }
  }

  close() {
    this.incoming.clear(); this.pending = 0;
    try { this.dc.close(); } catch { /* closed */ }
  }
}

function gathered(pc, ms) {
  if (pc.iceGatheringState === 'complete') return Promise.resolve();
  return new Promise((resolve) => {
    const t = setTimeout(resolve, ms);
    pc.addEventListener('icegatheringstatechange', () => {
      if (pc.iceGatheringState === 'complete') { clearTimeout(t); resolve(); }
    });
  });
}

/** Finds the other device with the same code and opens a Link to it. role: 'host' (the computer that runs the
 * models) or 'remote' (the phone that uses it). onLink(link, peer) when one connects; onClose(peer) when it goes. */
export class Pairing {
  constructor({ code, role, onLink, onClose = () => {}, relays, iceServers = ICE_SERVERS }) {
    this.code = normalizeCode(code);
    this.role = role;
    this.other = { host: 'remote', remote: 'host' }[role];
    if (!this.other) throw new Error(`unknown pairing role ${role}`);
    this.onLink = onLink;
    this.onClose = onClose;
    this.relays = relays;
    this.iceServers = iceServers;
    this.peers = new Map();
    this.lastAnnounce = 0;
  }

  async start() {
    this.topic = await topicFor(this.code);
    this.signal = new Signal({ ...(this.relays && { relays: this.relays }), onEvent: (kind, from, data, content) => this.onSignal(kind, from, data, content).catch(() => {}) });
    this.proof = await hmac(this.code, `${this.role}:${this.signal.pubkey}`);
    this.signal.start([this.topic]);
    this.timer = setInterval(() => this.announce(true), 20000);
    setTimeout(() => this.announce(true), 500);
  }

  announce(force = false) {
    const now = Date.now();
    if (!force && now - this.lastAnnounce < 3000) return;
    this.lastAnnounce = now;
    this.signal.announce(`${this.role}.${this.proof}`).catch(() => {});
  }

  async knows(peer, proof) {
    return typeof proof === 'string' && proof === await hmac(this.code, `${this.other}:${peer}`);
  }

  async onSignal(kind, from, data, content) {
    if (kind === 'presence') {
      const [role, proof] = String(content).split('.');
      if (role !== this.other || !data.includes(this.topic) || this.peers.has(from) || !(await this.knows(from, proof))) return;
      // The page with the smaller key makes the offer; the other answers its announcement.
      if (this.signal.pubkey < from) await this.connect(from).catch(() => this.drop(from));
      else this.announce();
    } else if (data?.type === 'offer' && typeof data.sdp === 'string' && (await this.knows(from, data.proof))) {
      await this.accept(from, data.sdp).catch(() => this.drop(from));
    } else if (data?.type === 'answer' && typeof data.sdp === 'string' && (await this.knows(from, data.proof))) {
      await this.peers.get(from)?.pc.setRemoteDescription({ type: 'answer', sdp: data.sdp }).catch(() => this.drop(from));
    }
  }

  peer(from) {
    const pc = new RTCPeerConnection({ iceServers: this.iceServers });
    const p = { pc, link: null };
    this.peers.set(from, p);
    pc.onconnectionstatechange = () => { if (['failed', 'closed'].includes(pc.connectionState)) this.drop(from); };
    return p;
  }

  channel(from, p, dc) {
    dc.onopen = () => { p.link = new Link(dc); this.onLink(p.link, from); };
    dc.onclose = () => this.drop(from);
  }

  async connect(from) {
    const p = this.peer(from);
    this.channel(from, p, p.pc.createDataChannel('splatweave-pair', { ordered: true }));
    await p.pc.setLocalDescription(await p.pc.createOffer());
    await gathered(p.pc, 3000);
    await this.signal.send(from, { type: 'offer', sdp: p.pc.localDescription.sdp, proof: this.proof });
  }

  async accept(from, sdp) {
    if (this.peers.has(from)) return;
    const p = this.peer(from);
    p.pc.ondatachannel = (e) => this.channel(from, p, e.channel);
    await p.pc.setRemoteDescription({ type: 'offer', sdp });
    await p.pc.setLocalDescription(await p.pc.createAnswer());
    await gathered(p.pc, 3000);
    await this.signal.send(from, { type: 'answer', sdp: p.pc.localDescription.sdp, proof: this.proof });
  }

  drop(from) {
    const p = this.peers.get(from);
    if (!p) return;
    this.peers.delete(from);
    p.link?.close();
    try { p.pc.close(); } catch { /* closed */ }
    if (p.link) this.onClose(from);
  }

  stop() {
    clearInterval(this.timer);
    for (const id of [...this.peers.keys()]) this.drop(id);
    this.signal?.close();
  }
}
