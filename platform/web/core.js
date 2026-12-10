// The platform's compiled core (platform/core, built to web/core.wasm by core/build.sh): streaming SHA-256 whose
// state saves and resumes, and the quantize-on-arrival kernel. Works in a page or a worker.

const PIECE = 1 << 22; // bytes copied into linear memory per call

export async function loadCore(url = new URL('./core.wasm', import.meta.url)) {
  const { instance } = await WebAssembly.instantiateStreaming(fetch(url), {});
  const x = instance.exports;
  const src = x.alloc(PIECE), dst = x.alloc(PIECE), STATE = x.sha256_state_bytes();
  const mem = () => new Uint8Array(x.memory.buffer); // (a fresh view: memory may have grown)
  const hex = (b) => Array.from(b, (v) => v.toString(16).padStart(2, '0')).join('');

  class Sha256 {
    // a new hasher, or one going on from `saved` (bytes from save())
    constructor(saved) {
      if (saved) {
        if (saved.length !== STATE) throw new Error('not a saved SHA-256 state');
        mem().set(saved, src);
        this.h = x.sha256_load(src);
        if (!this.h) throw new Error('not a saved SHA-256 state');
      } else this.h = x.sha256_new();
    }
    update(bytes) {
      for (let o = 0; o < bytes.length; o += PIECE) {
        const p = bytes.subarray(o, o + PIECE);
        mem().set(p, src);
        x.sha256_update(this.h, src, p.length);
      }
      return this;
    }
    save() { x.sha256_save(this.h, src); return mem().slice(src, src + STATE); }
    // the digest as hex; the hasher is gone after this
    hex() { x.sha256_finish(this.h, src); this.h = 0; return hex(mem().subarray(src, src + 32)); }
    free() { if (this.h) x.sha256_free(this.h); this.h = 0; }
  }

  // 16-bit weights (bf16, or f16 when `half`), a multiple of 64 bytes, to Q8_0 blocks (34 bytes per 64 in)
  function q8_0(bytes, half = false) {
    if (bytes.length % 64) throw new Error('Q8_0 takes whole blocks of 32 weights');
    const out = new Uint8Array((bytes.length / 64) * 34), step = PIECE - (PIECE % 64);
    for (let o = 0; o < bytes.length; o += step) {
      const p = bytes.subarray(o, o + step), blocks = p.length / 64;
      mem().set(p, src);
      x.q8_0_from_16(src, blocks, dst, half ? 1 : 0);
      out.set(mem().subarray(dst, dst + blocks * 34), (o / 64) * 34);
    }
    return out;
  }

  const sha256 = (bytes) => new Sha256().update(bytes).hex();
  return { Sha256, q8_0, sha256, STATE_BYTES: STATE };
}
