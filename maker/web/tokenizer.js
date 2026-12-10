// The picture model's tokenizer (Qwen2's byte-level BPE), from its vocab.json and merges.txt: words to token ids.
// Checked against Hugging Face's tokenizers library on the same files (see the maker's tests).

// The pre-tokenizer's pattern from tokenizer.json, with its (?i:...) group spelled out for JavaScript.
const SPLIT = /'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD]|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu;

// GPT-2's map from bytes to printable characters, which the vocabulary is written in.
function byteMap() {
  const keep = [];
  for (let b = 33; b <= 126; b++) keep.push(b);
  for (let b = 161; b <= 172; b++) keep.push(b);
  for (let b = 174; b <= 255; b++) keep.push(b);
  const map = new Array(256);
  let extra = 0;
  for (let b = 0; b < 256; b++) map[b] = String.fromCodePoint(keep.includes(b) ? b : 256 + extra++);
  return map;
}

export class Tokenizer {
  /** vocab: the parsed vocab.json; merges: merges.txt's text; special: { token: id } for tokens never split. */
  constructor(vocab, merges, special) {
    this.vocab = vocab;
    this.special = special;
    this.ranks = new Map();
    let rank = 0;
    for (const line of merges.split('\n')) {
      if (!line || line.startsWith('#version')) continue;
      this.ranks.set(line, rank++);
    }
    this.bytes = byteMap();
    this.cache = new Map();
    const escaped = Object.keys(special).sort((a, b) => b.length - a.length).map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
    this.specialSplit = new RegExp(`(${escaped.join('|')})`);
  }

  #bpe(word) {
    const hit = this.cache.get(word);
    if (hit) return hit;
    let parts = [...word];
    while (parts.length > 1) {
      let best = -1, bestRank = Infinity;
      for (let i = 0; i < parts.length - 1; i++) {
        const r = this.ranks.get(parts[i] + ' ' + parts[i + 1]);
        if (r !== undefined && r < bestRank) { bestRank = r; best = i; }
      }
      if (best < 0) break;
      const a = parts[best], b = parts[best + 1], merged = [];
      for (let i = 0; i < parts.length; i++) {
        if (i < parts.length - 1 && parts[i] === a && parts[i + 1] === b) { merged.push(a + b); i++; } else merged.push(parts[i]);
      }
      parts = merged;
    }
    const ids = parts.map((p) => {
      const id = this.vocab[p];
      if (id === undefined) throw new Error(`tokenizer: "${p}" is not in the vocabulary`);
      return id;
    });
    this.cache.set(word, ids);
    return ids;
  }

  encode(text) {
    const ids = [];
    const utf8 = new TextEncoder();
    for (const piece of text.normalize('NFC').split(this.specialSplit)) {
      if (!piece) continue;
      if (piece in this.special) { ids.push(this.special[piece]); continue; }
      for (const word of piece.match(SPLIT) ?? []) {
        let mapped = '';
        for (const b of utf8.encode(word)) mapped += this.bytes[b];
        ids.push(...this.#bpe(mapped));
      }
    }
    return ids;
  }
}

/** The picture model's prompt: Qwen3's chat template for one user message, with thinking switched off. */
export const chatPrompt = (text) => `<|im_start|>user\n${text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`;
