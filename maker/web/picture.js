// Stage 1: a picture from words, with FLUX.2 klein 4B (three ONNX graphs and a flow-matching loop). Each graph runs
// in its own worker, ended before the next opens, so a 6 GB card only ever holds one of them.
import { MODELS } from './models.js';
import { readStored, openStage, runOnce } from './stage.js';
import { Tokenizer, chatPrompt } from './tokenizer.js';

const TEXT = 512;      // prompt tokens, padded
const CHANNELS = 128;  // per image token (32 latent channels in 2 x 2 patches)
const PAD = 151643;    // <|endoftext|>

/** The checkpoint's flow-matching sigmas: linspace(1, 1/steps) shifted by FLUX.2's empirical mu. */
export function schedule(steps, tokens) {
  const a1 = 8.73809524e-5, b1 = 1.89833333, a2 = 0.00016927, b2 = 0.45666666;
  let mu;
  if (tokens > 4300) mu = a2 * tokens + b2;
  else {
    const m200 = a2 * tokens + b2, m10 = a1 * tokens + b1, a = (m200 - m10) / 190;
    mu = a * steps + (m200 - 200 * a);
  }
  const e = Math.exp(mu), sigmas = [];
  for (let i = 0; i < steps; i++) {
    const t = steps === 1 ? 1 : 1 + (1 / steps - 1) * (i / (steps - 1));
    sigmas.push(e / (e + (1 / t - 1)));
  }
  return [...sigmas, 0];
}

/** Seeded standard normal noise (xorshift and Box-Muller), so a seed gives the same picture again. */
export function noise(count, seed) {
  const out = new Float32Array(count);
  let s = (seed >>> 0) || 1;
  const next = () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return (s >>> 8) / 16777216; };
  for (let i = 0; i < count; i += 2) {
    const r = Math.sqrt(-2 * Math.log(Math.max(next(), 1e-7))), a = 2 * Math.PI * next();
    out[i] = r * Math.cos(a);
    if (i + 1 < count) out[i + 1] = r * Math.sin(a);
  }
  return out;
}

/** Position ids [t, h, w, l]: picture tokens vary h and w, prompt tokens vary l. */
function ids(rows, cols, text) {
  const img = new BigInt64Array(rows * cols * 4), txt = new BigInt64Array(text * 4);
  for (let h = 0, k = 0; h < rows; h++) for (let w = 0; w < cols; w++, k += 4) { img[k + 1] = BigInt(h); img[k + 2] = BigInt(w); }
  for (let l = 0; l < text; l++) txt[4 * l + 3] = BigInt(l);
  return { img, txt };
}

let tokenizer = null;
async function tokens(prompt) {
  const m = MODELS.picture;
  tokenizer ??= new Tokenizer(JSON.parse(await readStored(m, 'tokenizer/vocab.json')), await readStored(m, 'tokenizer/merges.txt'),
    JSON.parse(await readStored(m, 'tokenizer/added_tokens.json')));
  const got = tokenizer.encode(chatPrompt(prompt)).slice(0, TEXT);
  const input = new BigInt64Array(TEXT).fill(BigInt(PAD)), mask = new BigInt64Array(TEXT);
  got.forEach((id, i) => { input[i] = BigInt(id); mask[i] = 1n; });
  return { input, mask, count: got.length };
}

/** Draws the picture: { width, height, data: RGBA }, with timings. status(text) reports progress. */
export async function drawPicture({ prompt, seed = 1, size = 512, steps = 4, status = () => {} }) {
  const m = MODELS.picture, times = {};
  const rows = size / 16, cols = size / 16, n = rows * cols;
  let t = performance.now();
  const lap = (key) => { const now = performance.now(); times[key] = (now - t) / 1000; t = now; };

  status('Reading your words with the text encoder (2.2 GB)...');
  const { input, mask } = await tokens(prompt);
  const text = await runOnce(m, 'text', {
    input_ids: { type: 'int64', data: input, dims: [1, TEXT] },
    attention_mask: { type: 'int64', data: mask, dims: [1, TEXT] },
  }, () => { lap('textLoad'); status('Reading your words...'); });
  const pe = text.prompt_embeds, embeds = pe.type === 'float16' ? pe.data : Float16Array.from(pe.data);
  lap('text');

  status('Loading the image model (4.1 GB) onto the graphics card...');
  const sigmas = schedule(steps, n), { img, txt } = ids(rows, cols, TEXT), latent = noise(n * CHANNELS, seed);
  const denoise = openStage(m, 'denoise');
  try {
    await denoise.ready;
    lap('denoiseLoad');
    for (let s = 0; s < steps; s++) {
      status(`Drawing, pass ${s + 1} of ${steps}...`);
      const out = await denoise.run({
        hidden_states: { type: 'float16', data: Float16Array.from(latent), dims: [1, n, CHANNELS] },
        encoder_hidden_states: { type: 'float16', data: embeds, dims: [1, TEXT, 7680] },
        timestep: { type: 'float16', data: Float16Array.of(sigmas[s]), dims: [1] },
        img_ids: { type: 'int64', data: img, dims: [1, n, 4] },
        txt_ids: { type: 'int64', data: txt, dims: [1, TEXT, 4] },
      });
      const pred = out.noise_pred.data, d = sigmas[s + 1] - sigmas[s];
      for (let i = 0; i < latent.length; i++) latent[i] += d * pred[i];
    }
  } finally {
    denoise.close();
  }
  lap('denoise');

  status('Turning it into pixels...');
  const packed = new Float32Array(n * CHANNELS); // token-major to channel-first
  for (let k = 0; k < n; k++) for (let c = 0; c < CHANNELS; c++) packed[c * n + k] = latent[k * CHANNELS + c];
  const decode = openStage(m, 'decode');
  let px;
  try {
    const { inputs, outputs } = await decode.ready; // the decoder's input is named packed_latent in this build
    px = (await decode.run({ [inputs[0]]: { type: 'float32', data: packed, dims: [1, CHANNELS, rows, cols] } }))[outputs[0]].data;
  } finally {
    decode.close();
  }
  const count = size * size, rgba = new Uint8ClampedArray(4 * count);
  let bad = 0;
  for (let i = 0; i < count; i++) {
    for (let c = 0; c < 3; c++) {
      const v = px[c * count + i];
      if (!Number.isFinite(v)) bad++;
      rgba[4 * i + c] = (v + 1) * 127.5;
    }
    rgba[4 * i + 3] = 255;
  }
  if (bad > count / 100) throw new Error('the image model gave back numbers that are not numbers (NaN): the graphics card may lack precision it needs');
  lap('decode');
  return { width: size, height: size, data: rgba, times };
}
