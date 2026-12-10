// Every model the maker downloads: exact source and revision, every file with its size and SHA-256, its licence, and
// who converted it to ONNX from which original weights. Pinned 2026-12-04/05 from the Hugging Face API; licences read
// at the source. Only Apache, MIT or BSD licences. A file is fetched from https://huggingface.co/REPO/resolve/REVISION/PATH, written to this browser's
// private storage, and kept only if its SHA-256 matches. Only ONNX graphs, their weights and plain-text tokenizer
// files: nothing that runs as code. Nothing is downloaded before the visitor has seen this entry and agreed.
const HF = 'https://huggingface.co';

// ONNX Runtime Web's WebAssembly file (27 MB) is page code, not a model, but too large to send with the page: Netlify
// would carry it for every visit. It lives only on the site's Bunny CDN (bunny-only/ in the site's repository), is
// fetched when someone presses Make it, checked against this SHA-256, and kept in this browser's storage like a model.
// The small JavaScript part (ort/ort.webgpu.bundle.min.js, 118 kB) is served with the page and loads with the workers.
export const RUNTIME = {
  name: 'ONNX Runtime Web 1.31.0-dev.20260914 (WebAssembly)',
  role: 'Runs the models in this browser, on the graphics card or the processor.',
  repo: 'microsoft/onnxruntime-web',
  revision: '1.31.0-dev.20260914-8d85527a0',
  url: 'https://evolvetech-dev.b-cdn.net/play/splatweave/make/ort/1.31.0-dev.20260914/ort-wasm-simd-threaded.asyncify.wasm',
  licence: { name: 'MIT License', url: 'https://github.com/microsoft/onnxruntime/blob/main/LICENSE', note: 'Microsoft ONNX Runtime, served from this site\'s CDN.' },
  files: [['ort-wasm-simd-threaded.asyncify.wasm', 26861777, '49871f5a4409519797e127440868a6d1923339d9185907f301a5b2a1d90af082']],
};

const BIREFNET_NOTE = 'Original weights: ZhengPeng7/BiRefNet_lite (MIT).';

export const MODELS = {
  picture: {
    name: 'FLUX.2 klein 4B, ONNX for the browser',
    role: 'Draws the object from your words, on a plain background.',
    repo: 'cgb/flux2-klein-4b-onnx-webgpu',
    revision: '1be6b745c3fab83f318a449a88dd4895ab17ef0c',
    licence: {
      name: 'Apache License 2.0',
      url: `${HF}/black-forest-labs/FLUX.2-klein-4B/blob/e7b7dc27f91deacad38e78976d1f2b499d76a294/LICENSE.md`,
      note: 'Original weights: black-forest-labs/FLUX.2-klein-4B, Apache 2.0 and open to download without an account (checked 5 December 2026); its text encoder is Qwen3-4B, Apache 2.0. Converted to ONNX by cgb. The larger FLUX.2 klein 9B has a non-commercial licence and is not used.',
    },
    needsHalf: true, // its graphs take and give half-precision numbers
    graphs: {
      text: { file: 'text_encoder_q4.onnx', data: ['text_encoder_q4-00000.data', 'text_encoder_q4-00001.data'] },
      denoise: { file: 'transformer_q8_v2.onnx', data: ['transformer_q8-00000.data', 'transformer_q8-00001.data', 'transformer_q8-00002.data'] },
      decode: { file: 'vae_decoder.onnx', data: ['vae_decoder.onnx.data'] },
    },
    files: [
      ['tokenizer/vocab.json', 2776833, 'ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910'],
      ['tokenizer/merges.txt', 1671853, '8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5'],
      ['tokenizer/added_tokens.json', 707, 'c0284b582e14987fbd3d5a2cb2bd139084371ed9acbae488829a1c900833c680'],
      ['text_encoder_q4.onnx', 5341471, 'e1670f1d203cf2e5cadecce4b2c13d436eefa228a66b7bc6bc629074e9dc0a1b'],
      ['text_encoder_q4-00000.data', 1599733760, 'ed37b81331f4eda3bc150448f2d360b4e42951c57dcb9874ec8d0c7c78fa6f6d'],
      ['text_encoder_q4-00001.data', 594170880, '89040c34be052e09698afad17bfea3e1158306369612ae347655dfbd4cfa0f3f'],
      ['transformer_q8_v2.onnx', 4918638, 'a25aa3bdc8e5732f4838f5ea3071f4d43f915f6adddf4678567a1de65e0fafcc'],
      ['transformer_q8-00000.data', 1585446912, '80aa4b75cdab0395f4374c51eecb59e005a6f81b3e573dddd9826a865bcd11be'],
      ['transformer_q8-00001.data', 1566572544, '32576185e1f0ab3937141b0c57acad1f37f298c5e7951b3367096c129e5eca28'],
      ['transformer_q8-00002.data', 981258240, '5062b615c62206a2dad22ce01fec6f674b0421336179cadec93fec77d1b2b455'],
      ['vae_decoder.onnx', 760826, '05f3f6de75b760d5f3b6cbd6efa40ddc8bb7bc4dad58c1dabc85e96383871a7d'],
      ['vae_decoder.onnx.data', 198508544, '357f7da253bfb9e3d5762a4f64fd126eae53b8b79466b7da2da2784d5fce89ae'],
    ],
  },
  cutout: {
    // Full precision at 512 pixels, on every graphics card and on the processor. (A half-precision 1024-pixel export
    // exists for cards with shader-f16, but none here could run it, so it is not offered untested.)
    name: 'BiRefNet lite at 512 pixels, ONNX (full precision)',
    role: 'Cuts the object out of its background. Full precision, at 512 pixels: it runs on any graphics card the browser offers, and on the processor.',
    repo: 'studioludens/birefnet-lite-512',
    revision: '962e67969ec6acec9c19fab76acee4f5e22e990c',
    size: 512,
    licence: {
      name: 'MIT License',
      url: `${HF}/studioludens/birefnet-lite-512/blob/962e67969ec6acec9c19fab76acee4f5e22e990c/LICENSE`,
      note: `${BIREFNET_NOTE} Converted to ONNX at 512 x 512 pixels by Studio Ludens.`,
    },
    graphs: { cut: { file: 'onnx/model.onnx' } },
    files: [['onnx/model.onnx', 191877254, '1cb0fb360dadd15af77c639085d77a9df67db0c64315560c3de005f676345ac2']],
  },
  shape: {
    name: 'TripoSR, ONNX for the browser (8-bit)',
    role: 'A rough 3D shape from the cut-out picture, from which the views are drawn with exact cameras.',
    repo: 'cgb/triposr-onnx-webgpu',
    revision: '6f63d20348a169e9a2f04bdd8c520816dd3200e0',
    licence: {
      name: 'MIT License',
      url: 'https://github.com/VAST-AI-Research/TripoSR/blob/main/LICENSE',
      note: 'Original weights: stabilityai/TripoSR (MIT); its DINO ViT-B/16 image encoder is Apache 2.0. Converted to ONNX by cgb.',
    },
    graphs: {
      triplane: { file: 'triplane_q8.onnx', data: ['triplane_q8.onnx.data'] },
      decoder: { file: 'decoder.onnx' },
    },
    files: [
      ['triplane_q8.onnx', 885712, '7721f5a45e79e02de8c6e909c21fb8e922fd0b594038a8fc1cfefa42c79ad6d5'],
      ['triplane_q8.onnx.data', 483785728, '50bf9b1c1218dc2c7fb6051d0d2cb7a48a1c5f75cc86e67a9d0e09a931298e35'],
      ['decoder.onnx', 173796, '6ff43581f1d2b46aa61764c2729a8d33985b51cb6c8088cf36ffee3fd70355eb'],
    ],
  },
};

export const fileUrl = (model, path) => `${HF}/${model.repo}/resolve/${model.revision}/${path}`;
export const repoUrl = (model) => `${HF}/${model.repo}/tree/${model.revision}`;
export const totalBytes = (model) => model.files.reduce((sum, f) => sum + f[1], 0);
/** The folder and file names a model's files have in this browser's storage (see store-worker.js). */
export const storedFolder = (model) => `${model.repo.replace('/', '__')}@${model.revision}`;
export const storedName = (path) => path.replaceAll('/', '__');
