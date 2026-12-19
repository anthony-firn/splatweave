# Splatweave

Splatweave is a set of 3D Gaussian tools that run in the browser: a maker that turns one photo into 3D Gaussians on
your own device, a trainer that fits Gaussians on the processor, camera solving without COLMAP, and a viewer.

Try them: [overview](https://www.evolvetech.dev/play/splatweave/) | [maker](https://www.evolvetech.dev/play/splatweave/make/) | [trainer](https://www.evolvetech.dev/play/splatweave/trainer/) | [viewer](https://www.evolvetech.dev/play/splatweave/viewer/)

![The Splatweave viewer drawing its robot example, which is built by code](docs/viewer-robot.png)

The full method, which `runner/` runs on your own graphics card, turns one picture of any object into 3D Gaussians
with open models. A video model draws the object from cameras all around it, in clips woven together so the views
agree, and 3D Gaussians are fitted to those views.

| Folder | What it is |
| --- | --- |
| `runner/` | The local runner: downloads the open models, shows their licenses, checks their checksums and runs the method on your own graphics card. See its own files. |
| `maker/` | The browser maker: 3D world generation from a photo on the visitor's own device (cut-out, rough shape, 32 views, a CPU Gaussian fit, a .ply), with a phone able to use its owner's computer. |
| `viewer/` | A WebGL2 viewer for 3D Gaussian files (.ply in the standard layout, .splat). The file is read in the browser and never uploaded. Six samples are built by code. |
| `trainer/` | A Gaussian fit that runs on the CPU, natively and in the browser as WebAssembly. |
| `planner/` | The camera network: cameras over a sphere, the links between them and the order the clips are made in. |
| `cameras/` | Cameras without COLMAP: SIFT, matching, placement onto known frames and a joint re-solve with focal priors, natively and as WebAssembly. Its test gates are in `NOTES.md`. |
| `judge/` | The local judge that decides, after every clip, which new views the fit may learn from. `SPEC.md` is the specification; `swjudge/` is the Python reference. |
| `platform/` | Browser groundwork for running the method on a visitor's graphics card: WebGPU probes, kernels and the scripts that time them (their results are not committed), and how headless Chrome was made to reach the GPU (`NOTES.md`). |

GitHub Actions (`.github/workflows/tests.yml`) runs the tests that need no GPU, no model download and no private data,
on pushes to main and on pull requests: `cargo test` in `cameras/`, `planner/` and `trainer/` (the planner's c5 replay
is ignored there: it needs snapshots of a private run); the runner's own tests and the pipeline's CPU checks (the ones
that need torch skip themselves there, and the log lists them); the viewer's file reader; and the judge's rule and
geometry tests, with the checks on the folder of locks and signals. The browser, GPU and research-run checks in those
folders are run by hand. `maker/`
has no tests in this repository: its end-to-end test belongs to the website ([DEPLOY.md](DEPLOY.md)).

## The viewer

`viewer/web/` needs no build, but it loads the website's shared theme script, stylesheets, icon and font from
`/assets/`, which are not in this repository ([live](https://www.evolvetech.dev/play/splatweave/viewer/)).

```
node viewer/tools/sample_ply.mjs all --out samples/        # the samples as PLY files (--degree 3, --density N)
python3 viewer/test_formats.py                             # the file reader against files written with numpy
```

The headless Chrome tests run against a website checkout: see [DEPLOY.md](DEPLOY.md).

## The maker

`maker/web/` needs no build, but like the viewer it loads the website's shared assets from `/assets/`
([live](https://www.evolvetech.dev/play/splatweave/make/)).
Publishing it and its end-to-end test are in [DEPLOY.md](DEPLOY.md).

It is a static world model: from one photo it builds a persistent 3D object as Gaussians, the same from every side. It
does not predict actions or physics, and it takes one photo for now. BiRefNet lite (MIT) cuts the object out, TripoSR
(MIT) guesses a rough shape, 32 views are drawn from that shape with exact cameras, and `trainer/` fits 4,000 Gaussians
on the processor. Where the browser has WebGPU with half precision, FLUX.2 klein 4B (Apache 2.0) can draw the picture
from words instead. The models run on ONNX Runtime Web, on WebGPU or in WebAssembly; they download from Hugging Face
after the page shows their size, licence and source, and are checked by SHA-256 (`models.js`).

ONNX Runtime's WebAssembly file is not in this folder: it is `ort-wasm-simd-threaded.asyncify.wasm` from the npm package
`onnxruntime-web@1.31.0-dev.20260914-8d85527a0` (MIT, SHA-256 in `models.js`), which the website serves from its CDN
only when someone presses Make it. `pair.js` and `qr.js` are ported from Evolve LLM: a phone opens the computer's
`#remote=` link (a new code for every link, removed from the phone's address bar once read), they find each other
through public Nostr relays, and the photo and the result go directly between them over WebRTC, encrypted.

Everything it makes says it is AI-generated, inside the file. Every picture is a PNG with Content Credentials
(`credentials.js`: a C2PA v2 manifest with the provider, the system and its version, the time, a unique ID, created or
altered, and the IPTC `trainedAlgorithmicMedia` source type) and a 64-bit watermark in its pixels (`watermark.js`, no
model) that survives metadata stripping; in the website's end-to-end test (`tools/test_splatweave_browser.py`, not in
this repository) it survives JPEG at quality 50 to 95 and WebP at 80; not resizing, cropping or WebP at 60. Each .ply
has the same fields as header comments and a signed `.c2pa.json` sidecar. The manifests are signed with a key made in
the browser for the session, so C2PA readers report the signer as untrusted (c2pa-rs 0.92.4 read them as Valid; that
check is not in this repository). The page's "Check a file" reads all of it on the device.

### California AI Transparency Act: if you reuse the maker

California's AI Transparency Act (Business and Professions Code 22757 to 22757.6, as amended by SB 1000 in September
2026) applies to anyone who "creates, codes, or otherwise produces" a generative AI system that people in California
can use, with no user threshold. If you run the maker, or a system built from its code, for the public, you are probably
a covered provider yourself, with your own duties: a latent disclosure in every picture (and video or audio) it makes,
naming you as the provider, the system and its version, the time and date, a unique ID and whether the content was
created or altered, kept permanent or very hard to remove as far as is technically feasible; and a free tool, yours
or a third party's, that lets anyone check a file for it. `maker/web/credentials.js` and `watermark.js` do this for
this maker: change `SYSTEM` in `credentials.js` to your own name and system before you publish, and point the page's
"Check a file" link at a checker you have confirmed. If you license your version to others, the Act requires you to
tell them of these obligations when you do. This is a summary, not legal advice; penalties are $5,000 per violation,
each day counting separately.

## Models and licenses

The code here is under the Apache License 2.0 (`LICENSE`), except two copied files that keep their own MIT licences,
with their notices in the files: `maker/web/vendor/noble-secp256k1.js` (@noble/secp256k1 3.2.0, Paul Miller) and
`maker/web/ort/ort.webgpu.bundle.min.js` (ONNX Runtime Web, Microsoft). The models the runner downloads keep their own licenses;
the runner lists each one with its source, revision, size, checksum and license, and shows the license before it
downloads.
