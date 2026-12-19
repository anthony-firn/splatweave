# Publishing the pages on a website

The browser pages are static files. The live copies are under https://www.evolvetech.dev/play/splatweave/; the
overview page there belongs to the website, not to this repository. To publish them, copy each page into the site's
`public/play/splatweave/` folder:

| Page | Copy from | To | Build |
| --- | --- | --- | --- |
| Viewer | `viewer/web/` | `public/play/splatweave/viewer/` | none |
| Maker | `maker/web/` | `public/play/splatweave/make/` | none |
| Trainer | `trainer/web/` and `trainer.wasm` | `public/play/splatweave/trainer/` | `trainer/build.sh OUT` |

`trainer/build.sh OUT` builds `trainer.wasm` for `wasm32-unknown-unknown` (and runs `wasm-opt` if it is installed),
copies the page into OUT and writes a `BUILD.json` with the commit. Without OUT it writes to
`$SPLATWEAVE_SITE/public/play/splatweave/trainer` (`SPLATWEAVE_SITE` defaults to `site`). A relative path is taken
from `trainer/`.

The maker imports `../trainer/splatweave.js`, so publish the trainer beside it.

## ONNX Runtime's WebAssembly file

The maker needs `ort-wasm-simd-threaded.asyncify.wasm` from the npm package
`onnxruntime-web@1.31.0-dev.20260914-8d85527a0` (MIT). It is not in this repository. `RUNTIME.url` in
`maker/web/models.js` points at evolvetech.dev's CDN, which serves it only when someone presses Make it. A copy on
another site should serve the file itself and change that URL; the size and SHA-256 in the same entry must still match.

## Browser tests against a site checkout

```
python3 viewer/test_browser.py --site SITE                 # headless Chrome under the site's real CSP
python3 viewer/test_browser.py --site SITE --large 1000000 # also a one-million-Gaussian file: time and memory
```

SITE is a checkout of the website with the viewer copied in: its `public/play/splatweave/viewer/` must match
`viewer/web/`. `test_browser.py` draws with SwiftShader on the CPU. `--media` makes the screenshot the website's
Splatweave pages show and records its hash and source in the site's `tools/splatweave_media.json`.

On the website, `tools/test_splatweave_browser.py` runs the maker end to end in headless Chromium on the processor.

## What is published

The tools, never the outputs of research runs. The website's `tools/check_site.py` blocks a deploy if any file in it
has the hash of a private run's output, or if a file under the Splatweave pages that is not code is missing from
`tools/splatweave_media.json`.
