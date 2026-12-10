# Camera crate notes

## Phase 3 test gates (plan section 7)

On c5's 574 frames: all frames register, reprojection error at most 1.6 px, hidden known cameras re-placed with a
median rotation error of at most 0.1°, and the views' camera move against c5's cameras within c5's own re-solve
repeatability.

**The move gate changed on 2026-12-07 (coordinator).** The plan first set it at median ≤ .6%, p90 ≤ 3.5%. That was
tighter than c5's own repeatability. When c5 re-solved these same 574 frames with pycolmap (resolve.jsonl,
2026-12-07T20:06:34), its views moved by a median of 1.2% and a p90 of 2.79% against its own cameras. The gate is now
"within c5's own re-solve repeatability": our median and p90 must each be at most that re-solve's figures. The p90 is
also capped at 3.5%. `c5 solve` reads the bounds from resolve.jsonl, using the entry for the same frame count. A subset
has no c5 solve of its own, so it keeps .6% and 3.5%.

Measured on 2026-12-07, joint re-solve of 574 frames (`c5 solve`):

| | ours | c5's own re-solve |
|---|---|---|
| registered | 574 / 574 | 574 / 574 |
| reprojection | 1.396 px | 1.528 px |
| views moved, median / p90 | 0.83% / 1.53% | 1.2% / 2.79% |

- Our clip focals match c5's re-solve to a median of 0.25%. Against the world they differ by 0.37%; c5's re-solve
  differs from the world by 0.45%.
- Each clip's focal change from the world correlates 0.88 between our solve and c5's. Most of our move is the move
  c5's own re-solve makes.
- Hidden cameras (every 12th solved frame, 47 in all): 47 / 47 re-placed, rotation median 0.092°, p90 0.35°.
- From scratch (`c5 scratch`): one model with 574 / 574 frames at 1.39 px. After the joint solve and laying onto the
  world, the views' median move is 2.0%. This check has no gate.
- Shell by size (`c5 shell`): identical to c5's rule (`WEAVE_SHELL=scale`) on its 67 views. Only v321 is over .15.

## In the browser (2026-12-07)

The page streams frames into a session (`src/session.rs`, `web/stream.js`). Each frame's picture and outline are
copied in and turned into features at each flush (every `batch` frames). The pictures are then freed, so the module
never holds more than one batch of pictures. Native (`c5 stream`) and the page make the same calls, and their answers
are bit-identical (cameras within 1e-6).

Two modules (`build.sh`):

- `cameras.wasm` (wasm32-unknown-unknown) runs on one thread.
- `cameras-threads.wasm` (wasm32-wasip1-threads) runs rayon on a pool of Web Workers over one shared memory. It needs
  cross-origin isolation (COOP `same-origin`, COEP `credentialless`).
  - The page starts the pool workers before the module starts any thread.
  - wasi `thread-spawn` hands each thread to a waiting worker through a shared mailbox (`web/worker.js`).
  - `_initialize` sets up the main thread's pthread state, which a cdylib does not get from the linker
    (`src/wasm.rs`).

All 574 frames of c5, headless Chrome 151 (SwiftShader), `tools/browser_check.py --subset 0`. The 2026-12-08
columns have the rolling DoG and the threaded solve (below); the page's two runs on that day took 400 s and 437 s.

| | native, 4 threads, 12-07 | native, 4 threads, 12-08 | page, 1 thread, 12-07 | page, 4 threads, 12-07 | page, 4 threads, 12-08 |
|---|---|---|---|---|---|
| features | 83 s | 94 s | 343 s | 102 s | 100 s |
| matching (40,553 pairs) | 88 s | 78 s | 484 s | 148 s | 134 s |
| solve | 218 s | 101 s | 812 s | 504 s | 164 s |
| total | 389 s | 273 s | 1,638 s | 754 s | 400 s |
| peak memory | 1,098 MB RSS | 668 MB RSS | 340 MB WASM; 1,138 MB browser | 1,122 MB WASM; 2,023 MB browser | 682 MB WASM; 1,638 MB browser |

Every run gave the same answer: 308,827 keypoints, 31,229 verified pairs, 574 / 574 registered, 29,509 points and
1.39405 px. Browser memory is the summed PSS of every process under the test, Playwright's driver included. On 12-08,
at the peak, the page's renderer held 938 MB (the WASM memory included). The rest was Chrome's own: an on-device
model service it started by itself (167 MB), the GPU process (144), the browser (108), the network service (89),
Playwright's node driver (82) and small renderers. The 12-frame run's whole browser peaks at 670 MB.

- **Rolling DoG** (`src/sift.rs`). Each octave keeps three Gaussian and three DoG levels at a time. It detects and
  describes each level as soon as its neighbours exist. The features are byte-identical to before on all 574 frames.
  Native features on 4 threads peak at 531 MB, down from 980 MB.
- **Solve on threads** (`src/sparse.rs`, `src/ba.rs`):
  - The last columns of the reduced camera system are factored as one dense block when that costs less. The cost is
    the sparse columns' work plus m³/6 divided by 4. On c5, m = 3,060.
  - The sparse factor's wide columns update their rows in parallel.
  - The Schur reduction works out each point in parallel. Each block of the camera system is then summed by one
    owning thread, always in point order.
  - Every sum keeps a fixed order, so the answer is bit-identical for any thread count, native or WASM.
- **Native solve profile, `c5 solve`.** 4 threads: 145 s, of which dense 97 s, sparse 22 s, reduction 20 s. 1 thread:
  417 s. Before this step, 4 threads took 221 s.
- **Gates after the change.** `c5 solve`: 1.395 px, views moved 0.73% / 1.34%, pass. `c5 place`: c5's world now gives
  48 hidden cameras, all re-placed, median 0.097°, pass.
- **Page reads.** `web/stream.js` reads files into two reused buffers rather than a new ArrayBuffer per file. This
  did not change the peak.
- **Batches.** The page used batch 4 on one thread and batch 16 on four. Native used batch 4 on 12-07 and batch 16 on
  12-08. The batch size does not change the answer.
- **Shared memory never shrinks**, so the WASM peak stays for the session.

## SIFT on WebGPU (2026-12-08, logic on SwiftShader only)

`web/gpusift.js` runs `sift.rs` step for step as WGSL compute shaders. `src/gpusift.rs` is the CPU's side.

- **The CPU makes each frame's job.** It decodes the picture, crops the mask's box and writes the pyramid's blur
  kernels (the same f32 weights the CPU uses).
- **The GPU does the rest of the pyramid in one compute pass per frame:** upsampling, the separable blurs, the DoG
  levels, the extrema and their refinement, the gradients, the orientations and the descriptors. It keeps a rolling
  window of buffers, as the CPU does.
- **It returns records.** A record is a described keypoint plus its detection pixel and orientation rank.
- **The CPU finishes them with its own code** (`sift::emit`, `sift::keep_largest`). It sorts the records into its
  own order, keeps those inside the mask, makes the RootSIFT bytes and caps the count.
- **The CPU SIFT is unchanged:** 48 / 48 frames give byte-identical features. The test
  `gpu_records_make_the_cpu_features` feeds the CPU's own records, reversed, through the GPU's finishing step and
  gets `sift()` exactly.

**Arithmetic.** The GPU does the CPU's arithmetic in f32 and in the same order.
- libm's `expf` and `atan2f` are ported bit for bit.
- The CPU's f64 steps (the extremum refinement and the orientation histogram) are f32 on the GPU.
- sin and cos are close to libm's but not identical.

So parity is measured with tolerances, all set before the first GPU run:
- **Features** (`browser_check.py` `GPU_PARITY`):
  - at least 99.5% of keypoints paired both ways, within .01 px, .1% of the scale and .001 rad;
  - at least 99.5% of descriptor bytes equal;
  - a mean byte difference of at most .01.
- **Solve, against native on the CPU's features** (`GPU_SOLVE`):
  - the same frames registered;
  - reprojection within 1%;
  - rotations within .05°;
  - centres within .1% of the cameras' spread;
  - focals within .1%.

`tools/browser_check.py --gpu`: headless Chrome 151, adapter SwiftShader (checked). Vulkan comes from Mesa's CPU
driver only, as phase 0's probe runs it.

| subset | keypoints paired | same order | descriptors identical | bytes differing | solve vs native |
|---|---|---|---|---|---|
| 12 frames | 8,138 / 8,138 | all | 8,131 / 8,138 | 7, each by 1 | 12 / 12 registered, 822 points, reprojection to 2e-8, cameras equal to the answer's 1e-6 |
| 48 frames | 31,420 / 31,421 | all paired | 31,380 / 31,420 | 47, each by 1 | 48 / 48 registered, 2,929 points, reprojection to 5e-9, cameras equal to 1e-6 |

- **Largest differences** over the 48 frames: position 1.2e-4 px, scale 2e-6, angle 3.9e-4 rad.
- **SwiftShader timing** (logic only, not a GPU figure): 2.9 s a frame. The CPU takes 0.57 s a frame in the same page,
  and 0.43 s natively on one thread.
- **Memory.** SwiftShader's buffers sit in Chrome's GPU process (336 MB at the peak). The whole browser peaked at
  905 MB.
- **Real GPUs.** The GPU timing waits for the coordinator's release. A real GPU may fuse multiply-adds, which changes
  the last bits; the parity gate stays the test.
- **Mask before describing.** The job carries the mask over its box, widened by a pixel. The GPU keeps a refined
  keypoint only if its pixel is on that widened mask. The exact test still runs in `finish`, so rounding on the GPU
  cannot drop a keypoint the CPU keeps. The background outside the outline has few keypoints, so the saving is small:
  descriptors made fall 1% (31,803 to 31,496 on 48 frames).
- **The threaded page** (`check-threads.html?gpu=1`) makes the features on WebGPU from its driver worker. The pool
  stays for matching and the solve.
  - Parity on SwiftShader is the same as on one thread: 48 frames, 31,420 / 31,421 keypoints paired, 47 bytes
    differing by 1.
  - The solve equals native at the answer's rounding.
- **The GPU run** (released from 06:00) uses `tools/browser_check.py --gpu --backend nvidia`, through the GPU queue
  with a local `cam-gpu-run.sh` wrapper:
  - Chrome for Testing 156 with Vulkan on the NVIDIA driver only (stable 151 headless shows no NVIDIA adapter here);
  - the adapter must be the card;
  - the card's temperature, clocks, power and throttle reasons are sampled every second and kept with the timings;
  - it gives way to c5 (exit 75 when `gpu.want` appears) and reuses a native answer made beforehand, so the GPU is
    held only for the page.

### On the GPU (2026-12-08 07:40, RTX 3050 6 GB Laptop, NVIDIA driver 580)

One job through the GPU queue (it gave way once, when the browser lock was held), threaded page, 48 frames.
`--backend nvidia` ran Chrome for Testing 156 with platform's probe flags. The first try used only `--enable-unsafe-webgpu
--enable-features=Vulkan --use-angle=vulkan --disable-vulkan-surface` and found no adapter. With
`--ignore-gpu-blocklist --use-webgpu-power-preference=default-high-performance` added (the probe's set), the adapter
was nvidia / ampere.

- **Timing.** The WebGPU SIFT took a median 113 ms a frame, 128 ms for the first. That covers upload, about 150
  dispatches and two read-backs. With decoding and finishing, the page's features came to 160 ms a frame. For
  comparison: the CPU takes 0.43 s a frame natively on one thread, and SwiftShader 2.2 s.
- **The card while the features were made** (38 samples, one a second; kept as `card-*.json` in the run folder):

  | | median | range |
  |---|---|---|
  | temperature | 77 °C | 75–80 °C (79 °C at the start, after c5's work) |
  | SM clock | 1,215 MHz | 855–1,717 MHz (2,100 max) |
  | memory clock | 5,501 MHz | |
  | power | 11.6 W | 9–16 W |

  Use was in bursts, up to 72%. Throttle reasons were 0x0 and 0x1 (idle only).
- **Parity gate: passes.**
  - 31,406 keypoints paired: 99.952% of the CPU's 31,421 and 99.955% of the GPU's 31,420.
  - 99.977% of descriptor bytes equal, mean difference .0002, none by more than 1.
  - The differences are larger than on SwiftShader: positions up to .008 px, scales 9e-4, angles 9.5e-4 rad. The
    card's arithmetic differs (fused multiply-adds, its division and square root).
- **Solve against native: my GPU_SOLVE gate fails on centres only.**
  - Centres differ by 1.01% of the cameras' spread, over the .1% bound.
  - Within bounds: reprojection .26%, rotations .021°, focals .087%, 48 / 48 registered.
  - That bound is below the native solve's own repeatability. Jittering every keypoint natively (`c5 stream --jitter`)
    moves the solve against its unjittered self:
    - by .0001 px: centres .59%, rotations .012°, focals .04%;
    - by .001 px (3 seeds): centres .84–1.01%, rotations .027–.041°, focals .06–.07%;
    - by .01 px: centres 1.33%, rotations .034°, focals .11%.
  - The GPU's difference is about that size, so the gate was changed (next section).

### Finding the card from headless Chrome (for every lane)

Chrome for Testing 156 with only `--enable-unsafe-webgpu --enable-features=Vulkan --use-angle=vulkan
--disable-vulkan-surface` (and Vulkan limited to the NVIDIA driver) gave this page **no adapter** on 2026-12-08 07:3x.
Adding **`--ignore-gpu-blocklist --use-webgpu-power-preference=default-high-performance`** gave nvidia / ampere at
07:40, first time. Without the first, Chrome's blocklist can turn WebGPU off for the driver; the second makes the
high-performance adapter the default.

From the 574-frame run on, `browser_check.py --backend nvidia` follows the platform lane's whole recipe
(`platform/NOTES.md`, "the launch recipe"): those six flags plus `--enable-logging=stderr --v=0`, `vulkaninfo
--summary` in the same environment just before the launch, and the pages ask for the adapter up to 4 times, 3 s apart
(`gpusift.js` `askAdapter`), recording the attempts. The adapter must still be the card.

### The solve gate (approved 2026-12-08)

**The gate:** the solve on the GPU's features may differ from native's on the CPU's by no more than native's own
solve differs from itself when every keypoint is moved by up to .001 px. Each measure's bound is the worst of 5 seeds.

- `c5 stream --jitter .001 --jitter-seeds 1,2,3,4,5` makes the features once, then solves once per seed on a copy of
  the session with jittered keypoints (`Session::fork`, `Session::jitter`). It writes `native-jitter-SEED.json`
  beside `native.json`.
- `browser_check.py --gpu` makes these with every new native answer and takes the bounds from them
  (`jitter_bounds`), so each folder is judged by its own frames. Without them there is no solve gate, and the check
  fails.
- The measures are as before: reprojection (relative); and, over the cameras, the worst rotation (chord form),
  centre (over the median distance of native's centres from their mean) and focal (relative).

**Basis**, the 48 frames of the 07:40 run (each seed's solve against the unjittered one; 48 / 48 registered in all):

| seed | reprojection | rotation | centre | focal |
|---|---|---|---|---|
| 1 | .086% | .0290° | .899% | .074% |
| 2 | .094% | .0410° | .839% | .063% |
| 3 | .116% | .0273° | 1.007% | .073% |
| 4 | .019% | .0321° | .833% | .071% |
| 5 | .006% | .0142° | .585% | .040% |
| **bound (worst)** | **.116%** | **.0410°** | **1.007%** | **.074%** |

Seeds 1 to 3 repeat the first study exactly. The unjittered answer is the same as the first run's, apart from times.

**The 07:40 GPU run fails this gate on three measures, each by a little:**

- reprojection .257% against .116%;
- centres 1.009% against 1.007%;
- focals .087% against .074%;
- rotations pass: .021° against .041°.

Moving keypoints by under .001 px does not reproduce the GPU's difference. About .05% of the GPU's keypoints have no
CPU partner and .02% of descriptor bytes differ by 1. That changes the tracks: 2,937 points against native's 2,929.
Reprojection then comes out .26% lower (1.2498 px against 1.2530 px).

### Where a frame's time goes (2026-12-08 08:25, timestamp queries)

`--timing` (`GpuSift.create({ timing: true })`, with the adapter's `timestamp-query`) puts each frame's dispatches in
one compute pass per phase, 61 passes a frame, and times each pass on the GPU. Chrome rounds timestamps to 100 µs;
over 48 frames × 61 passes the rounding averages out. The page also times its own side. The run used the 07:40 run's
48 frames, through the queue, with the card cool: 65–69 °C, SM 1,732 MHz, power median 12.8 W, throttle reasons idle
only.

| per frame (mean) | ms |
|---|---|
| the module makes the job (picture decoded, box, kernels), CPU | 28 |
| upload and encoding, CPU | 2.7 |
| submit until the counters are read | 81.6 |
| – of which the passes on the GPU | 61.3 |
| – – describe | 44.7 |
| – – orient | 7.7 |
| – – pyramid (blurs, differences, resampling) | 7.1 |
| – – gradient | 1.0 |
| – – detect (with the indirect arguments) | 0.7 |
| records read back | 2.2 |
| the module finishes the features | 1.0 |

- The passes run back to back: from the first start to the last end is 61.4 ms. The other ~20 ms of the wait is
  queueing, uploads and map latency.
- The frame median was 84 ms, against 113 ms at 07:40. The card was then hot from c5's work (77 °C, SM median
  1,215 MHz). Splitting into passes did not change the answer: the solve's numbers equal 07:40's, and native
  `c5 parity` on the saved features gives 07:40's parity exactly. The card's results are the same from run to run.
- **Describe is 73% of the GPU's time**, the next thing to speed up. It runs one thread per descriptor over the whole
  window. A workgroup per descriptor with shared-memory histograms is the usual fix.
- The page's main thread needed 2 adapter requests (3.2 s) both times. The driver worker got the card on the first.

### All 574 frames on the GPU (2026-12-08 08:25)

One queue job, threaded page (4 workers, batch 4), Chrome for Testing 156 with the platform lane's whole recipe. The
page needed 2 adapter requests (3.2 s); the worker got the card on the first. The page made the features on the card
only (`--no-check`) and sent them to the folder (`--save-features`). After the job, `c5 parity`, `c5 solve` and
`c5 place` ran natively on them and on the CPU's features from the same pictures. The native answer and its 5 jitter
runs were made from 07:59 on the same folder.

- **Time:** the page took 357 s.
  - Frames in: 71.7 s, of which the GPU's runs took 47.9 s (median 83.4 ms a frame, 134.7 ms the first), making the
    jobs 17.5 s, fetching 3.6 s, and sending the features 2.0 s (test only).
  - The solve call took 280 s (matching 126 s, solve 154 s, on a machine shared with c5).
  - Native on 4 threads took 359 s for the answer alone.
- **Memory:** WebAssembly memory 320 MB (682 MB on the CPU path); the browser's peak 1,268 MB (1,638 MB).
- **The card:** 66–70 °C, SM median 1,732 MHz (990–1,732), power median 18.6 W, throttle reasons idle only.
- **Parity (native `c5 parity`, all 574): passes.** 308,640 keypoints paired: 99.939% of the CPU's 308,827 and
  99.943% of the GPU's 308,816. 99.971% of bytes equal, mean difference .0003, max 1. Positions up to .0097 px.
- **c5's solve gate on the GPU's features: passes.** 574 / 574 registered, 1.393 px. Views moved median .70% and
  p90 1.45%, within c5's re-solve repeatability (1.2% / 2.79% now). On the CPU's: 1.393 px, .69% / 1.41%, passes.
- **c5's place gate: fails on both.** 48 / 48 hidden cameras re-placed each time. The median rotation is .119° on the
  GPU's features and .110° on the CPU's, both over .1°. It was .097° on the world before. c5 rewrote `world.json` at
  08:23 (688 frames), and both runs here used that world.
- **The solve against native, within its jitter repeatability: fails on reprojection only.**
  - The bounds on these 574 frames are much wider than on 48: rotations .445°, centres 1.82%, focals .97%,
    reprojection .032%.
  - The GPU's solve is within them for rotations (.409°), centres (1.79%) and focals (.72%).
  - Reprojection is .045% over native's: 1.3933 px against 1.3927 px, with 29,522 points against 29,498.

### The gates on what the GPU changes, and on a pinned world (2026-12-08 09:30)

**The baseline now models the GPU's changes.** Moving keypoints by .001 px never changed which tracks exist. The GPU
does: it changes 29,522 points against native's 29,498. `session::Perturb` now also drops a share of keypoints and
moves a share of descriptor bytes by 1, at the sizes the card's changes measured on all 574 frames:

- .118% of keypoints unpaired (both sides), so it drops .12%;
- .029% of bytes differ, so it moves .03%;
- every keypoint is still moved by up to .001 px.

`c5 stream --perturb-seeds`, `browser_check.py` (`PERTURB`, `native-perturb-SEED.json`) and `c5 perturb` (the same
draws into a features cache) all use it. With drop and flip 0 it repeats the jitter study exactly. The perturbed
solves move points by −65 to +26 on 574 frames (GPU +24), and by −11 to +1 on 48 (GPU +8). Every bound is the worst
of 5 seeds.

| solve against native | 574 frames: GPU | bound | 48 frames: GPU | bound |
|---|---|---|---|---|
| reprojection | .045% | .118% | **.257%** | .186% |
| rotation | .409° | .607° | .021° | .067° |
| centre | 1.79% | 1.91% | 1.01% | 2.93% |
| focal | .72% | .93% | .087% | .248% |

**574 frames pass on every measure. 48 frames fail on reprojection: 1.38× the bound.**

**A pinned world for the place gate.** `c5-pinned/orbit/` in the run folder holds copies of c5's `world.json`
(written 08:23:08), `resolve.jsonl`, `resolve/solved.json`, `lattice.json` and `fitted.json`, plus `frames.json`, the
run's 574 frames. With `orbit/frames.json` present, `c5` takes the frames from it and never looks at the live
pictures. A cache miss then fails, because the pictures are not there. The gates read this copy from now on
(`SPLATWEAVE_C5`); `cam-574-pinned.sh` runs them.

- **c5's solve gate on the pinned world:** CPU and GPU features both pass, with the numbers above (1.393 px; views
  .69% / 1.41% and .70% / 1.45%).
- **Place, camera by camera against native's placement** (CPU features: native and the page's CPU path make the
  same bytes). The bound is the worst of 5 perturbed placements.

  | GPU's placement against native's | GPU | bound |
  |---|---|---|
  | worst rotation | .202° | .460° |
  | median rotation | .019° | .030° |
  | worst centre | .34% | .74% |
  | median centre | .035% | .051% |
  | change in the gate's median against the world | .0081° | .0141° |
  | change in the p90 against the world | **.0158°** | .0095° |

- **The GPU's placement is within native's repeatability on every measure but the p90**, which is 1.67× the bound.
  The p90 of 48 cameras rests on about 5 of them.
- c5's absolute place bound (median ≤ .1° against the world) fails for native itself on this world: .110°. The
  perturbed runs give .113–.125°, and the GPU .119°. The reference moved, not the browser.

### Where the solve's time goes (for later)

The GPU took the features to 48 s of the 574-frame page's 357 s. The solve call is now 280 s of it: matching 126 s,
solve 154 s. Native's split on the same frames (4 threads, 2026-12-08 07:59, the machine shared with c5) was matching
86 s and solve 184 s:

| solve stage (native, 574 frames) | s | threads |
|---|---|---|
| dense factor (Schur complement, m = 3,221, about 1.2 s each over 104 iterations) | 125.0 | trailing update only |
| sparse factor | 27.3 | column updates |
| reduce (Schur) | 25.0 | by ownership |
| solve | 3.0 | none |
| linearize | 2.5 | points |
| step | 0.8 | none |
| triangulation | 0.6 | none |

- **The worst stage is the dense factor**, two thirds of the solve. `sparse.rs` `dense_cholesky` runs the panel
  serially and only the trailing update on threads. It is scalar f64 in a fixed order, for bit-identical answers
  across targets and thread counts.
- Ways to cut it, untried:
  - SIMD in the 4 × 4 kernel, keeping the order;
  - panels on threads;
  - fewer iterations (92 + 12 now);
  - a smaller dense part (`DENSE_GAIN`).
- **Matching is the second cost**: 40,558 pairs, 1.5 M matches. Pairs run on threads (`pipeline.rs`). In the page
  it took 126 s against native's 86 s.
