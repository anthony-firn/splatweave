# Text to 3D Gaussians in the browser: plan

> **Local only, not for publishing.** A public version must drop the research repo path, this machine's GPU, driver
> and Chrome version, and its free disk.

Status: plan only (2026-12-07). Nothing here is built, downloaded or run on a GPU yet. "c5" is the research run
these numbers come from (private research notes, `docs/restart-03/car.md` of the research repo, 2026-12-05 to
2026-12-07, and its live tools `car_weave`, `car_grow`, `car_resolve`, `car_admit`, `car_inconsistency`,
`inconsistency/layers.py`). Numbers marked *est.* are estimates; every other number is measured or read at the source.

## 1. The decision and what it costs

The owner's decision: **pure browser**. A visitor types "a race car". The page downloads open models into browser
storage (OPFS), shows each model's license first, and runs every stage on the visitor's own GPU through WebGPU, with
code compiled from Rust to WASM plus WGSL kernels. Nothing is installed. The run survives a tab reload. The result is
a standard 3DGS `.ply` / `.splat` file, viewed with direction-dependent color (SH degree 3).

What runs where:

| stage | runs as | model (license) |
| --- | --- | --- |
| words → hero picture | WGSL transformer + text encoder | FLUX.2 [klein] 4B (Apache-2.0), or one frame of Wan VACE 14B (Apache-2.0) |
| prompt → embeddings | WGSL encoder, streamed, once per prompt | umT5-XXL from Wan 2.1 (Apache-2.0) |
| clips (17 frames, 5 views) | WGSL DiT streamed block by block from OPFS | Wan 2.1 VACE 14B Q6_K (Apache-2.0); 1.3B (Apache-2.0) as the fallback |
| cut-out, relief depth | WGSL | U²-Net (Apache-2.0), Depth Anything V2 Small (Apache-2.0) |
| cameras: placement, joint re-solve | Rust/WASM (worker threads) + WGSL features | none (own SIFT, PnP, bundle adjustment) |
| judge | WGSL + Rust | DINOv2-small (Apache-2.0), LPIPS (to verify), optional Qwen3-VL-2B (Apache-2.0) |
| Gaussian fit | WGSL (Brush-based) | none |
| planner, autonomy, state | Rust/WASM in a worker, OPFS | none |

**Costs of this choice, stated plainly (none is a reason to reverse it):**

1. **Speed.** WebGPU has no tensor-core matrix instructions in stable browsers. Subgroups shipped in Chrome 134.
   Cooperative ("subgroup") matrices exist only as an experimental Chromium feature, reported by about 0.06% of
   devices. On NVIDIA cards, the big matrix products run at roughly the plain FP32 shader rate instead of the tensor-core
   rate. Phase 0 measured it (2026-12-08, section 3.3): a denoising step computes **4.79-4.86x slower than c5's
   native PyTorch** on the same card under the same 35 W power cap, about 29 min a clip. That is with the tiled f32
   attention kernel (1.98 TFLOPS, the matmul rate); the first-cut kernel gave 12.65-14.93x. The rest of the gap is
   the tensor cores.
2. **Disk and download.**
   - The 14B path is about **27.4 GB of downloads**, or about **43 GB with the FLUX.2 hero**.
   - Its models take about **22 GB of OPFS** after quantizing while downloading, or about **28 GB with FLUX.2**
     (section 6), plus the project.
   - This machine has 16 GB free, so it cannot hold the full path until space is freed.
3. **Platform.**
   - On Linux, WebGPU in Chrome is a staged rollout: Intel Gen12+ from Chrome 144, then NVIDIA with drivers from
     2024-05 on Wayland from Chrome 147-148.
   - `shader-f16` on Linux NVIDIA arrives only in Chrome 155-156. On this RTX 3050, Chrome for Testing 156 offers it
     only with the Dawn toggle `--enable-dawn-features=vulkan_enable_f16_on_nvidia` (measured).
   - Firefox has WebGPU on Windows (141) and on Apple-silicon macOS Tahoe (145). I found no confirmation for Linux.
   - Brush's README lists its web build as "Chrome 134+ on Windows and macOS".
4. **Multi-day jobs in a tab.** Sleep, GPU device loss, the Windows 2 s TDR watchdog and storage eviction all have to
   be designed for (section 5.3).
5. **No cloud judge.** c5's judge was Claude. The local judge has to be calibrated (section 3.6), and some of what the
   look caught (a second fuel flap) is lost unless the optional local VLM earns its place.

**The Python runner** (`runner/`) is no longer part of the product. It stays as the **development and test harness**:
- golden references for every WGSL kernel and model, computed natively on fixed inputs (text embeddings, one DiT block,
  one denoising step, VAE decode, depth, DINOv2 features, one fit);
- the model manifest and its pinning tool (`splatweave models pin`). `models.json` already holds the exact revisions,
  sizes and SHA-256 sums the browser downloader needs.
- c5-parity replays.

Its localhost server and install script are retired.

**Had the choice been open:**
- Every stage *can* run in a browser; nothing in section 3 is blocked.
- The runner as an optional CUDA accelerator (option b) would have been my pick for speed only: tensor cores, 4.79-4.86x
  faster on the video model than today's WGSL (measured).
- The owner ruled out any local install, so (a) stands, and the cost is time (section 5.4).

## 2. What c5 taught, and where each lesson goes

Ported means the browser version must reproduce the c5 behavior; its test (section 7) checks parity on c5 data.

### 2.1 Adopted: on by default

| lesson (c5 evidence) | goes into |
| --- | --- |
| **Lattice planner.** 560 nodes, links within 12.66°, 17-frame clips carrying 5 views. Turning clips keep within 5° of height and climbing clips only climb (`WEAVE_LEVEL=5,12`): proportions at 28/37° went from .62/.45 to .80/.75. Arms (4 up, 1 down, 2 new views a clip), rows and cross clips at ≥ 60° to the clip that made each view (`WEAVE_CROSS_ANGLE=60`). `WEAVE_RELAX` closes voids (largest 8.5° → 7.2°). Keep well-placed views (`KEEP=placed`). A clip made twice is never made a third time (`ONCE`). Aim at the object's middle with a 6% margin. Edge check at 24 px. Top margin while climbing (`MARGIN_UP` .1). Climb ask 1.35 for single-picture climbs. Guides scaled to the given pictures' size. | planner crate (Rust/WASM) |
| **Relief guides.** Depth of the given pictures, drawn only on the frames whose view is given; frames between are empty. Turned 38.6° for 37.3° asked, likeness .953. Every depth guide imposes its errors. | guide stage (WGSL point render of the relief) |
| **Joint re-solve after every clip.** Every frame's pose and focal: frame tied to its clip by 2%, clip to a shared focal, the shared focal held after the first solve. `multiple_models` taken as the largest model; the world is kept if under 95% register. Written only on a p90 move > 3%. The next fit starts fresh. Effect: held-out LPIPS .283 → .148, floaters .0011 → .0003. Last c5 solve: 574 of 574 frames, 19,545 points, 1.528 px. | camera crate (Rust/WASM) |
| **Off the shell by size, not distance** (`WEAVE_SHELL=scale`, drop at .15). An orbit cannot tell zoom from distance. | planner crate |
| **The fit.** Fresh 8,000 steps; LPIPS .1 (from 15% of the steps); color started from the views; one-sided outside cost 1; color smoothness .1; SH degree 3; 200k Gaussians with relocation; opacity cost .01; flat cost 100; random backdrop each step; per-view exposure and camera correction (from 50%); trained at 640x360 from 1280x720 frames. Held-out LPIPS .1343 against .1481 for the fast base; fur −40%. | fit crate (Brush-based, WGSL) |
| **Angle-scaled admission check.** A region is "plainly other" when a ≥ 1.8 and b ≥ 2.5 + 1.5·max(0, deg − 4); beyond 12° a verdict is weak. On c5's copy: 0 of 42 good views flagged, 3 of 3 gross synthetic redraws caught. | judge (needs a fit) |
| **K-fold inconsistency refresh.** Whole-clip folds, every 8 clips, about 25 GPU-min on c5; redo and cross-check actions go to the planner. | autonomy loop |
| **Fits train on picked views only**, never on all clip frames. | fit input = the judged pool |

### 2.2 In progress: built, switched off until they prove out

| item | state in c5 | switch-on test |
| --- | --- | --- |
| **Ring-retry fix and yield planner.** Park a target after 2 failures until its neighborhood changes; grow up or down the sphere around a stall. | Rear wall: 20 clips from grow-042 to grow-055 kept 5 views. **Applied in c5 tonight** (`WEAVE_YIELD=1` from its next restart). A replay of 14 growing clips leans toward ~8.5 kept views against ~6.5 (a lean, not a measurement). | Live: kept views per clip over c5's next ~10 clips |
| **Rear-wall guide fix** (turn cap, outline from the hull). | Past ~120° round, the car narrows into a hatchback. Traced to the relief guide, not the video model: frames follow their guide's width within 1-3%, and at far turns the guide is too narrow (f16: 506 px against the hull's 566), because the source pictures are already tall. Under study. | Width at far turns against the hull; the browser guide stage takes whatever lands |
| **Fit-guided clips, gated by the reach rule** (`4,10,2`): the fit's depth guides a frame only within 4° of a trained view, or inside the hull of trained views. | Landings much closer (v311 4.85° → 0.78°), but proportions never judged better; the patch is parked. | Blind A/B on 3+ interior fill-in clips: same or better proportions by the outline check |
| **Warp-only view correction** (r1w / guarded r1wg). | r1w held-out LPIPS −.0038. Guarded r1wg is better on all 9 judges, but the headline is only −.0010. | Two controls and two r1wg repeats; keep only if the gain exceeds the measured fit-to-fit spread (~.003) |
| **Warm fits** (continue 3,000 steps). Fresh after a re-solve write, after a view leaves the pool, and every 4th fit. | **The chained check passed.** 30 views fresh, then 3 warm links of 3,000 steps adding 8 views, against two fresh 8,000-step fits. LPIPS .1305 against .1343/.1333; detail .612 against .571/.567, better on all 9 judges. Glass ΔE 3.72 against 4.19; fur .032 against .050. Held-out paint ΔE slightly worse: 3.29 against 3.03. One repeat's spread is ~.001 LPIPS and ~.004 detail. The patch is being written (off by default), with a paint check on the first live warm fits. | Paint check on the first live warm fits |
| **Fresh-steps test** (12k and 16k). | Queued. The chain ran 17k steps in all, so part of its detail gain may come from training length. | Sets the browser fit's step budget (section 3.7: 8,000 fresh today) |
| **Fit renders in VACE's last 1-2 denoising steps** (in-domain only, masked by the reach rule). | New experiment, running on the v403 clip. | Proportions and sharpness against the plain clip |

### 2.3 Tried and rejected: left out

| item | why |
| --- | --- |
| Color correction of views | LPIPS +.0022, smoothed ΔE +.23. The views' color differences are real angle-dependent lightness. |
| Every-frame fit guidance | Copies the fit's shape errors: the judge retired views at proportions .45/.40. |
| Coarse-to-fine fit | LPIPS .1746 against .1491; detail .486 against .556. |
| Opacity cost off | Every held-out measure worse: LPIPS .1343 → .1616. The haze is how the fit absorbs views that disagree. |
| Also out | Mirroring or any symmetry prior; carving (every rule worse); the depth loss; camera-only control (Wan2.2 Fun camera); text steering at guidance 1; the needle penalty; 400k Gaussians; SH 1; the glass weight; learning the lens inside the fit (it is not a measurement); relief on every frame. |

## 3. The pipeline, stage by stage

### 3.1 Words to hero picture (gap 1)

**Candidates, checked at the source today:**

| model | license | size | fits a 6-8 GB card in a browser? |
| --- | --- | --- | --- |
| **FLUX.2 [klein] 4B** (black-forest-labs) | Apache-2.0 (LICENSE.md is the plain Apache text); not gated | 4B transformer, bf16 file 7.75 GB. Text encoder Qwen3-4B (`Qwen3ForCausalLM`, 36 layers, hidden 2560), ~8 GB bf16 (*est.* from the repo's 23.7 GB). 4 steps, guidance 1. Card: "fits in ~13GB VRAM". | **Yes, with quantizing.** Transformer q8 ≈ 3.9 GB (q4 ≈ 2.1 GB), streamed on 6 GB. Encoder q8 ≈ 4.4 GB or q4 ≈ 2.2 GB, run once and then freed. *est.* 60-180 s a picture at 1280x720 (~33 TFLOP a step). |
| **Qwen-Image** (Qwen) | Apache-2.0; not gated | 20B MMDiT; encoder Qwen2.5-VL ~7B (`Qwen2_5_VLForConditionalGeneration`, 28 layers, hidden 3584); example 50 steps, true CFG 4 | **No.** ~10 GB at 4 bits, streamed for 100 passes: hours a picture (*est.*). Rejected for the browser. |
| **Wan VACE 14B, one frame from text** (already in the runner) | Apache-2.0 | none extra (the video model and umT5 are needed anyway) | **Yes.** Natively 1.6 min, 2.35 GB peak at 4 steps. In a browser, *est.* from the measured kernel rates: ~4.0 min of denoising (3,600 tokens, 4 steps), plus VAE and text encoding. |

Community WebGPU ports of FLUX.2 klein exist: ONNX Runtime Web bundles, and a hand-written WGSL transformer with a
"distilled 0.6B text encoder". They show it is feasible. Their license tags vary (one says `flux-2-klein`, not
Apache), and none reports timings. **We convert the official weights ourselves, in the browser, from the pinned
upstream revision** (section 6).

**Choice.**
- Offer both. Default to **FLUX.2 klein 4B when the disk allows**: the hero decides identity for every later view, and
  a dedicated still-image model is the better bet.
- Otherwise default to the **Wan single frame**, which costs no extra download.
- Phase 8 decides the default by test. c5's hero came from FLUX 3 [image] klein under a non-commercial license, so
  c5 is no evidence either way.

**Prompt handling: one clean object on a plain backdrop.**
- Keep the runner's `STILL` template: the whole object in frame, seen from the front and a little to one side and
  above, floating, even light, plain light-gray seamless backdrop, no floor, no shadow.
- Encode the full 512 tokens: c5 found that truncating at 128 harmed the result.
- Draw 4 seeds. Score each automatically:
  - the cut-out is one piece holding ≥ 97% of the mask;
  - a margin ≥ 6% on every side;
  - the object spans 35-75% of the frame width;
  - the backdrop's spread outside the mask is low;
  - no strip under the object (shadow);
  - sharpness, as fine detail inside the mask.
- Keep the best seed. The visitor may pick another of the four.
- No prompt rewriting by an LLM in v1. The template does the work and the visitor's words go in verbatim.

### 3.2 Prompt to embeddings

- umT5-XXL encoder: 11.36 GB of bf16 safetensors (models.json), about 5.7B parameters.
- It runs once per prompt. Its 24 layers are streamed from OPFS; the compute is small (512 tokens).
- The embeddings (~8 MB) are kept in OPFS.
- Quantized to 8 bits while downloading, it stores as ~5.7 GB. It can be deleted after encoding and fetched again for
  a new prompt (a setting).
- *est.* under 2 min.
- **Quality vs c5:** expected the same. Test: cosine ≥ .999 per token against bf16 golden embeddings.

### 3.3 The video model

**14B (primary).**
- Wan 2.1 VACE 14B Q6_K, 14,522,587,040 bytes: 48 blocks of 0.33 GB (40 DiT + 8 VACE), 17.3B parameters.
- Streamed from OPFS one block at a time into a double-buffered GPU pair. This is how c5 streams it from the page cache
  (measured in each clip's `vace.log`: 10.5-11.1 s of upload a step, peak 3.21-4.20 GB on the card depending on the
  clip's length; laptop host-to-GPU link 0.9 GB/s).
- The lightx2v rank-64 LoRA (Apache-2.0) is applied as a separate low-rank product (x·A·B). It is not merged into
  quantized weights.
- Note: the runner's tests used a repackaged copy with no license file, so the browser path must test lightx2v's own
  file.
- Settings as c5: 1280x720, 4 steps, guidance 1, Euler with shift 5, 512 text tokens.
- Clip length varies, as in c5 (measured over its 66 clips): 9 frames ×33, 17 ×18, 13 ×9, 5 ×6, with one or two
  reference pictures. Cost goes by tokens, (latent frames + references) × 3,600: 14,400, 18,000 or 21,600.

**Kernels to write (WGSL; Rust/CubeCL where it compiles well):**
- Q6_K dequant fused into matmul. Weights are never expanded in memory: expansion would need 0.81 GB per block in f16,
  or double that without f16.
- RMSNorm; 3D RoPE; tiled flash attention over 21,600 tokens (17 frames + reference, 3,600 tokens a latent frame);
  cross-attention to 512 text tokens; the VACE hint add; GELU MLP chunked by tokens; timestep modulation.
- The 3D causal VAE encode/decode, tiled spatially.

**WebGPU limits to plan for:**
- `maxBufferSize` and `maxStorageBufferBindingSize` default to 256 / 128 MiB and must be requested up to the adapter's
  limit. A Dawn commit caps NVIDIA buffers at 2 GB, because OpArrayLength misreports above that on Vulkan; the probe
  reads the current value. Survey data: NVIDIA reports 2,147,483,644 bytes for binding size.
  - So any tensor over 2 GB is split. The MLP's hidden layer (21,600 × 13,824 at f16) is 597 MB, under the cap. The
    eight VACE hints (221 MB each at f16) are separate buffers.
- Workgroup memory: the default is 16 KiB; request the adapter's maximum (commonly 32 KiB).
- Features: `shader-f16` (Windows since Chrome 120; Linux NVIDIA from 155-156), `subgroups` (Chrome 134), and
  `timestamp-query` for the probe.
- No standard cooperative matrix.
- **Measured (phase 0, 2026-12-08, Chrome for Testing 156 headless, RTX 3050 6 GB laptop, driver 580.178.04):**
  - `maxBufferSize` 4,294,967,292; `maxStorageBufferBindingSize` 2,147,483,644; `maxComputeWorkgroupStorageSize`
    49,152; `maxComputeInvocationsPerWorkgroup` 1,024; 16 storage buffers a stage.
  - Features: `subgroups` (size 32), `timestamp-query`, `chromium-experimental-subgroup-matrix` (the only route to the
    tensor cores). Chrome 156 lists the shapes as `adapter.info.subgroupMatrixConfigs` (the probe first read an older
    name and got nothing): with the f16 toggle, f16 → f16 and f16 → f32 at 16×16×16, 16×8×16 and 16×8×8, and
    u8/i8 → 32-bit at 16×16×32 and 16×8×32. Measured 2026-12-08 (79-81 °C, 35 W): Q6_K matmul on subgroup matrices
    3.04 TFLOPS against 2.07 in f32 (within 1.2e-6 of numpy on f16-rounded inputs); two-pass attention 2.48 against
    2.02 at 18,000 tokens (within 9.9e-5). Over the block's split that projects a step at ~309 s, **~3.47x** c5
    (*est.*, ~20.6 min a clip); the f32 tiled path stays the default until the f16 path is tuned and parity-tested
    in the model.
  - `shader-f16` only with the Dawn toggle `vulkan_enable_f16_on_nvidia` (Chrome flag
    `--enable-dawn-features=vulkan_enable_f16_on_nvidia`; Dawn hides f16 on NVIDIA Vulkan by default). f16 matmul
    then runs 2.23 TFLOPS against 2.06 in f32 (+8%, same run): plain f16 math is no faster on this card, f16 only
    halves the traffic.
  - 4.832 GB allocated in 256 MB buffers without an out-of-memory error, where the probe's own 5 GB cap stopped it;
    all freed.
- Every dispatch stays short (target < 100 ms) so no watchdog fires. Attention is tiled into many dispatches.

**Speed on the 6 GB laptop RTX 3050 (phase 0, measured 2026-12-08 unless marked *est.*):**
- Same thermal state as c5: both power-capped at 35 W. During the probe the card ran at 77-84 °C, SM 1,087-1,275 MHz;
  during a c5 clip, 76-79 °C, SM median 1,312 MHz (nvidia-smi samples, `platform/results/`).
- WGSL kernels, f32, each within 8.3e-7 of numpy on SwiftShader and on the card:
  - f32 matmul 2.04-2.06 TFLOPS and Q6_K dequant-matmul 2.02 TFLOPS (2048 × 5120 × 5120);
  - **attention, tiled f32 (the default)**: 1.98 TFLOPS at a clip's shape (18,000 tokens, the model's
    [token][head][d] layout), 2.00-2.01 at 8,192 tokens; 64 queries × 32-key tiles, 45 KB of workgroup memory
    (`platform/probe/kernels.js`, `attentionTiled`). The first-cut kernel ran 0.34;
  - copy 87.6 GB/s; `writeBuffer` upload 0.39 GB/s; OPFS read 1.35-1.56 GB/s (warm page cache). OPFS writes are
    bound by this laptop's disk (23.8 MB/s sustained natively, 97% full), not by OPFS.
- One denoising step, projected from those rates (linear layers at the Q6_K rate, attention at the tiled rate,
  element-wise work *est.* from the copy bandwidth; the 37.2 s upload of 14.52 GB overlaps compute), against c5's
  `vace.log` by token count:

| tokens (c5's clip shapes) | c5 step (compute) | browser compute (linear + attention) | factor | 4-step clip |
| --- | --- | --- | --- | --- |
| 14,400 (9 frames + 1 ref, 5 + 2) | 76.96 s (65.55 s) | 316.1 s (205.8 + 106.4) | 4.82x | 21.1 min |
| 18,000 (9 + 2, 13 + 1) | 100.52 s (89.20 s) | 426.9 s (256.9 + 165.1) | 4.79x | 28.5 min |
| 21,600 (17 + 1, 13 + 2) | 124.72 s (113.30 s) | 550.5 s (308.0 + 236.7) | 4.86x | 36.7 min |

- Both big parts now run at the card's plain f32 rate (~2 TFLOPS): linear layers 56-65% of the step, attention
  34-43%. **Measured on one whole block** (18,000 tokens, 82-83 °C, 35 W, 2026-12-08): 8.66 s a block, so 415.4 s a
  step, **4.66x** c5's compute (27.7 min a clip): matmul 249.2 s (60%, 1.98-2.11 TFLOPS), attention 162.7 s (39%,
  1.96-2.02), norms, RoPE, GELU and residuals 7.0 s together (1.7%). The rest of the gap to c5 is the tensor cores (c5 does ~1.09 PFLOP a step at 21,600 tokens in 113.3 s,
  ~9.6 TFLOPS effective), which WebGPU reaches only through the experimental subgroup-matrix feature (section 4).
  On subgroup matrices (section 4) the matmul reaches 3.04 TFLOPS and attention 2.48: ~3.47x c5 (*est.*).
- The clip times are denoising only; VAE decode, guides and text encoding come on top (natively ~4-7 min of c5's
  11.8 min clip median; not yet measured in the browser).
- Over c5's 82 clips (14,400 tokens ×18, 18,000 ×45, 21,600 ×19) the mean browser clip is **28.7 min** of denoising
  (the first-cut kernels gave 83.0).
- 12 GB desktop and 24 GB cards: not measured; the probe page measures them on the visitor's card.
- **Quality vs c5:** the same model and steps; f32 arithmetic differs from c5's by ~1-2 of 255 per pixel. Same
  quality, slower.

**1.3B (fallback for GPUs that cannot hold the 14B working set).**
- Wan 2.1 VACE 1.3B (Apache-2.0); its card recommends 480P. About 2.6 GB in f16, ~1.4 GB at 8 bits.
- I found no permissively licensed 4-step distillation for VACE 1.3B. lightx2v publishes 14B LoRAs; the 1.3B
  step-distill work comes from Self-Forcing, whose license was not checked. So it runs 20-25 guided steps
  (two passes each).
  - c5 measured 6.4-7.4 s a pass natively at 832x480.
  - *est.*, applying the measured 4.79-4.86x: ~31-36 s a pass in a browser, i.e. **~20-30 min a clip (20-25 steps,
    two passes each): no faster than the 14B at 4 steps**, only smaller.
- **Quality vs c5:** lower. 480p, softer, weaker identity at angle. It is a memory fallback, not a speed tier.

**Choosing the tier at start-up (measured, not guessed).**
- WebGPU has no standard VRAM query, so the probe:
  - reads `adapter.info` and the limits;
  - allocates 256 MB buffers inside an `out-of-memory` error scope up to a cap, then frees them;
  - times the matmul, Q6_K and attention kernels at the video model's shapes, 16 × 64 MB `writeBuffer`, and a 512 MB
    OPFS write and read (built: `platform/probe/`).
- Rules:
  - **14B** if ≥ 5.0 GB allocates and streaming the 14.52 GB file takes less time than a step's compute. (A fixed
    0.5 GB/s rule would have failed this laptop: 0.39 GB/s measured, yet the 37.2 s of upload hides inside 829-1,692 s
    of compute.)
  - **1.3B** if ≥ 2.5 GB;
  - otherwise **no generation** (section 4).

### 3.4 Cut-out and relief

- **Cut-out:** U²-Net (rembg's weights, Apache-2.0; 175,997,641 bytes). c5 found it leaves the ground shadow out (it
  adds 0.02-0.44% under the car).
- **Relief:** Depth Anything V2 **Small** (Apache-2.0, 24.8M parameters; the one c5 uses). **Large is CC-BY-NC-4.0**,
  checked today, so only Small ships.
- Both are small ViT/CNN graphs.
- **Quality vs c5:** the same models, so the same results. Test: mask IoU ≥ .995 and depth correlation ≥ .999 against
  goldens.

### 3.5 Cameras without COLMAP

c5 used pycolmap (SIFT inside the outlines; placing onto known frames; a joint solve with focal priors). The browser
gets its own **camera crate** (Rust/WASM, in the planner workspace):

- **Features:**
  - SIFT in WGSL (the patent expired in 2020), inside the outlines. Our own implementation; no GPL code.
  - Matching on the GPU: mutual nearest neighbor plus a ratio test, over neighbor pairs only (in-clip consecutive
    frames; lattice neighbors within ~25°).
  - Features and matches are cached in OPFS, so a clip adds only its own.
- **Placement onto known frames** (`WEAVE_PLACE=onto`): triangulate from known cameras, then PnP with RANSAC for the
  new frames, one shared lens per clip.
  - The hero is left out for clips that set out from it (`PLACE_HERO=held`).
  - Retry without the hero.
  - A frame that jumps off the clip's path is left out.
- **Joint re-solve:** Levenberg-Marquardt bundle adjustment with a Schur complement.
  - Huber at 2 px.
  - A log-focal prior: frame to clip 2%, clip to shared; the shared focal held to .05% after the first solve, and a
    placed frame's focal to .5%.
  - A similarity transform onto the current world; write only on a p90 move > 3%.
  - It starts from the current cameras, unlike COLMAP's start from scratch. That avoids the initial-pair stall that
    broke c5's solve from 07:07 to 09:41 (3 of 397 frames registered).
  - It still runs a from-scratch check every 8 clips.
- **Size:** 574 cameras × 7 parameters plus ~20k points; the reduced camera system is ~4,000². *est.* 2-10 min a solve
  in WASM threads (c5's mapping: 415-463 s). It runs on the CPU while the GPU fits.
- **Quality vs c5:** equal if parity holds.
  - Risk: our SIFT finds fewer matches, which hurts front views (plain SIFT placed grow-003 in 2 of 9 runs before
    placement onto known frames: 15 of 15).
  - Parity test: section 7, phase 3.
- **License:** our own code. MoGe-2 (MIT) stays out of v1.

### 3.6 The local judge (gap 2)

c5's judge was Claude Opus looking at sheets, plus logged numbers. On c5's 122 judged views (52 keep, 54 doubt,
16 retire), the logged local numbers separate keep from retire, but barely keep from doubt (computed today from the
clips' `judge.json`):

| number | keep vs retire, AUC | keep vs doubt or retire, AUC |
| --- | --- | --- |
| DINOv2 likeness to the hero (`same_hero`) | .882 | .701 |
| DINOv2 likeness to the nearest given view | .789 | .684 |
| fine detail against the hero | .811 | .631 |
| LPIPS drift from the nearest given frame | .734 | .676 |
| all four, logistic, leave-one-clip-out | .865 | .654 |

So global likeness alone is not a judge. c5's best signals were geometric and fit-based, and the plan puts them first.
**The local judge, in order (each step can only set aside, never promote):**

1. **Geometry, right after placement** (as c5):
   - the frame is placed;
   - it is within 6° of a free node, or its node can move;
   - it is on the shell by size (≤ 15%);
   - its size inside the clip wanders by less than 7%;
   - its object is ≥ 24 px from every edge.
2. **Shape against neighbors, not the hero.**
   - The new view's mask is compared with the visual hull of the kept views, projected through its own camera:
     height/width ratio and the reach at either end.
   - This is c5's outline check (`between/shape.py`), which showed the judge's "proportions" score was not a shape
     measure.
   - Object-agnostic: the hull comes from the views alone.
3. **Identity against the views that see the same part.**
   - DINOv2-small patch features of the new view against the 3 nearest kept views (by camera angle) whose cameras
     overlap it. The hero is used only within ~40° of it.
   - This fixes the rear blind spot: c5's v324 scored .65 against the hero and .83 against its neighbors.
4. **Sharpness and drift:** fine detail against the given views; LPIPS steps between frames.
5. **Admission check once a fit exists** (the rule in 2.1), and the K-fold refresh for what slips through.
6. **Optional local VLM:**
   - Qwen3-VL-2B-Instruct (Apache-2.0, 2B; ~1.5 GB at 4 bits; *est.* 20-60 s a view in a browser);
   - asked only in the doubt band, and for the parts notebook (one-of parts such as a fuel flap);
   - off by default; it must beat steps 1-5 on the calibration set to be switched on.

**Calibration against c5's records.**
- Labels:
  - Claude's verdicts (judge.jsonl: 68 clip records);
  - stronger outcomes: the owner's hand retirements (for example v458);
  - whether a view survived into the signed-off pick of 47;
  - each view's held-out error from the inconsistency maps (history 2026-12-07 09:07, 15:07, 19:45).
- Fix known label noise first:
  - rear views judged against the hero;
  - "between" views marked down for softer detail.
- The judge replays offline on a read-only copy of c5's frames (CPU harness). Thresholds are set for **≤ 5% of keeps
  set aside**: a wrongly dropped view costs a 21-37 min clip (measured rates), while a wrongly kept one costs only fit quality and the
  refresh can still catch it.
- Report agreement with Claude (κ) and with the owner's decisions.
- c5's pictures descend from a non-commercial FLUX model. They are used for internal calibration only, never published.
  The shipped thresholds are re-checked on a run whose hero came from an Apache model (phase 11).
- **Quality vs c5:** the semantic look is lost (wrong grille, second fuel flap) unless the VLM qualifies. Rear views
  gain. Expect more subtle redraws to be kept early on, with the fit-based checks taking over once a fit exists.

### 3.7 The fit, and the viewer (gap 4)

**Base.**
- **Brush** (ArthurBrussee/brush, Apache-2.0, checked today): Burn plus WebGPU, trains in the browser.
- v0.3.0 has MCMC-like growth with a maximum count, an LPIPS loss, separable SSIM, training on alpha and masks, and an
  `init.ply` start.
- Our own trainer crate is CPU-only (hand-written EWA forward/backward with f64 gradient checks). It becomes the
  **reference** for gradient tests of every term we add, and the fallback for tiny refits without WebGPU.
- Burn (MIT or Apache-2.0, checked) is also the candidate single tensor runtime for the small models (`burn-onnx`; its
  operator set is limited). One shared `GPUDevice` for all stages matters in a browser.

**c5 fit settings in WebGPU, term by term:**

| term | feasible? | how |
| --- | --- | --- |
| L1 + .2·SSIM + .2·alpha-mask L1 on a random backdrop color per step | yes | Brush's losses plus the backdrop composite |
| LPIPS .1 (from 15% of steps) | yes | Brush has LPIPS (which backbone it uses is to check). c5 used SqueezeNet LPIPS; parity decides. |
| Outside cost 1 (alpha outside the outline) | yes | one masked mean |
| Color smoothness .1 (9 nearest neighbors, refreshed every 200 steps) | yes | kNN on a GPU hash grid, or k-d tree in WASM (*est.* ~1 s for 200k) |
| Color from the views (median over views that see it, ≥ 2 views) | yes | one projection pass; per-Gaussian median over ≤ 64 values |
| SH degree 3 | yes | Brush supports SH |
| 200k Gaussians with relocation; opacity cost .01; flat cost 100 | yes | MCMC-style relocation plus the two regularizers |
| Per-view exposure (one gain, centered each step) | yes | 1 parameter per view |
| Per-view camera correction (7 numbers, from 50%) | needs work | pose gradients in Brush's backward (to check); test against our CPU gradients |
| Train at 640x360, crop to the object box, 1 in 8 whole frames | yes | input pipeline |
| Held-out views lined up afterwards | yes | 150-step line-up with the Gaussians frozen |

**Expected speed:**
- c5's fast path: fresh 8,000 steps in 14.1 min, warm 3,000 in 5.9 min, on the 6 GB card.
- *est.* in a browser: 1.5-2.5x that, i.e. **~20-35 min fresh, ~9-15 min warm**.
- **Quality vs c5:** expected within noise if the parity test passes (held-out LPIPS within .005 of .1343).

**Viewer.**
- The page viewer already shades SH degree 3 (WebGL2).
- Add a WebGPU draw path that reads the fit's buffers directly (live preview without readback), with GPU sorting.
- Export as today (`.ply`, `.splat`).
- **Quality vs c5:** the same as c5's signed-off page (SH colors matched gsplat to 3.6e-7).

### 3.8 Quality against c5, one line a stage

| stage | against c5 |
| --- | --- |
| Hero | Unknown. FLUX.2 klein 4B (Apache) replaces c5's non-commercial FLUX 3 klein. The Wan single frame is likely weaker. Phase 8 measures. |
| Text encoding | Same, if 8-bit umT5 keeps cosine ≥ .999. |
| Clips, 14B | Same model, steps and settings; ~1-2/255 arithmetic noise; 4.79-4.86x slower (measured rates). |
| Clips, 1.3B fallback | Lower: 480p, softer, weaker identity at angle. |
| Cut-out, relief | Same models, so the same results. |
| Cameras | Same method in our own code; equal if phase 3's parity holds. The risk is fewer SIFT matches on front views. |
| Judge | Loses Claude's semantic look; gains neighbor comparison at the rear. Expect more subtle redraws kept until the first fit. |
| Fit | Same terms on Brush; expected within noise (phase 6 gate: held-out LPIPS within .005). |
| Viewer | Same SH 3 color as c5's signed-off page. |
| Autonomy | Loses the owner's and agents' mid-run fixes. Yield is below c5's until the yield planner proves out. |

## 4. Hardware floor

| | needed |
| --- | --- |
| **Browser** | Chrome or Edge with WebGPU: Windows/macOS 134+. On Linux, per the WebGPU rollout: Intel Gen12+ from 144; NVIDIA with 2024-05+ drivers on Wayland from 147-148; f16 on NVIDIA from 155-156. Firefox: Windows 141+ and Apple-silicon macOS 145+ are untested targets; Linux is not confirmed, so treat it as unsupported. Safari: not targeted in v1. Memory64 is not needed: big tensors live in GPU buffers and OPFS, not in WASM memory. **Measured here (2026-12-07, headless, Linux, Wayland session, NVIDIA driver 580):** Chrome 151 stable exposed no NVIDIA adapter (null with the Vulkan flags, SwiftShader without; chrome://gpu: WebGPU disabled). Chrome for Testing 156 exposed it (nvidia, ampere, subgroups 32). Headed Chrome 151 was not tried. Playwright's `--disable-field-trial-config` may hide a rollout from stable (untested). The phase 0 harness uses Chrome for Testing 156. For Linux visitors with NVIDIA, the floor is therefore, for now, a Chrome that exposes the adapter (156 here), until stable headed Chrome is checked; the page's probe says so plainly when no adapter appears. |
| **GPU, 14B tier** | ≥ 6 GB VRAM with ≥ 5 GB allocatable to the page; **8 GB recommended**. A 6 GB laptop card is right at the floor. |
| **GPU, 1.3B tier** | ≥ 4 GB (≥ 2.5 GB allocatable) |
| **RAM** | 16 GB recommended (the page cache carries the 14B stream); 8 GB works, slower |
| **Disk (OPFS)** | 14B tier ~30 GB free (models ~22 GB after quantizing, ~5 GB of project, some headroom); with the FLUX.2 hero ~36 GB; 1.3B tier ~14 GB. The page asks for persistent storage (`navigator.storage.persist()`). Chrome enforces about 60% of the disk per origin. Firefox caps best-effort storage at the smaller of 10 GiB and 10% of the disk (persistent: up to 50%). |
| **Download** | 14B tier ~27.4 GB; ~43 GB with FLUX.2 (bf16 downloaded, quantized on arrival) |
| **Below the floor** | No WebGPU, or < 2.5 GB allocatable: the page says why and offers what still works: the viewer, the CPU trainer on given pictures, and the planner. Disk too small: shows the shortfall before any download. Between 2.5 and 5 GB: the 1.3B tier, labeled lower quality. |

## 5. Autonomy (gap 3)

### 5.1 The loop (one worker, one GPU device)

1. hero
2. cut-out
3. root camera
4. relief guides
5. clip
6. masks
7. geometry judge
8. placement
9. joint re-solve on the CPU (overlaps the next fit when no write is due)
10. admission (once a fit exists)
11. pool update
12. fit: warm, or fresh by the rules in 2.2; the first fit after 4 clips, as in c5
13. every 8 clips, the K-fold refresh
14. the planner's next clip

After each fit, the current best `.ply` is exported, so the visitor can stop at any time with a usable object.

### 5.1a How the planner grows into unseen parts (from c5, 2026-12-08)

c5's back drifted. A row of low rear-quarter views grew sideways from drifted given pictures, and each step inherited the last one's narrowing. The owner then dropped eight views by eye and set a better path by hand: up and over the top from a high frontal view, as a band cross-checked left and right. The planner must find such paths itself, for any object, with no object knowledge and no symmetry prior. Every number below is a parameter with a general default that calibrates on the run's own records.

- **Measured symmetry first (owner, 2026-12-08):** "if something seems mostly symmetric it should grow along the axis of symetry to help maintain that symetry globally".
  - Find the fit's best mirror plane (well-observed Gaussians, opacity-weighted), and score it against random planes and scrambled points.
  - If the plane passes, the route follows the plane's great circle on the view sphere: views there see both halves alike. The band grows in mirror pairs, so both halves advance together.
  - Nothing is ever mirrored or constrained: symmetry steers where to grow, never what the object is.
  - Re-measure after each fresh fit.
  - With no symmetric plane, use the shared-visibility route below.
- **Target:** the largest region with no confirmed view within a few links.
- **Seed:** the confirmed view with the most *two-sided support*: the share of its visible surface (from the fit) that confirmed views on both sides of it also see, from directions far enough apart. A high central view usually wins.
- **Route:** the cheapest path over the lattice from seed to target. A step costs more as its expected shared visibility with confirmed views falls, so over the top beats around the side when the side path loses the far side. The route is recomputed after each confirmation.
- **Frontier, not strand:** each step is a band (the route node and its neighbours on each side). Crossing clips from both sides confirm the band before it moves on. The band widens where measured disagreement is high. A node that fails twice is parked, and the band passes it only when its neighbours agree across the gap.
- **Never stall (owner, 2026-12-08):** "keep making progress in making new views". The planner maximises newly confirmed views per GPU-hour. The route and band only weight that value; they are not gates.
  - Each band step has a small clip budget, then tries its row, its mirror partner and another crossing angle. After that it is parked, and growth moves to the best other frontier.
  - Several frontiers stay live at once.
  - A stall detector widens the choice when the confirmation rate falls below half the run's own rate.
- **Owner overrides:** owner keep and owner drop are evidence with the highest weight; owner waypoints replace the route. All of them are optional.
- **Calibration:** on Dec 8 the ledger's outline evidence flagged all five of the owner's first drops. The judge alone kept one and only doubted two. Automatic checks are scored against owner verdicts whenever these are given.
- **Status:** being built in c5 as `WEAVE_ROUTE=auto`; ported to the planner crate after c5 has tried it.

### 5.2 Stop conditions (all measured, any one stops growth; a final fresh fit follows)

- **Coverage:**
  - every direction in the band −10°..+45° is within 12° of an admitted view (the band is a setting; below the horizon
    off by default);
  - this needs ≥ ~50 well-spread views;
  - after 66 clips, c5's 65 views had only 42.3% of 0..45° within 10° of a view (52.7% within 15°), with a 126.6° gap
    in azimuth round the rear (computed today from `fitted.json`).
- **Yield stall:** kept views per clip over the last 8 clips < .25, and the yield planner has parked every reachable
  target.
- **Quality plateau:** two K-fold refreshes in a row improve held-out LPIPS by less than .003 (the measured
  fit-to-fit spread).
- **Budget:** the visitor's hour limit, or disk headroom.

### 5.3 Failure handling and resumability

- **Clip failure** (out of memory, device lost): the device is created again and the clip runs on with the next seed.
  Three failures in a row pause the run with a plain message (c5's rule). Out of memory twice in the 14B tier offers
  the 1.3B tier.
- **Placement failure:** retry without the hero; otherwise drop the frames.
- **Re-solve under 95% registered:** keep the world and log it (c5's fail-safe).
- **Judge or admission set-aside:** the node is made again at most twice (`REDO`). `ONCE` applies. The yield planner
  parks the target.
- **Fit diverging (NaN or a loss jump):** restart from the last good checkpoint at half the learning rate, then fresh.
- **Storage:** `persist()` is requested before the first download. Quota is checked before every large write. Eviction
  is detected (models missing) and handled by a re-download that resumes from verified bytes.
- **Device lost / watchdog:** dispatches are kept short. On `device.lost`, rebuild and resume from the last step
  checkpoint.
- **Resumability:** the project folder in OPFS mirrors the runner's: `project.json`, `events.jsonl`, `state.json`,
  `work/`, `out/`.
  - Writes are atomic (write a temporary file, then move it).
  - Every stage is idempotent.
  - Checkpoints: the clip's latents after each denoising step (~5.5 MB), the fit every 500 steps, the BA state after
    each solve.
  - A reload resumes at the last step boundary: at most ~8 min lost in a clip and ~2 min in a fit.
  - The Web Locks API keeps a second tab from running the same project.
  - The Screen Wake Lock is offered while the page is visible.

### 5.4 Time and GPU cost per object (clip times from phase 0's measured kernel rates; the rest *est.* until phases 6 and 7)

c5 natively on the 6 GB laptop card (measured):
- 66 clips: clip median 11.8 min; full cycle 30-34 min late on 2026-12-07.
- Fresh fit 14.1 min; re-solve ~7 min on the CPU; admission 8-11 s.
- About one kept view per clip.

In the browser on the same card, using the mean clip over c5's mix of clip lengths (28.7 min of denoising, measured
kernel rates), plus ~20-25 min a cycle for VAE, placement, re-solve, admission and the fit (3 of 4 warm) (*est.*):

| kernels | one cycle | object to the coverage stop (40-60 clips at a planner yield of ~1-1.5) | at c5's yield and spread (~100 clips) |
| --- | --- | --- | --- |
| 14B, tiled f32 attention (default; measured rates) | 48.7-53.7 min | **32.5-53.7 GPU-hours** | 81.2-89.6 h |
| 14B, first-cut attention (phase 0's first run, for the record) | 103.0-108.0 min | 68.7-108.0 h | 171.7-180.0 h |
| 1.3B tier (*est.* from the measured factor) | 40.4-55.0 min | 26.9-55.0 h, lower quality | |

Bigger cards are not measured; the probe page measures the visitor's card before a run and the page states the
hours from that.

Milestones on the 6 GB card:
- the hero after ~6 min (*est.*: ~4.0 min of denoising plus VAE and text encoding);
- a first partial 3D object after 4 clips and a fit: ~3.2-3.6 h;
- the ring all round at the hero's height after ~15-20 clips: ~12.2-17.9 h.

Still long: an object is one and a half to two and a quarter days of GPU time on this card. Only the tensor cores
(subgroup matrices, section 4) close most of the remaining 4.8x. The page must state the hours before it starts.

## 6. Downloads, licenses, storage, security

- **Downloads go straight from Hugging Face** (and rembg's release for U²-Net) at the pinned revisions in
  `models.json`.
  - Range requests resume after a reload.
  - A streaming SHA-256 runs over the original bytes and must match the pin.
  - Then **quantize on arrival** (bf16 → 8-bit, or 4-bit for the Qwen3 encoder) into OPFS. The original is dropped
    unless the setting keeps it.
  - Nothing is re-hosted, so provenance stays the upstream repository.
- **Each model's license is shown and accepted** before its download, from the manifest's source, license URL and note.
  Only Apache-2.0, MIT or BSD; no gated models; no SuperPoint. Still to verify at pin time:
  - the LPIPS weights (BSD-2-Clause in the LPIPS repo) and SqueezeNet (torchvision, BSD-3-Clause);
  - the ONNX Runtime Web license (MIT), if it is used;
  - CubeCL's license.
- **Site headers.** The make/ page needs:
  - `connect-src` for the Hugging Face hosts (including the LFS/Xet CDN, which redirects);
  - `wasm-unsafe-eval` and `worker-src 'self'`;
  - cross-origin isolation for WASM threads (COOP plus COEP `credentialless`, since HF answers with CORS headers).
  These go into `_headers` and the Bunny rule for that path, as for `/play/splatweave/*`.
- **Nothing generated is published.** Objects stay in the visitor's OPFS until they export. No telemetry.

## 7. Build order

Tests run headless in Chrome:
- logic and correctness at small sizes on **SwiftShader WebGPU** (CPU), so they run now;
- speed and full-size parity on **this machine's RTX 3050 6 GB** (Wayland, NVIDIA 580 driver, Chrome 151) once the
  GPU is free. Phase 0 confirms the flags and that Chrome picks the NVIDIA adapter rather than the Intel iGPU.

Each phase ends with its test passing.

Marks:
- **[CPU ∥]**: can run in parallel on this machine now. Light: one at a time under `build.lock`, `cargo -j2`, about
  1 GB of RAM.
- **[GPU]**: needs the GPU, one at a time, after the owner's go. The card belongs to the live experiment.

| # | phase | test | runs |
| --- | --- | --- | --- |
| 0 | **Probe and kernel spike.** Capability page (adapter, limits, features, allocation probe, OPFS and upload GB/s). WGSL f16/f32 matmul, Q6_K dequant-matmul, one flash-attention tile; the factor against c5's native numbers. | Probe JSON saved. Matmul within 1e-3 of numpy. **Go/no-go:** the measured slowdown and *est.* minutes a clip replace the estimates in this plan. **Done 2026-12-08:** every kernel within 8.3e-7 of numpy on SwiftShader and on the RTX 3050. First-cut step 12.65-14.93x c5's compute; with the tiled attention kernel (1.98 TFLOPS, now the default) **4.79-4.86x**, ~29 min a clip, 32.5-53.7 GPU-hours an object. `shader-f16` needs the Dawn toggle `vulkan_enable_f16_on_nvidia` (+8% on matmul). Estimates replaced (1, 3.3, 4, 5.4). Go; the tensor cores (subgroup matrices) are the remaining lever. | [GPU] ~1 h |
| 1 | **Platform.** OPFS project store, event log, atomic state, Web Locks, resume. Model manager (manifest, ranged download, streaming SHA-256, quantize on arrival, license screen, quota and `persist()`). | Kill the tab at 50 random points: identical state after resume. Tampered byte rejected. Resumed download byte-identical. Fixtures only, no large downloads. | [CPU ∥] |
| 2 | **Planner port** to the c5 lattice (2.1 rules), plus the switched-off yield planner and ring-retry fix. | Replays c5's recorded states (read-only copies of `lattice.json`, `fitted.json`, `clips/*/clip.json`): same next clip as `car_weave` at every step. Property tests for spacing and voids. | [CPU ∥] |
| 3 | **Camera crate:** SIFT (CPU WASM first, WGSL later), matching, placement, joint BA with focal priors, shell by size. | On c5's 574 frames: all registered; reprojection ≤ 1.6 px; camera moves against c5's last solve within its repeatability (median ≤ .6%, p90 ≤ 3.5%); hidden known cameras re-placed with median ≤ .1°. | [CPU ∥] |
| 4 | **Judge calibration** in the CPU harness on c5's records (3.6). | ≤ 5% of keeps set aside. Catch rate on retires and owner set-asides reported, against the current .865 AUC. The rear check passes on v324-like views. | [CPU ∥] |
| 5 | **Small models on WebGPU:** U²-Net, Depth Anything V2 Small, DINOv2-small, LPIPS. | Against harness goldens: mask IoU ≥ .995, depth r ≥ .999, feature cosine ≥ .999, LPIPS within 1e-3. SwiftShader for logic, the GPU for timing. | [CPU ∥] now, [GPU] timing |
| 6 | **Fit on WebGPU:** Brush fork plus the c5 terms (3.7), warm/fresh rules. | Gradients of each added term against the CPU trainer (f64). On c5D's cameras with 9 views held out: held-out LPIPS within .005 of .1343; fur, missing share and page score reported; minutes per 1k steps. | [GPU] |
| 7 | **Wan VACE on WebGPU:** umT5 streamed, then 1.3B (smaller, quick goldens), then 14B streamed from OPFS; LoRA; 3D VAE tiled. | Per kernel against goldens. One DiT block rel. error ≤ 1e-2. A full 1.3B clip within ~2/255 mean of native (as c5's streaming proof). 14B: one step against native, then one clip; seconds a step and peak memory against the probe. | [GPU], the longest phase |
| 8 | **Hero:** FLUX.2 klein 4B port (Qwen3-4B encoder, transformer, VAE) and the Wan single frame; prompt checks and seed pick. | Goldens against diffusers. 20 object prompts × 4 seeds: share passing the automatic checks, plus the owner's look at a sheet. The default is chosen by this test. | [GPU] after 7 (shared kernels) |
| 9 | **Orchestrator:** the loop, stop conditions, failure handling, budget. | End to end on SwiftShader with a **stub video model** (renders a procedural object from the asked cameras, plus noise and drift as the planner's toy model does): reaches the coverage stop and survives reloads. | [CPU ∥], with the stub |
| 10 | **make/ page integration** (the other agent's page), live preview, export, headers. | The existing page-test style: desktop and phone, CSP, Bunny rule, check_site. | [CPU ∥] |
| 11 | **Two real objects end to end** on this machine: "a race car" and one non-car object. Apache hero; nothing published. | Time and GPU-hours against section 5.4. Held-out LPIPS and coverage against c5. The judge re-validated on Apache-hero data. Owner's look. | [GPU], days |

**Parallel now:** 1, 2, 3, 4, 9 and 10 (plus the logic half of 5), within the RAM limit.
**Serial on the GPU:** 0 → 6 and 7 → 8 → 11 (6 and 7 do not share the GPU at once).

## 8. Open questions for the owner

1. The hero default: FLUX.2 klein 4B (+16 GB download) or the Wan single frame. Phase 8 measures both; this is a
   choice of download size against quality.
2. The coverage band: −10..45° by default, or include from below (the model draws undersides badly; c5 never asked).
3. Whether the optional local VLM (Qwen3-VL-2B) is worth its 1.5 GB if phase 4 shows it adds nothing.
4. Disk: phase 7 and phase 11 need ~30-40 GB free here (16 GB free now).

## 9. Sources checked (2026-12-07)

- FLUX.2 [klein] 4B: https://huggingface.co/black-forest-labs/FLUX.2-klein-4B (Apache-2.0 tag, LICENSE.md, tree
  sizes, `text_encoder/config.json`)
- Qwen-Image: https://huggingface.co/Qwen/Qwen-Image (Apache-2.0; `text_encoder/config.json`)
- Wan 2.1 VACE 1.3B: https://huggingface.co/Wan-AI/Wan2.1-VACE-1.3B (Apache-2.0, 480P recommended)
- Depth Anything V2: https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf (Apache-2.0, 24.8M);
  https://huggingface.co/depth-anything/Depth-Anything-V2-Large (CC-BY-NC-4.0)
- DINOv2-small: https://huggingface.co/facebook/dinov2-small (Apache-2.0, 22.1M)
- Qwen3-VL-2B-Instruct: https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct (Apache-2.0)
- Brush: https://github.com/ArthurBrussee/brush (Apache-2.0 LICENSE; releases v0.3.0)
- Burn: https://github.com/tracel-ai/burn (MIT or Apache-2.0; WebGPU backend; `burn-onnx`)
- Chrome WebGPU: https://developer.chrome.com/blog/new-in-webgpu-147-148 (Linux NVIDIA on Wayland),
  https://developer.chrome.com/blog/new-in-webgpu-155-156 (f16 on Linux NVIDIA),
  https://developer.chrome.com/blog/new-in-webgpu-134 (subgroups)
- Firefox WebGPU: https://web.dev/blog/webgpu-supported-major-browsers
- Subgroup matrix availability: https://web3dsurvey.com/webgpu/features/chromium-experimental-subgroup-matrix
- NVIDIA buffer cap: https://dawn.googlesource.com/dawn/+/4d0ebb4a8ef52203223e97bc15880e7fb0f733c5
- Storage quotas: https://developer.mozilla.org/docs/Web/API/Storage_API/Storage_quotas_and_eviction_criteria
- Memory64: https://caniuse.com/wf-wasm-memory64
- Community FLUX.2 klein WebGPU ports (feasibility only, not used): https://huggingface.co/radames/flux2-klein-edge-web,
  https://huggingface.co/MarkShark2/flux2-klein-4b-onnx-webgpu-q4
