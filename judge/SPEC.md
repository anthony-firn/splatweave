# The local judge: specification (phase 4)

The judge decides, after every clip, which new views join the pool the fit trains on. It replaces c5's judge (Claude
Opus looking at sheets). It runs in the browser in phase 5: WGSL for DINOv2-small and the hull, Rust for the rest. This
file is what the port must match; `swjudge/` is the reference implementation, and `calibrate.py` replays it on c5's
records.

**One rule above all: each stage can only set a view aside, never promote one.** A stage whose inputs are missing
(too early in a run, no kept view near enough) is *weak* for that view and never sets it aside.

## Inputs, per new view

- the frame (RGB), its outline (the cut-out mask), its camera after placement (camera-to-world pose, OpenCV axes; K in
  pixels);
- the pool: the views kept so far (picture, outline, camera), the hero included;
- the clip's log numbers: fine detail against the clip's given views (`sharp`), LPIPS steps from the nearest given
  frame (`drift`); after phase 5 these come from the browser's LPIPS;
- once a fit exists: the admission check's regions (`car_admit`'s a, b and the angle to the nearest seen view).

Directions: the object's middle is the point nearest every camera's optical axis (least squares over all placed
cameras). A view's direction is the unit vector from the middle to its camera; angles between views are angles between
directions.

## Stage 1: geometry (c5's rules, ported as they are)

Placed; within 6 degrees of a free node or its node can move; on the shell by size (<= 15%); size wander in the clip
under 7%. These belong to the planner and camera crates (phases 2 and 3) and are not recalibrated here.

**Edge (implemented here):** the outline's bounding box comes nearer than **24 px** (full size) to any picture edge ->
set aside, unless the view is the node's third picture or later (then kept, doubtful), as c5's `WEAVE_EDGE`.
`margin = min(x0, y0, W - 1 - x1, H - 1 - y1)` over the outline's pixels.

## Stage 2: shape against the kept views' hull

1. **Grid.** Voxels of 3 cm over the object's box (in the harness: the box of a coarse hull, 12 cm voxels within 4 m of
   the middle, kept where seen by half the views and off the outline in at most 2, grown by 15% + 12 cm a side).
2. **Each kept view's say** (computed once per view, kept as two bit sets): outlines at half size (640 x 360), grown by
   2 px (binary dilation, 3 x 3 cross, 2 iterations) for calibration error; a voxel centre projected with K / 2 is
   *seen* if in front of the camera and inside the picture, *out* if seen and off the outline. Pixel = floor(u), floor(v).
3. **Hull** of a set of views: voxels seen by >= 3 of them and out in <= **1** (a vote: one bad view cannot carve it).
4. **Silhouette** through a camera: each inside voxel drawn as a square of side 2r-1 px, r = max(1, ceil(step x fx /
   (2 z))) at half size, centred at round(u, v); then holes filled.
5. **Measures** of an outline m against a silhouette s (both half size): W, H = outline width, height / the
   silhouette's (bounding boxes); A = H / W; out = share of m outside s; also L, R, iou, miss (recorded, not judged).
6. Signal: **`outside` = out** (object where the kept views see none: a roof drawn higher, a nose drawn longer, a view
   placed wrong). A loose hull can only lower it, so it needs no self-reference.
7. Recorded, off: `narrow = ln A - ln A_ref`, where `A_ref` is the median A of the view's nearest kept views (stage 3's
   neighbours), each measured against the hull of the pool without it (the hull's own error there). On c5 its keep tail
   is long (early hulls from a few views read good views as 30-90% too tall), so it sets nothing aside.

The hull of view v's comparison is built from the pool *before* v's clip; v's own clip never takes part.

## Stage 3: likeness against the kept views that see the same part

1. **Features.** DINOv2-small (facebook/dinov2-small, Apache-2.0; model.safetensors sha256
   `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1`). The crop is c5's: the outline's box with a 6%
   margin each side, made square about its centre, rounded to whole pixels; filled with the median backdrop colour
   (pixels off the outline) where it leaves the picture; resized to 336 x 336 bicubic; ImageNet mean and std. The
   network as `swjudge/dino.py` (pre-norm ViT-S/14, 12 layers, 6 heads, layer scale, exact GELU, final layer norm;
   position embeddings 37 x 37 resized to 24 x 24 bicubic, align_corners false, no antialias). The view's feature is
   the unit-length mean of the 576 patch tokens. Patch features: each token unit length; a patch counts as the object
   when >= 50% of it is inside the outline (the outline cropped the same way, resized bilinear, 14 x 14 means).
   Check: the reference reproduces c5's logged `same_hero` to three decimals.
2. **Neighbours.** The 3 kept views nearest by angle within **40 degrees**; the hero is one of them only within 40
   degrees too (so the hero never judges the rear).
3. **Likeness** to a neighbour: the cosine of the two features (`unlike` uses it); patch likeness: over the view's
   object patches, the best cosine among the neighbour's object patches, averaged (`unlike_parts`).
4. **Self-reference.** What likeness to expect at an angle comes from the pool itself: a straight line fitted to
   (angle, likeness) over every pair of kept views within 45 degrees of each other (needs >= 8 pairs, otherwise weak).
   Signal: `unlike = mean over neighbours of (expected(angle) - likeness)`; `unlike_parts` the same with patch likeness.

## Stage 4: sharpness and drift

`soft = 1 - sharp` (c5's fine detail: mean |grey - grey blurred by a 1 px Gaussian| inside the outline eroded 6 px,
against the median of the clip's given views); `drift` = the sum of LPIPS (AlexNet, 640 x 360) between neighbouring
frames from the nearest given frame to the view.

## Stage 5: admission once a fit exists (c5's rule, fixed)

A region is plainly other when a >= 1.8 and b >= 2.5 + 1.5 x max(0, deg - 4), deg the angle to the nearest seen view;
beyond 12 degrees a verdict is weak. Signal: `admit` = the worst redrawn region's b / B; set aside at >= 1. Its inputs
need a fit, so it is replayed from c5's recorded `admit.json` (24 views from 2026-12-07 03:29 on).

## Decision

Set aside when any active signal exceeds its threshold. Edge and admission are c5's rules, fixed. The four calibrated
signals take their thresholds from a preset (`priors.json`):

| signal | stage | set aside when | c5 preset (`thresholds.json`) | general prior: usual, p90 |
| --- | --- | --- | --- | --- |
| edge | 1 | outline nearer than 24 px to an edge (not a node's third picture) | fixed | |
| outside | 2 | share of the outline outside the kept views' hull | > 0.0548 | 0.015, 0.055 |
| unlike | 3 | likeness to the nearest kept views below what kept pairs show at those angles | > 0.0492 | 0, 0.045 |
| soft | 4 | 1 - fine detail over the given views' | > 0.2975 | 0.075, 0.2 |
| drift | 4 | LPIPS path from the nearest given frame | > 0.599 | 0.3, 0.55 |
| admit | 5 | b >= B in a redrawn region (a >= 1.8), within 12 degrees of a seen view | fixed | |
| narrow, unlike_parts | 2, 3 | off (recorded) | | |

## Online thresholds (`swjudge/online.py`, `priors.json`)

No threshold is about one object. The default (`general`) learns each threshold from the run's own judged views:

    usual = (n0 x usual0 + n x median(seen)) / (n0 + n)
    p90   = (n0 x p90_0  + n x p90(seen))    / (n0 + n)
    threshold = usual + z x (p90 - usual),   z = 2, n0 = 10

- `seen`: the signal over every view the run has judged so far, set aside or not (a weak signal never counts). Median
  and p90 are rank statistics, so a minority of bad views barely moves them; learning only from kept views ratchets the
  judge tighter (on c5: 4 keeps set aside instead of 2).
- The prior counts as n0 = 10 views, as the weave's guide check counts its prior. Its values are c5's 122 judged views
  (every verdict), rounded: a starting point the run replaces.
- z = 2 is 2.56 sd for a normal tail (~0.5% of good views per signal, ~2% over four), not fitted.
- Thresholds are taken before each clip and the clip's views join the counts after it.
- A new object with no history is judged by the priors alone (outside 0.095, unlike 0.09, soft 0.325, drift 0.8), and
  in its first two clips only by edge, sharpness and drift (no hull, no likeness line yet).
- Known limit: views get harder as a run leaves its given pictures (on c5 the keeps' median outside rose 0.002 ->
  0.025, soft 0.022 -> 0.099 from the first half of the run to the second), so run-wide statistics lag.
- **A usual that depends on difficulty, tried and not adopted** (2026-12-07). The usual and the spread became a line in
  a measured covariate (median and p90 regression, the prior a line too, n0 = 10): support (the number of kept views
  in the hull, log; frames from the clip's given picture; angle to the nearest kept view) or risk (the planner's own
  `1 - p_keep`, c5's yield rule: keeps 0.42 median, retires 0.79). Keeps set aside (stages 2-5, of 50) / retires
  caught (of 16) at z = 2, leave-one-clip-out | online | priors alone:

  | usual | LOCO | online | priors alone |
  | --- | --- | --- | --- |
  | flat (as above) | 0 / 7 | 2 / 7 | 0 / 7 |
  | outside ~ hull support | 0 / 7 | 2 / 8 | 0 / 7 |
  | drift ~ frames from the given | 0 / 7 | 2 / 7 | 0 / 7 |
  | drift ~ angle to the nearest keep | 0 / 6 | 3 / 7 | 0 / 6 |
  | all four ~ planner risk | 2 / 6 | 4 / 7 | 1 / 6 |

  Over z 1.5-2.5 the same: hull support is the only one that never costs a keep (at z 1.75 online 11 retires instead
  of 8, both 5 keeps), one to three retires of 16, within noise. Outside's rise follows hull support (Spearman 0.90:
  more views carve a tighter hull), drift's follows frames from the given (0.68), but on c5 hull support is also run
  order (0.99), so c5 cannot tell them apart. Risk makes it worse: a risky view is likelier bad, and a usual raised
  with risk excuses it. Scripts and numbers: the work folder's `scratch/diff_*.py`.

## Calibration (`calibrate.py`)

- **Data**: c5's 122 judged views (52 keep, 54 doubt, 16 retire; `orbit/clips/*/judge.json`, the same verdicts as
  `judge.jsonl`), and the owner's side's 3 hand set-asides (`snaps.json`: v330 and v317 of grow-000, v403 of
  cross-002). Positives: retire or hand set-aside.
- **What a view is compared with**: the pool just before its clip was judged, rebuilt from the clip records (each view's
  latest version made before then, unless set aside by then). c5 ran its judge in watch mode, so its pool also held
  views Claude retired: those, and the hand set-asides, are left out of the comparison (the pool a judge would have
  kept). The view's own clip never takes part. Cameras: c5's last joint solve (`world.json`); 11 frames that solve
  dropped borrow their node's current camera.
- **Thresholds**: for each signal, a threshold sits midway between the last keep it lets through and the next positive
  above it, never below the keeps' median + 3 x 1.4826 MAD. The set of thresholds catches the most positives while
  setting aside at most half of 5% of the keeps stage 1 passes (in-sample headroom: a threshold fitted at the edge of
  the keeps moves on new data); ties: fewer keeps, then more signals on (a signal that costs no keep stays on).
- **Honest numbers** come from leave-one-clip-out: each clip judged with thresholds fitted on the other 65. The 9
  held-out judge views of the fit are reported with and without; nothing is fitted on them alone.
- The signal set (four of six) and the headroom settings were chosen after a first leave-one-clip-out pass; the report
  shows the other settings beside the chosen one.

## Limits

- The first clips of a run have nothing to compare with but the hero (no hull, no likeness line): stages 2-3 are weak
  there. The owner's set-asides v330 and v317 (grow-000, 16 and 24 degrees from the hero: "nose short and tall") pass
  every signal here: likeness to the hero 0.906 and 0.882 against 0.78-0.94 for keeps within 30 degrees, soft 0.08,
  drift 0.38 and 0.56. **The hero-relief outline does not catch them either** (tested 2026-12-07): the hero picture's
  Depth Anything V2 Small depth, laid out as c5's `car_free.Relief` (as deep as 0.5, 0.8 or 1.1 of the car's width),
  drawn through each view's camera, against the view's outline. Within 30 degrees of the hero (26 keeps), v330 sits
  above 27-88% of the keeps and v317 above 46-92%, whichever form (shorter: 1 - W; taller for its length: H/W;
  1 - IoU) and depth scale; AUC against keeps 0.54-0.68; catching either costs at least two keeps. At matched pose the keeps are as short: grow-002's v296 (turn +16.3, level)
  0.935 of the relief's width against v330's 0.947 (+15.5), grow-035's v589 (+23.6) 0.897 against v317's 0.906 (+23.4).
  Every view turned the same way is 3-15% shorter than the relief, keeps included, at every depth scale, so the flaw
  the owner saw ("nose short and tall") is inside the outline, not in its proportions. No object-agnostic shape signal
  here separates them: that is the case for a model that reads the picture. (Not proposed as a fifth signal; scripts
  and per-view numbers: the work folder's `scratch/relief_*.py`, `relief/relief.json`.)
- The owner's third set-aside, cross-002's v403 (snapped to v458: a dark rear-roof panel, later judged probably the
  rear window, a long cabin, framing off), has drift 0.634: over the c5 preset (0.599), under the general prior (0.8);
  its shape and likeness are usual (outside 0.019, unlike 0.009; narrow 0.054, off).
- Disputed keeps: v295 (grow-042), set aside for its roof outside the hull, is ~9% narrower than the other kept views'
  hull (keepcheck 0.874 against a run median 0.952): probably a right catch. v306 (grow-006), set aside by drift 0.66 in
  leave-one-clip-out, has a usual shape (keepcheck 0.950, height 0.918) and is the keep most like its neighbours: drift
  there measures distance down the clip, not an error.
- A view drawn from the wrong angle but consistent with itself (cross-010) passes stages 2-4; placement (stage 1,
  the camera crate) must catch it.
- c5 has 50 keeps after stage 1: one keep is 2% of the budget.
- Sharpness and drift are c5's logged numbers until phase 5 ports LPIPS; admission is replayed from c5's records.
- The thresholds rest on one object whose views descend from a non-commercial model: re-check on an Apache-hero run
  (phase 11).

## Phase 5: the networks on WebGPU (`nets/`, `web/nn.js`)

- **One op list, two implementations.** `nets/graph.py` lists 21 ops (`OPS`, each with its exact meaning): convolution,
  transposed convolution (kernel = stride), max pool (PyTorch's ceil mode), bilinear resize (both coordinate rules),
  concat, add/sub/squared difference, relu/sigmoid/exact GELU, linear, layer norm, attention, per-row and
  per-channel scaling, token/image reshapes, row slices and means, row and channel normalisation, mean. It runs them
  in torch (float64 for goldens); `web/nn.js` runs the same list in WGSL (float32). Nothing else runs in either.
- **The networks are op graphs** built from the local weights, eagerly (each op runs as it is recorded, so a graph is a
  traced, shape-checked program):
  - U²-Net: rembg's ONNX file interpreted at the input size (its shape arithmetic folded, Conv+Relu fused); output d0.
  - DINOv2-small: patch embedding, CLS, position embedding (bicubic to the grid when the graph is built for a size),
    12 blocks, final norm; outputs the last hidden state and the judge's feature (unit mean of the patch tokens).
  - Depth Anything V2 Small, transformers' layout: the same backbone, states after blocks 3/6/9/12 normed, reassembled
    (1x1 conv, then transposed conv x4/x2, none, or 3x3 stride-2 conv), 3x3 neck convs, four fusion layers (residual
    units, bilinear resizes: 'half' for the residual, 'corners' for the upsampling), head (conv, resize to the input,
    conv+relu, 1x1 conv+relu).
  - LPIPS v0.1 on AlexNet (c5's drift step): scaling layer, five relu stages, channel norm, squared difference, 1x1
    linear layers, spatial means, sum.
- **Checked against the published references before export** (`nets/goldens.py`, `meta.json`): onnxruntime on the
  ONNX file at its fixed 320 x 320; transformers' Dinov2Model and the phase-4 harness; transformers'
  DepthAnythingForDepthEstimation; the LPIPS steps c5 logged for its clips.
- **Runtime** (`web/nn.js`): one buffer per weight, one command buffer per run; a tensor's buffer goes back to a free
  list once its last reader is encoded (passes in one command buffer run in order), best fit by size, graph outputs
  kept (activations at full size: see the timing table). Kernels: direct convolution (4 output channels a thread),
  16 x 16 tiled matmul, attention one query a thread, the rest one element a thread. Float32.
- **Test** (`tools/web_test.py`): headless Chrome on SwiftShader WebGPU (CPU) at small sizes (U²-Net 128, DINOv2 and
  depth 112, LPIPS 128 x 72) against the goldens: mask IoU >= .995, feature cosine >= .999, depth r >= .999, LPIPS
  within 1e-3; plus every op once on awkward sizes (`nets/opcheck.py`, within 1e-4). Full sizes (`goldens.py --full`)
  pass on SwiftShader too (U²-Net 320: 100 s, DINOv2 336: 89 s, depth 518: 299 s, LPIPS 640 x 360: 8 s).
- **GPU** (`--backend gpu`, 2026-12-08 08:19, one `gq` job): the platform lane's recipe (`platform/NOTES.md`: Chrome
  for Testing 156, Vulkan on the NVIDIA driver only, its flags, vulkaninfo first, the adapter asked up to 4 times),
  nvidia/ampere, float32. Every network within the same marks against the goldens and against SwiftShader's outputs
  (9/9). Card 75-80 C, SM median 1,410 MHz, at most 34.8 W (the power cap, as c5's clips).

  | network | first run | warm (median of 4) | activations | card memory, peak over idle |
  | --- | --- | --- | --- | --- |
  | U²-Net 320 x 320 | 1,055 ms | 456 ms | 166 MB | 609 MB |
  | DINOv2-small 336 x 336 | 475 ms | 250 ms | 9 MB | 254 MB |
  | Depth Anything V2 Small 518 x 518 | 1,883 ms | 1,566 ms | 150 MB | 589 MB |
  | LPIPS (AlexNet) 640 x 360 | 73 ms | 44 ms | 25 MB | 166 MB |

  Direct convolution and one-thread-per-query attention are the plain first kernels: depth at 518 spends its time in
  the full-resolution fusion and head convolutions. No `shader-f16` on this adapter.
- Converted weights, inputs and goldens live in the work folder, never in the repository.
