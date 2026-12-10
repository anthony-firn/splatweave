//! From pictures to a re-solve, streamed, the same natively and in the browser: a session starts from a manifest of
//! frames with their current cameras; each frame's picture and outline are added and turned into features (compact:
//! keypoints and u8 descriptors) when the session is flushed, the pictures then dropped, so no more than a batch of
//! pictures is ever held; the solve then matches, re-solves and lays the cameras onto the world, and answers JSON
//! (features per frame, the solve's stats, the move against the world, every camera, and timings).
//!
//! Manifest: {"frames": [{"name", "pose": 4x4 camera-to-world | null, "K": 3x3 | null, "keep": focal px | null}],
//!            "target": [x, y, z], "held": focal px | null, "views": [frame names], "pair_deg": 25}

use serde_json::{json, Value};

use crate::clock::now_ms;
use crate::geom::Cam;
use crate::gpusift::{self, Parity};
use crate::image;
use crate::matching::{self, MatchOptions};
use crate::par;
use crate::pipeline::{self, SolveOptions};
use crate::sift::{self, Features, SiftOptions};
use crate::twoview::TwoViewOptions;

/// (test) A change to a frame's features of the kind and size a GPU's arithmetic makes (NOTES.md, "The solve gate"):
/// every keypoint moved by up to `px` in x and y, a share `drop` of the keypoints left out, and a share `flip` of the
/// descriptor bytes moved by 1. Draws are uniform; with `drop` and `flip` 0 only the moves are drawn.
#[derive(Clone, Copy, Debug)]
pub struct Perturb {
    pub px: f32,
    pub drop: f64,
    pub flip: f64,
}

impl Perturb {
    pub fn apply(&self, f: &mut Features, rng: &mut crate::math::Rng) {
        let mut unit = || (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        let mut kp = Vec::with_capacity(f.kp.len());
        let mut desc = Vec::with_capacity(f.desc.len());
        for (i, k) in f.kp.iter().enumerate() {
            let mut k = *k;
            k.x += self.px * (unit() * 2.0 - 1.0) as f32;
            k.y += self.px * (unit() * 2.0 - 1.0) as f32;
            if self.drop > 0.0 && unit() < self.drop {
                continue;
            }
            kp.push(k);
            for &b in &f.desc[128 * i..128 * i + 128] {
                let flip = self.flip > 0.0 && unit() < self.flip;
                desc.push(match (flip, b) {
                    (false, b) => b,
                    (true, 0) => 1,
                    (true, 255) => 254,
                    (true, b) => if unit() < 0.5 { b - 1 } else { b + 1 },
                });
            }
        }
        f.kp = kp;
        f.desc = desc;
    }
}

#[derive(Clone)]
struct FrameIn {
    name: String,
    pose: Option<[[f64; 4]; 4]>,
    k: Option<[[f64; 3]; 3]>,
    keep: Option<f64>,
}

#[derive(Clone)]
struct Manifest {
    frames: Vec<FrameIn>,
    target: [f64; 3],
    held: Option<f64>,
    views: Vec<String>,
    pair_deg: f64,
}

fn nums<const N: usize>(v: &Value) -> Option<[f64; N]> {
    let a = v.as_array()?;
    if a.len() != N {
        return None;
    }
    let mut out = [0.0; N];
    for (o, x) in out.iter_mut().zip(a) {
        *o = x.as_f64()?;
    }
    Some(out)
}

fn rows<const R: usize, const C: usize>(v: &Value) -> Option<[[f64; C]; R]> {
    let a = v.as_array()?;
    if a.len() != R {
        return None;
    }
    let mut out = [[0.0; C]; R];
    for (o, x) in out.iter_mut().zip(a) {
        *o = nums::<C>(x)?;
    }
    Some(out)
}

fn manifest(v: &Value) -> Result<Manifest, String> {
    let bad = |what: &str| format!("manifest: {what}");
    let mut frames = Vec::new();
    for f in v["frames"].as_array().ok_or_else(|| bad("frames"))? {
        let name = f["name"].as_str().ok_or_else(|| bad("frame name"))?.to_string();
        frames.push(FrameIn {
            pose: if f["pose"].is_null() { None } else { Some(rows::<4, 4>(&f["pose"]).ok_or_else(|| bad(&format!("{name}: pose")))?) },
            k: if f["K"].is_null() { None } else { Some(rows::<3, 3>(&f["K"]).ok_or_else(|| bad(&format!("{name}: K")))?) },
            keep: f["keep"].as_f64(),
            name,
        });
    }
    Ok(Manifest {
        frames,
        target: nums::<3>(&v["target"]).ok_or_else(|| bad("target"))?,
        held: v["held"].as_f64(),
        views: v["views"].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default(),
        pair_deg: v["pair_deg"].as_f64().unwrap_or(25.0),
    })
}

/// Features of one frame from its picture and outline (outline widened by 4 px, as c5 gives COLMAP).
/// A frame's grey picture and its feature mask (the outline widened by 4 px, as c5 gives COLMAP).
fn frame_pictures(png: &[u8], outline: &[u8]) -> Result<(image::Gray, image::Mask), String> {
    let g = image::gray_from_png(png)?;
    let m = image::mask_from_png(outline)?.dilate(4);
    if m.w != g.w || m.h != g.h {
        return Err("outline and picture differ in size".into());
    }
    Ok((g, m))
}

pub fn frame_features(png: &[u8], outline: &[u8], opt: &SiftOptions) -> Result<Features, String> {
    let (g, m) = frame_pictures(png, outline)?;
    Ok(sift::sift(&g, Some(&m), opt))
}

/// A frame out on the GPU (web/gpusift.js): its pictures are kept until its records come back.
struct GpuFrame {
    i: usize,
    gray: image::Gray,
    mask: image::Mask,
    origin: (usize, usize),
    t0: f64,
}

#[derive(Default)]
struct GpuState {
    out: Option<GpuFrame>,
    frames: usize,
    fallback: usize,
    check: bool,
    parity: Parity,
    check_ms: f64,
}

fn cam_json(c: &Cam) -> Value {
    let r6 = |x: f64| (x * 1e6).round() / 1e6;
    let p = c.pose();
    let k = c.k();
    json!({
        "pose": p.iter().map(|r| r.iter().map(|&v| r6(v)).collect::<Vec<_>>()).collect::<Vec<_>>(),
        "K": k.iter().map(|r| r.iter().map(|&v| (v * 1e3).round() / 1e3).collect::<Vec<_>>()).collect::<Vec<_>>(),
    })
}

/// One re-solve, fed frame by frame.
pub struct Session {
    man: Manifest,
    feats: Vec<Option<Features>>,
    /// pictures and outlines added since the last flush: (frame, picture, outline)
    pending: Vec<(usize, Vec<u8>, Vec<u8>)>,
    sift: SiftOptions,
    features_ms: f64,
    gpu: GpuState,
}

impl Session {
    pub fn new(manifest_json: &[u8]) -> Result<Session, String> {
        let raw: Value = serde_json::from_slice(manifest_json).map_err(|e| format!("manifest: {e}"))?;
        let man = manifest(&raw)?;
        let n = man.frames.len();
        Ok(Session { man, feats: vec![None; n], pending: Vec::new(), sift: SiftOptions::default(), features_ms: 0.0, gpu: GpuState::default() })
    }

    pub fn frames(&self) -> usize {
        self.man.frames.len()
    }

    /// queue frame i's picture and outline (PNG bytes) for the next flush
    pub fn add(&mut self, i: usize, png: Vec<u8>, outline: Vec<u8>) -> Result<(), String> {
        if i >= self.man.frames.len() {
            return Err(format!("frame {i} is not in the manifest"));
        }
        self.pending.push((i, png, outline));
        Ok(())
    }

    /// features of the queued frames (in parallel where there are threads); their pictures are dropped
    pub fn flush(&mut self) -> Result<(), String> {
        let t0 = now_ms();
        let pending = std::mem::take(&mut self.pending);
        let so = &self.sift;
        let out: Vec<Result<Features, String>> = par::map(&pending, |(_, png, mask)| frame_features(png, mask, so));
        let idx: Vec<usize> = pending.iter().map(|p| p.0).collect();
        drop(pending);
        for (i, f) in idx.into_iter().zip(out) {
            self.feats[i] = Some(f.map_err(|e| format!("{}: {e}", self.man.frames[i].name))?);
        }
        self.features_ms += now_ms() - t0;
        Ok(())
    }

    /// (test) A second session with the same manifest and features (the queued pictures flushed first), to solve
    /// again (with other keypoints, say: `perturb`).
    pub fn fork(&mut self) -> Result<Session, String> {
        self.flush()?;
        Ok(Session {
            man: self.man.clone(),
            feats: self.feats.clone(),
            pending: Vec::new(),
            sift: self.sift.clone(),
            features_ms: self.features_ms,
            gpu: GpuState::default(),
        })
    }

    /// Frame `i`'s features as bytes (`Features::to_bytes`, the cache's form), once they are made.
    pub fn frame_bytes(&self, i: usize) -> Result<Vec<u8>, String> {
        match self.feats.get(i) {
            Some(Some(f)) => Ok(f.to_bytes()),
            Some(None) => Err(format!("frame {i}: no features yet")),
            None => Err(format!("frame {i} is not in the manifest")),
        }
    }

    /// (test) Every frame's features changed by `p` (`Perturb`), frame after frame from one generator seeded with
    /// `seed`: how much the solve moves for differences such as a GPU's arithmetic makes.
    pub fn perturb(&mut self, p: &Perturb, seed: u64) -> Result<(), String> {
        self.flush()?;
        let mut rng = crate::math::Rng::new(seed);
        for f in self.feats.iter_mut().flatten() {
            p.apply(f, &mut rng);
        }
        Ok(())
    }

    /// With `on`, each frame done on the GPU is also done on the CPU, and the two compared (the answer's "gpu").
    pub fn gpu_check(&mut self, on: bool) {
        self.gpu.check = on;
    }

    /// The next queued frame's job for the GPU (gpusift.rs), or None when none is queued. Frames with an empty mask
    /// get no features and no job.
    pub fn gpu_next(&mut self) -> Result<Option<Vec<u8>>, String> {
        if self.gpu.out.is_some() {
            return Err("a frame is out on the GPU: give its records first".into());
        }
        while !self.pending.is_empty() {
            let t0 = now_ms();
            let (i, png, outline) = self.pending.remove(0);
            let (gray, mask) = frame_pictures(&png, &outline).map_err(|e| format!("{}: {e}", self.man.frames[i].name))?;
            match gpusift::job(&gray, Some(&mask), &self.sift) {
                None => {
                    self.feats[i] = Some(Features::default());
                    self.features_ms += now_ms() - t0;
                }
                Some((origin, job)) => {
                    self.gpu.out = Some(GpuFrame { i, gray, mask, origin, t0 });
                    return Ok(Some(job));
                }
            }
        }
        Ok(None)
    }

    /// The GPU's records for the frame out (empty: the GPU could not take it, so the CPU does it). -> the frame.
    pub fn gpu_done(&mut self, recs: &[u8]) -> Result<usize, String> {
        let f = self.gpu.out.take().ok_or("no frame is out on the GPU")?;
        let feats = if recs.is_empty() {
            self.gpu.fallback += 1;
            sift::sift(&f.gray, Some(&f.mask), &self.sift)
        } else {
            gpusift::finish(recs, Some(&f.mask), f.origin, &self.sift).map_err(|e| format!("{}: {e}", self.man.frames[f.i].name))?
        };
        self.gpu.frames += 1;
        self.features_ms += now_ms() - f.t0;
        if self.gpu.check && !recs.is_empty() {
            let t = now_ms();
            let cpu = sift::sift(&f.gray, Some(&f.mask), &self.sift);
            self.gpu.parity.add(&cpu, &feats);
            self.gpu.check_ms += now_ms() - t;
        }
        self.feats[f.i] = Some(feats);
        Ok(f.i)
    }

    /// match, re-solve and lay onto the world -> the answer (every frame must have been added; the session is spent)
    pub fn solve(&mut self) -> Result<Value, String> {
        if self.gpu.out.is_some() {
            return Err("a frame is out on the GPU: give its records first".into());
        }
        self.flush()?;
        if let Some(i) = self.feats.iter().position(|f| f.is_none()) {
            return Err(format!("{}: no picture added", self.man.frames[i].name));
        }
        let feats: Vec<Features> = std::mem::take(&mut self.feats).into_iter().map(Option::unwrap).collect();
        let man = &self.man;
        let t1 = now_ms();
        let names: Vec<String> = man.frames.iter().map(|f| f.name.clone()).collect();
        let world: Vec<Option<Cam>> = man.frames.iter().map(|f| match (f.pose, f.k) {
            (Some(p), Some(k)) => Some(Cam::from_pose(&p, &k)),
            _ => None,
        }).collect();
        let keep: Vec<Option<f64>> = man.frames.iter().map(|f| f.keep).collect();
        let pairs = matching::neighbour_pairs(&names, &world.iter().map(|c| c.map(|c| c.c)).collect::<Vec<_>>(), man.target, man.pair_deg);
        let matches = pipeline::match_pairs(&feats, &pairs, &MatchOptions::default(), &TwoViewOptions::default());
        let t2 = now_ms();
        let opt = SolveOptions { target: man.target, held: man.held, ..Default::default() };
        let solve = pipeline::solve_warm(&names, &feats, &world, &matches, &keep, &opt);
        let views: Vec<usize> = man.views.iter().filter_map(|v| names.iter().position(|n| n == v)).collect();
        let laid = pipeline::laid(&solve.cams, &world, &views, &opt);
        let t3 = now_ms();
        let mut cams = serde_json::Map::new();
        if let Some((out, _)) = &laid {
            for (i, c) in out.iter().enumerate() {
                if let Some(c) = c {
                    cams.insert(names[i].clone(), cam_json(c));
                }
            }
        }
        let r3 = |x: f64| (x * 1e3).round() / 1e3;
        let fm = self.features_ms;
        let g = &self.gpu;
        let gpu = (g.frames > 0).then(|| {
            json!({"frames": g.frames, "fallback": g.fallback, "parity": g.check.then_some(&g.parity), "check_ms": r3(g.check_ms)})
        });
        Ok(json!({
            "gpu": gpu,
            "features": names.iter().zip(&feats).map(|(n, f)| (n.clone(), json!(f.len()))).collect::<serde_json::Map<_, _>>(),
            "pairs": pairs.len(),
            "verified_pairs": matches.len(),
            "matches": matches.iter().map(|m| m.1.len()).sum::<usize>(),
            "stats": solve.stats,
            "laid": laid.as_ref().map(|l| &l.1),
            "cams": cams,
            "ms": {"features": r3(fm), "match": r3(t2 - t1), "solve": r3(t3 - t2), "total": r3(fm + t3 - t1)},
        }))
    }
}
