//! The CPU's half of the WebGPU SIFT (web/gpusift.js): a frame's job for the GPU (its box of the picture and the
//! pyramid's blur kernels) and the GPU's described keypoints made into features exactly as the CPU SIFT makes its own
//! (`sift::emit`, `sift::keep_largest`), plus the parity of two feature sets for the test.
//!
//! Job, little-endian 32-bit words: JOB_VERSION, x0, y0, w, h (the box), first octave (i32), octaves, levels S,
//! orientations kept, peak threshold (f32), edge threshold (f32), sigma0 (f32), first blur (1: kernel 0 is it),
//! kernels, word of the weights, weights' count, word of the picture, word of the mask (0: none); from word 32,
//! each kernel's (offset in the weights, length); then the weights, then the box's grey values (w x h, f32), then the
//! mask over the box widened by a pixel (w x h bytes, 0 or 1, padded to a word). Kernel 1 + s steps Gaussian level s
//! to s + 1, s = 0 .. S + 1. The GPU describes only keypoints on that widened mask; `finish` then applies the exact
//! test, so the GPU's rounding cannot drop a keypoint the CPU would keep.
//!
//! Records from the GPU: their count (u32), then REC_WORDS words each: octave (from the first), level s, the
//! detection's y and x, the orientation's rank, valid (0: no descriptor), x, y, sigma, angle (f32, octave units),
//! then the descriptor (128 f32, normalised and clipped as the CPU's).

use crate::image::{Gray, Mask};
use crate::math::powf;
use crate::sift::{self, Features, Raw, SiftOptions};

pub const JOB_VERSION: u32 = 1;
pub const REC_WORDS: usize = 10 + 128;

/// The job for one picture, or None when its mask is empty (no features).
pub fn job(img: &Gray, mask: Option<&Mask>, opt: &SiftOptions) -> Option<((usize, usize), Vec<u8>)> {
    let bx = sift::work_box(img, mask, opt)?;
    let (w, h) = (bx.2 - bx.0, bx.3 - bx.1);
    let (first, steps) = sift::sigmas(opt);
    let mut kernels: Vec<Vec<f32>> = Vec::new();
    kernels.push(first.map(sift::gauss_kernel).unwrap_or_else(|| vec![1.0]));
    kernels.extend(steps.iter().map(|&sg| sift::gauss_kernel(sg)));
    let nk = kernels.len();
    let weights_at = 32 + 2 * nk;
    let nweights: usize = kernels.iter().map(|k| k.len()).sum();
    let picture_at = weights_at + nweights;
    let mask_at = if mask.is_some() { picture_at + w * h } else { 0 };
    let mut words: Vec<u32> = vec![0; picture_at];
    let head = [
        JOB_VERSION,
        bx.0 as u32,
        bx.1 as u32,
        w as u32,
        h as u32,
        opt.first_octave as u32,
        opt.num_octaves as u32,
        opt.levels as u32,
        opt.max_orientations as u32,
        opt.peak.to_bits(),
        opt.edge.to_bits(),
        sift::SIGMA0.to_bits(),
        first.is_some() as u32,
        nk as u32,
        weights_at as u32,
        nweights as u32,
        picture_at as u32,
        mask_at as u32,
    ];
    words[..head.len()].copy_from_slice(&head);
    let mut off = 0;
    for (j, k) in kernels.iter().enumerate() {
        words[32 + 2 * j] = off as u32;
        words[33 + 2 * j] = k.len() as u32;
        for (i, v) in k.iter().enumerate() {
            words[weights_at + off + i] = v.to_bits();
        }
        off += k.len();
    }
    let mut out = Vec::with_capacity(4 * (picture_at + w * h));
    for v in &words {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for v in sift::work_image(img, bx) {
        out.extend_from_slice(&v.to_le_bytes());
    }
    if let Some(m) = mask {
        let near = |x: usize, y: usize| {
            (y.saturating_sub(1)..(y + 2).min(m.h)).any(|yy| (x.saturating_sub(1)..(x + 2).min(m.w)).any(|xx| m.at(xx, yy)))
        };
        for y in bx.1..bx.3 {
            for x in bx.0..bx.2 {
                out.push(near(x, y) as u8);
            }
        }
        out.resize(out.len().div_ceil(4) * 4, 0);
    }
    Some(((bx.0, bx.1), out))
}

/// The CPU's own records for a picture, in the GPU's format and the CPU's order (for tests: `finish` of them, in any
/// order, must give `sift::sift` exactly).
pub fn cpu_records(img: &Gray, mask: Option<&Mask>, opt: &SiftOptions) -> Option<((usize, usize), Vec<u8>)> {
    let bx = sift::work_box(img, mask, opt)?;
    let mut words: Vec<u32> = vec![0];
    sift::described(img, bx, opt, &mut |e| {
        words.extend_from_slice(&[e.oct, e.s, e.k.at.0, e.k.at.1, e.rank, e.ok as u32]);
        words.extend_from_slice(&[e.k.x.to_bits(), e.k.y.to_bits(), e.k.sigma.to_bits(), e.th.to_bits()]);
        words.extend(e.d.iter().map(|v| v.to_bits()));
    });
    words[0] = ((words.len() - 1) / REC_WORDS) as u32;
    Some(((bx.0, bx.1), words.iter().flat_map(|w| w.to_le_bytes()).collect()))
}

/// The GPU's records made into features, as the CPU SIFT makes them: in the CPU's order (octave, level, the
/// detection's row and column, the orientation's rank), only inside the mask, as RootSIFT bytes, at most
/// `opt.max_features`.
pub fn finish(recs: &[u8], mask: Option<&Mask>, origin: (usize, usize), opt: &SiftOptions) -> Result<Features, String> {
    if recs.len() < 4 {
        return Err("gpu records: too short".into());
    }
    let n = u32::from_le_bytes(recs[0..4].try_into().unwrap()) as usize;
    if recs.len() != 4 + 4 * REC_WORDS * n {
        return Err(format!("gpu records: {} bytes for {n} records", recs.len()));
    }
    let word = |r: usize, i: usize| {
        let o = 4 + 4 * (r * REC_WORDS + i);
        u32::from_le_bytes(recs[o..o + 4].try_into().unwrap())
    };
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&r| (word(r, 0), word(r, 1), word(r, 2), word(r, 3), word(r, 4)));
    let mut out = Features::default();
    for r in order {
        if word(r, 5) == 0 {
            continue;
        }
        let f = |i: usize| f32::from_bits(word(r, i));
        let o = opt.first_octave + word(r, 0) as i32;
        let xper = powf(2.0, o as f32);
        let k = Raw { x: f(6), y: f(7), sigma: f(8), at: (word(r, 2), word(r, 3)) };
        let mut d = [0f32; 128];
        for (i, v) in d.iter_mut().enumerate() {
            *v = f(10 + i);
        }
        sift::emit(&mut out, mask, origin.0, origin.1, xper, &k, f(9), &d);
    }
    Ok(sift::keep_largest(out, opt.max_features))
}

/// How closely two feature sets of the same pictures agree (the CPU's and the GPU's). Keypoints pair up one to one
/// when x and y are within `TOL_PX`, the scales within `TOL_SCALE` (relative) and the angles within `TOL_ANGLE`.
#[derive(Clone, Debug, Default)]
pub struct Parity {
    pub frames: usize,
    pub cpu: usize,
    pub gpu: usize,
    pub paired: usize,
    pub same_order: usize,
    pub max_px: f64,
    pub max_scale: f64,
    pub max_angle: f64,
    pub bytes: usize,
    pub bytes_equal: usize,
    pub max_byte: u32,
    pub abs_byte_sum: u64,
    pub descriptors_equal: usize,
}

pub const TOL_PX: f32 = 0.01;
pub const TOL_SCALE: f32 = 1e-3;
pub const TOL_ANGLE: f32 = 1e-3;

crate::serialize_fields!(Parity { frames, cpu, gpu, paired, same_order, max_px, max_scale, max_angle, bytes, bytes_equal, max_byte, abs_byte_sum, descriptors_equal });

impl Parity {
    pub fn add(&mut self, cpu: &Features, gpu: &Features) {
        self.frames += 1;
        self.cpu += cpu.len();
        self.gpu += gpu.len();
        let tau = 2.0 * std::f32::consts::PI;
        let close = |a: &sift::Keypoint, b: &sift::Keypoint| {
            let da = (a.angle - b.angle).abs();
            (a.x - b.x).abs() <= TOL_PX
                && (a.y - b.y).abs() <= TOL_PX
                && (a.scale - b.scale).abs() <= TOL_SCALE * a.scale
                && da.min(tau - da) <= TOL_ANGLE
        };
        let mut used = vec![false; gpu.len()];
        let mut j0 = 0;
        for (i, a) in cpu.kp.iter().enumerate() {
            // the same order is expected: look at the next unused one first, then everywhere
            let j = if j0 < gpu.len() && !used[j0] && close(a, &gpu.kp[j0]) {
                Some(j0)
            } else {
                let mut best: Option<(usize, f32)> = None;
                for (j, b) in gpu.kp.iter().enumerate() {
                    if !used[j] && close(a, b) {
                        let d = (a.x - b.x).abs() + (a.y - b.y).abs();
                        if best.map_or(true, |(_, bd)| d < bd) {
                            best = Some((j, d));
                        }
                    }
                }
                best.map(|b| b.0)
            };
            let Some(j) = j else { continue };
            used[j] = true;
            j0 = j + 1;
            let b = &gpu.kp[j];
            self.paired += 1;
            self.same_order += (i == j) as usize;
            let da = (a.angle - b.angle).abs();
            self.max_px = self.max_px.max((a.x - b.x).abs().max((a.y - b.y).abs()) as f64);
            self.max_scale = self.max_scale.max(((a.scale - b.scale).abs() / a.scale) as f64);
            self.max_angle = self.max_angle.max(da.min(tau - da) as f64);
            let (da, db) = (cpu.d(i), gpu.d(j));
            let mut equal = true;
            for (x, y) in da.iter().zip(db) {
                let d = (*x as i32 - *y as i32).unsigned_abs();
                self.bytes += 1;
                self.bytes_equal += (d == 0) as usize;
                self.max_byte = self.max_byte.max(d);
                self.abs_byte_sum += d as u64;
                equal &= d == 0;
            }
            self.descriptors_equal += equal as usize;
        }
    }
}
