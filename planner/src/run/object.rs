//! The stub video model's object: a few ellipsoids round the shell's middle, lopsided so every side looks different,
//! drawn by casting a ray through each pixel. web/run/gpu.js draws the same object with the same rays and the same
//! noise in WGSL (f32), so a page can check one against the other.

use crate::lattice::frame::{Lens, Pose};
use crate::lattice::V3;

/// An ellipsoid: middle, radii, colour (0..1).
#[derive(Clone, Copy, Debug)]
pub struct Blob {
    pub c: V3,
    pub r: V3,
    pub rgb: [f64; 3],
}

/// The background the object stands on (as the root picture's cut-out canvas: 205, 205, 207).
pub const BACK: [f64; 3] = [205.0 / 255.0, 205.0 / 255.0, 207.0 / 255.0];

/// The object, its middle at height `y` (the shell's middle).
pub fn object(y: f64) -> Vec<Blob> {
    vec![
        Blob { c: V3::new(0.0, y, 0.0), r: V3::new(2.1, 0.62, 0.95), rgb: [0.74, 0.16, 0.12] },
        Blob { c: V3::new(-0.25, y + 0.55, 0.0), r: V3::new(1.05, 0.45, 0.78), rgb: [0.18, 0.28, 0.62] },
        Blob { c: V3::new(-1.85, y + 0.6, 0.0), r: V3::new(0.28, 0.5, 0.09), rgb: [0.12, 0.48, 0.2] },
        Blob { c: V3::new(1.55, y - 0.15, 0.62), r: V3::new(0.32, 0.32, 0.22), rgb: [0.85, 0.7, 0.15] },
    ]
}

/// The nearest hit of the ray o + t d: (t, normal, colour).
pub fn trace(obj: &[Blob], o: V3, d: V3) -> Option<(f64, V3, [f64; 3])> {
    let mut best: Option<(f64, V3, [f64; 3])> = None;
    for b in obj {
        let inv = V3::new(1.0 / b.r.x, 1.0 / b.r.y, 1.0 / b.r.z);
        let oc = o - b.c;
        let (oo, dd) = (V3::new(oc.x * inv.x, oc.y * inv.y, oc.z * inv.z), V3::new(d.x * inv.x, d.y * inv.y, d.z * inv.z));
        let (a, bb, c) = (dd.dot(dd), oo.dot(dd), oo.dot(oo) - 1.0);
        let disc = bb * bb - a * c;
        if disc < 0.0 {
            continue;
        }
        let t = (-bb - disc.sqrt()) / a;
        if t > 1e-3 && best.as_ref().is_none_or(|x| t < x.0) {
            let p = o + d * t - b.c;
            let n = V3::new(p.x * inv.x * inv.x, p.y * inv.y * inv.y, p.z * inv.z * inv.z).unit();
            best = Some((t, n, b.rgb));
        }
    }
    best
}

/// The ray through pixel (x, y) of a camera (camera-to-world pose, x right, y down, z forward).
pub fn ray(pose: &Pose, k: &Lens, x: usize, y: usize) -> (V3, V3) {
    let c = V3::new((x as f64 + 0.5 - k[0][2]) / k[0][0], (y as f64 + 0.5 - k[1][2]) / k[1][1], 1.0);
    let d = V3::new(pose[0][0] * c.x + pose[0][1] * c.y + pose[0][2], pose[1][0] * c.x + pose[1][1] * c.y + pose[1][2], pose[2][0] * c.x + pose[2][1] * c.y + pose[2][2]);
    (V3::new(pose[0][3], pose[1][3], pose[2][3]), d.unit())
}

/// The noise of pixel i for a seed: uniform in [-1, 1) (PCG hash, as gpu.js computes it in u32).
pub fn noise(seed: u32, i: u32) -> f64 {
    let mut s = i.wrapping_mul(747796405).wrapping_add(seed.wrapping_mul(2891336453)).wrapping_add(2891336453);
    let w = ((s >> ((s >> 28) + 4)) ^ s).wrapping_mul(277803737);
    s = (w >> 22) ^ w;
    (s >> 8) as f64 / (1u32 << 24) as f64 * 2.0 - 1.0
}

const LIGHT: V3 = V3 { x: 0.39, y: 0.82, z: 0.42 };

/// The object drawn from a camera: RGBA bytes, `amp` of noise (0..1) on every channel.
pub fn render(obj: &[Blob], pose: &Pose, k: &Lens, w: usize, h: usize, seed: u32, amp: f64) -> Vec<u8> {
    let l = LIGHT.unit();
    let mut out = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let (o, d) = ray(pose, k, x, y);
            let rgb = match trace(obj, o, d) {
                Some((_, n, c)) => {
                    let s = 0.35 + 0.65 * n.dot(l).max(0.0);
                    [c[0] * s, c[1] * s, c[2] * s]
                }
                None => BACK,
            };
            let i = y * w + x;
            for ch in 0..3 {
                let v = rgb[ch] + amp * noise(seed, (i * 3 + ch) as u32);
                out[i * 4 + ch] = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
            out[i * 4 + 3] = 255;
        }
    }
    out
}

/// Where the object is in a camera's picture, exactly (no noise).
pub fn silhouette(obj: &[Blob], pose: &Pose, k: &Lens, w: usize, h: usize) -> Vec<bool> {
    (0..w * h).map(|i| {
        let (o, d) = ray(pose, k, i % w, i / w);
        trace(obj, o, d).is_some()
    }).collect()
}

/// The object's outline in a drawn picture: pixels far enough from the background colour.
pub fn mask_of(rgba: &[u8]) -> Vec<bool> {
    rgba.chunks(4)
        .map(|p| (0..3).map(|c| (p[c] as f64 / 255.0 - BACK[c]).abs()).sum::<f64>() > 0.3)
        .collect()
}

/// Intersection over union of two masks.
pub fn iou(a: &[bool], b: &[bool]) -> f64 {
    let (mut i, mut u) = (0usize, 0usize);
    for (x, y) in a.iter().zip(b) {
        i += (*x && *y) as usize;
        u += (*x || *y) as usize;
    }
    if u == 0 {
        0.0
    } else {
        i as f64 / u as f64
    }
}

/// The rows a mask covers (top, bottom), if any.
pub fn rows(m: &[bool], w: usize) -> Option<(usize, usize)> {
    let r: Vec<usize> = m.chunks(w).enumerate().filter(|(_, r)| r.iter().any(|&x| x)).map(|(i, _)| i).collect();
    Some((*r.first()?, *r.last()?))
}
