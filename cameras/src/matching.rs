//! Descriptor matching as COLMAP's CPU matcher does it: brute force on the byte descriptors (integer dot products, so
//! every target gives the same answer), the angle of the best under 0.7 rad, best against second best under 0.8, and
//! both ways (cross check). Pairs are neighbours only: frames of one clip, and frames whose directions from the
//! object's middle are within a set angle.

use crate::math::{self, V3};
use crate::sift::Features;

#[derive(Clone, Debug)]
pub struct MatchOptions {
    pub max_ratio: f32,
    pub max_distance: f32,
    pub cross_check: bool,
}

impl Default for MatchOptions {
    fn default() -> Self {
        MatchOptions { max_ratio: 0.8, max_distance: 0.7, cross_check: true }
    }
}

/// Descriptors widened to i16 once per frame, for the dot products.
pub struct Desc16 {
    pub n: usize,
    pub d: Vec<i16>,
}

impl Desc16 {
    pub fn new(f: &Features) -> Self {
        Desc16 { n: f.len(), d: f.desc.iter().map(|&v| v as i16).collect() }
    }
}

#[inline]
fn dot128(a: &[i16], b: &[i16]) -> i32 {
    let mut s = 0i32;
    for k in 0..128 {
        s += a[k] as i32 * b[k] as i32;
    }
    s
}

const NORM: f32 = 1.0 / (512.0 * 512.0);

#[inline]
fn ang(d: i32) -> f32 {
    libm::acosf((d as f32 * NORM).min(1.0))
}

/// Mutual nearest neighbours passing the ratio and distance tests: pairs (index in a, index in b).
pub fn match_pair(a: &Desc16, b: &Desc16, opt: &MatchOptions) -> Vec<(u32, u32)> {
    let (na, nb) = (a.n, b.n);
    if na == 0 || nb == 0 {
        return vec![];
    }
    // best two per row and per column (largest dot = smallest angle)
    let mut rb = vec![(-1i32, 0u32, -1i32); na]; // (best, index, second)
    let mut cb = vec![(-1i32, 0u32, -1i32); nb];
    for i in 0..na {
        let ai = &a.d[i * 128..i * 128 + 128];
        let mut best = (-1i32, 0u32, -1i32);
        for j in 0..nb {
            let s = dot128(ai, &b.d[j * 128..j * 128 + 128]);
            if s > best.0 {
                best.2 = best.0;
                best.0 = s;
                best.1 = j as u32;
            } else if s > best.2 {
                best.2 = s;
            }
            let c = &mut cb[j];
            if s > c.0 {
                c.2 = c.0;
                c.0 = s;
                c.1 = i as u32;
            } else if s > c.2 {
                c.2 = s;
            }
        }
        rb[i] = best;
    }
    let pass = |b: (i32, u32, i32)| -> bool {
        if b.0 < 0 {
            return false;
        }
        let d1 = ang(b.0);
        if d1 > opt.max_distance {
            return false;
        }
        let d2 = if b.2 < 0 { std::f32::consts::FRAC_PI_2 } else { ang(b.2) };
        d1 < opt.max_ratio * d2
    };
    let mut out = Vec::new();
    for i in 0..na {
        let r = rb[i];
        if !pass(r) {
            continue;
        }
        let j = r.1 as usize;
        if opt.cross_check {
            let c = cb[j];
            if c.1 as usize != i || !pass(c) {
                continue;
            }
        }
        out.push((i as u32, j as u32));
    }
    out
}

/// Which clip a frame belongs to, and its place in it: CLIP_fNN; any other name is a clip of its own.
pub fn clip_of(name: &str) -> (&str, Option<u32>) {
    if let Some(p) = name.rfind("_f") {
        let tail = &name[p + 2..];
        if !tail.is_empty() && tail.bytes().all(|c| c.is_ascii_digit()) {
            return (&name[..p], tail.parse().ok());
        }
    }
    (name, None)
}

/// The pairs to match: every two frames of one clip, and every two frames whose directions from `target` are within
/// `max_deg` (cameras: centres). Sorted (i < j), no repeats.
pub fn neighbour_pairs(names: &[String], centres: &[Option<V3>], target: V3, max_deg: f64) -> Vec<(usize, usize)> {
    let n = names.len();
    let dirs: Vec<Option<V3>> = centres.iter().map(|c| c.map(|c| math::unit(math::sub(c, target)))).collect();
    let cosmax = math::cos(max_deg.to_radians());
    let clips: Vec<&str> = names.iter().map(|s| clip_of(s).0).collect();
    let mut out = Vec::new();
    for i in 0..n {
        for j in i + 1..n {
            let same = clips[i] == clips[j] && clip_of(&names[i]).1.is_some();
            let near = match (dirs[i], dirs[j]) {
                (Some(a), Some(b)) => math::dot(a, b) >= cosmax,
                _ => false,
            };
            if same || near {
                out.push((i, j));
            }
        }
    }
    out
}
