//! Cameras and framing (car_weave `sphere_view`, `keep_inside`, `climb_margin`, `edge_of`, and run_clip's guide slots
//! with the climb ask). Every number comes from `Config` (`frame`, `framing`, `shell`).

use super::config::Config;
use super::{np_median, unit, V3};

pub type Pose = [[f64; 4]; 4];
pub type Lens = [[f64; 3]; 3];

/// Camera-to-world looking from pos at target, x right, y down, z forward (car_geom `look_at`).
pub fn look_at(pos: V3, target: V3, up: V3) -> Pose {
    let f = unit(target - pos);
    let mut r = f.cross(up);
    if r.norm() < 1e-6 {
        r = V3::new(1.0, 0.0, 0.0);
    }
    let r = unit(r);
    let d = f.cross(r);
    [[r.x, d.x, f.x, pos.x], [r.y, d.y, f.y, pos.y], [r.z, d.z, f.z, pos.z], [0.0, 0.0, 0.0, 1.0]]
}

pub fn position(p: &Pose) -> V3 {
    V3::new(p[0][3], p[1][3], p[2][3])
}

/// World point into a camera's frame (x right, y down, z forward).
pub fn to_camera(p: &Pose, x: V3) -> V3 {
    let d = x - position(p);
    V3::new(p[0][0] * d.x + p[1][0] * d.y + p[2][0] * d.z, p[0][1] * d.x + p[1][1] * d.y + p[2][1] * d.z, p[0][2] * d.x + p[1][2] * d.y + p[2][2] * d.z)
}

/// The lens per metre of distance that draws the object as large as the root picture does (car_weave FREE_LENS).
pub fn lens_per_m(hero_pose: &Pose, hero_k: &Lens, target_y: f64) -> f64 {
    hero_k[0][0] / (position(hero_pose) - V3::new(0.0, target_y, 0.0)).norm()
}

/// A planned camera in direction d from the middle (no shape: the object as large as in the root picture, its middle
/// in the middle). `aim`: the point it looks at where that is not the shell's middle.
pub fn sphere_view(cfg: &Config, d: V3, target: V3, dist: Option<f64>, aim: Option<V3>, lens_per_m: f64) -> (Pose, Lens) {
    let r = dist.unwrap_or(cfg.shell.radius);
    let pose = look_at(target + d * r, aim.unwrap_or(target), V3::new(0.0, 1.0, 0.0));
    let far = match aim {
        None => r,
        Some(a) => (position(&pose) - a).norm(),
    };
    let f = lens_per_m * far;
    let (w, h) = (cfg.frame.width as f64, cfg.frame.height as f64);
    (pose, [[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]])
}

/// numpy's percentile (linear).
pub fn percentile(xs: &[f64], q: f64) -> f64 {
    let mut v = xs.to_vec();
    v.sort_by(f64::total_cmp);
    if v.is_empty() {
        return f64::NAN;
    }
    let p = q / 100.0 * (v.len() - 1) as f64;
    let (i, t) = (p.floor() as usize, p - p.floor());
    if i + 1 >= v.len() {
        v[v.len() - 1]
    } else {
        v[i] + t * (v[i + 1] - v[i])
    }
}

/// What keep_inside did: the lens's shrink and the principal point's shift (px).
#[derive(Clone, Debug, PartialEq)]
pub struct Kept {
    pub shrink: f64,
    pub shift_px: (f64, f64),
}

/// The lens and principal point that put the box round every point of `sets` (of each its 0.1 to 99.9 percentiles,
/// so stray points do not count; `whole` with all its points) in the middle of the frame with `framing.margin` free
/// on every side (the lens only ever shortened); top, bottom: px of margin more there.
pub fn keep_inside(cfg: &Config, pose: &Pose, k: &Lens, sets: &[&[V3]], whole: Option<&[V3]>, top: f64, bottom: f64) -> (Lens, Kept) {
    let (w, h, m) = (cfg.frame.width as f64, cfg.frame.height as f64, cfg.framing.margin);
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    let all: Vec<(&[V3], f64)> = sets.iter().map(|s| (*s, 0.1)).chain(whole.map(|s| (s, 0.0))).collect();
    for (pts, p) in all {
        let q: Vec<V3> = pts.iter().map(|&x| to_camera(pose, x)).filter(|q| q.z > 0.1).collect();
        for (a, get) in [(0usize, (|q: &V3| q.x / q.z) as fn(&V3) -> f64), (1, |q: &V3| q.y / q.z)] {
            let ab: Vec<f64> = q.iter().map(get).collect();
            lo[a] = lo[a].min(percentile(&ab, p));
            hi[a] = hi[a].max(percentile(&ab, 100.0 - p));
        }
    }
    let s = 1f64.min(w * (1.0 - 2.0 * m) / (k[0][0] * (hi[0] - lo[0]))).min((h * (1.0 - 2.0 * m) - top - bottom) / (k[1][1] * (hi[1] - lo[1])));
    let (f, g) = (k[0][0] * s, k[1][1] * s);
    let k2 = [[f, 0.0, w / 2.0 - f * (lo[0] + hi[0]) / 2.0], [0.0, g, h / 2.0 + (top - bottom) / 2.0 - g * (lo[1] + hi[1]) / 2.0], [0.0, 0.0, 1.0]];
    let kept = Kept { shrink: s, shift_px: (k2[0][2] - k[0][2], k2[1][2] - k[1][2]) };
    (k2, kept)
}

/// The px of margin more at the top and the bottom for a camera at pose aimed at `aim` whose given pictures' cameras
/// are `poses`: `framing.margin_up` of the frame's height for each unit of sine it stands above the highest of them
/// (below the lowest). (0, 0) where margin_up is off.
pub fn climb_margin(cfg: &Config, pose: &Pose, aim: V3, poses: &[Pose]) -> (f64, f64) {
    let Some(k) = cfg.framing.margin_up else { return (0.0, 0.0) };
    if poses.is_empty() {
        return (0.0, 0.0);
    }
    let h = cfg.frame.height as f64;
    let up = |p: &Pose| {
        let d = position(p) - aim;
        d.y / d.norm()
    };
    let e = up(pose);
    let es: Vec<f64> = poses.iter().map(up).collect();
    let hi = es.iter().copied().fold(f64::MIN, f64::max);
    let lo = es.iter().copied().fold(f64::MAX, f64::min);
    (k * h * 0f64.max(e - hi), k * h * 0f64.max(lo - e))
}

/// The object's box in a frame: its middle (% of the width / height from the frame's middle) and its least distance
/// from an edge (px).
#[derive(Clone, Debug, PartialEq)]
pub struct Edge {
    pub c: Option<f64>,
    pub cy: Option<f64>,
    pub margin: i64,
}

pub fn edge_of(mask: &[bool], w: usize, h: usize) -> Edge {
    let (mut c0, mut c1, mut r0, mut r1) = (usize::MAX, 0, usize::MAX, 0);
    for y in 0..h {
        for x in 0..w {
            if mask[y * w + x] {
                c0 = c0.min(x);
                c1 = c1.max(x);
                r0 = r0.min(y);
                r1 = r1.max(y);
            }
        }
    }
    if c0 == usize::MAX {
        return Edge { c: None, cy: None, margin: 0 };
    }
    let (wf, hf) = (w as f64, h as f64);
    Edge {
        c: Some(100.0 * ((c0 + c1 + 1) as f64 / 2.0 - wf / 2.0) / wf),
        cy: Some(100.0 * ((r0 + r1 + 1) as f64 / 2.0 - hf / 2.0) / hf),
        margin: [c0, w - 1 - c1, r0, h - 1 - r1].into_iter().min().unwrap() as i64,
    }
}

/// Whether a made frame's object comes too near an edge (`framing.edge` of the frame's height; 0: never).
pub fn too_near_edge(cfg: &Config, e: &Edge) -> bool {
    let px = cfg.framing.edge * cfg.frame.height as f64;
    px > 0.0 && (e.margin as f64) < px.round()
}

/// One frame of a clip: a given picture (view index) or a place to draw a guide from (shell coordinates, the middle
/// at the origin).
#[derive(Clone, Debug, PartialEq)]
pub enum Slot {
    Given(usize),
    At(V3),
}

/// What the climb ask did to a clip's guides.
#[derive(Clone, Debug, PartialEq)]
pub struct Climbed {
    pub k: f64,
    pub from: usize,
    pub from_deg: f64,
    pub to_deg: f64,
    pub guides_to_deg: f64,
}

fn up_of(x: V3) -> f64 {
    (x.y / x.norm()).asin().to_degrees()
}

/// Every frame of a clip: the given views, and in between `frame.between` places on the straight line from one view
/// to the next. `at`: where each frame's camera stands (a given view where its camera was placed, a view to make where
/// the shell carries its node). Then the climb ask: a clip that holds one picture asks its guides beyond it
/// `framing.climb_ask` times as far up or down from it (capped at ±`framing.climb_cap`), where the climb is more than
/// `framing.climb_min` degrees (the video model climbs short of its guides from one picture; between two held pictures
/// at different heights it follows them).
pub fn slots(cfg: &Config, frames: &[(usize, bool)], at: &dyn Fn(usize, bool) -> V3) -> (Vec<Slot>, Option<Climbed>) {
    let step = cfg.frame.between + 1;
    let mut out = Vec::new();
    for (n, &(v, g)) in frames.iter().enumerate() {
        if n > 0 {
            let (a, b) = (at(frames[n - 1].0, frames[n - 1].1), at(v, g));
            for k in 1..step {
                let t = k as f64 / step as f64;
                out.push(Slot::At(a * (1.0 - t) + b * t));
            }
        }
        out.push(if g { Slot::Given(v) } else { Slot::At(at(v, g)) });
    }
    let held: Vec<usize> = frames.iter().enumerate().filter(|f| f.1 .1).map(|f| f.0).collect();
    let fr = &cfg.framing;
    let mut climbed = None;
    if fr.climb_ask != 1.0 && held.len() == 1 && held[0] + 1 < frames.len() {
        let g = held[0];
        let (e0, e1) = (up_of(at(frames[g].0, true)), up_of(at(frames[frames.len() - 1].0, frames[frames.len() - 1].1)));
        if (e1 - e0).abs() > fr.climb_min {
            let cap = fr.climb_cap;
            climbed = Some(Climbed { k: fr.climb_ask, from: frames[g].0, from_deg: e0, to_deg: e1, guides_to_deg: (e0 + fr.climb_ask * (e1 - e0)).clamp(-cap, cap) });
            for s in out.iter_mut().skip(g * step + 1) {
                if let Slot::At(x) = s {
                    let r = x.norm();
                    let e = (e0 + fr.climb_ask * (up_of(*x) - e0)).clamp(-cap, cap).to_radians();
                    let flat = V3::new(x.x, 0.0, x.z) * (1.0 / (x.x.hypot(x.z) + 1e-12));
                    *x = flat * (r * e.cos()) + V3::new(0.0, r * e.sin(), 0.0);
                }
            }
        }
    }
    (out, climbed)
}

/// A clip's frames' object size against what their planned cameras predict: the worst ratio and whether it is off by
/// more than `shell.drop_depth` (car_weave `framing`).
pub fn size_check(cfg: &Config, ratios: &[f64]) -> (f64, bool) {
    let worst = ratios.iter().copied().fold(1.0, |w: f64, r| if (r - 1.0).abs() > (w - 1.0).abs() { r } else { w });
    (worst, (worst - 1.0).abs() > cfg.shell.drop_depth)
}

/// The middle distance of a set (for the shell's scale).
pub fn middle(xs: &[f64]) -> f64 {
    np_median(xs)
}
