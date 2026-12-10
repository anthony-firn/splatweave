//! The views of a made-up subject (one of the objects in `objects`), drawn by a sphere-tracing ray marcher with a
//! key light, a fill light, soft shadows and a ground shadow.
//!
//! Views are made imperfect the way generated views are:
//!   - each view's object is brighter or darker than the next (one gain per view),
//!   - the camera each view was really drawn from is 1 to 2 degrees away from the planned one,
//!   - a mask that takes "everything darker than the backdrop" counts the ground shadow as object.
//! All three are stored separately, so the switches on the page change what the trainer is given without
//! drawing the views again.

use crate::geom::*;
use crate::num::{Rng, F};
pub use crate::objects::{Object, OBJECTS};

pub const BACKDROP: V3 = v3(0.84, 0.85, 0.87);
pub const RADIUS: F = 4.2;
pub const FOV: F = 34.0;
pub const VIEWS: usize = 32;
/// Every eighth view is held out (never trained on), as in the source project.
pub const HOLD_EVERY: usize = 8;
/// "Differs from the backdrop by more than 38 of 255 in some channel": the naive mask's rule.
pub const MASK_STEP: F = 38.0 / 255.0;
/// How dark the object's shadow on the floor is (share of the light it takes), and the contact shadow under it.
const SHADOW: F = 0.19;
const CONTACT: F = 0.35;
const REACH: F = 0.03;

const KEY: V3 = v3(0.138_9, 0.984_8, 0.104_2);
const FILL: V3 = v3(-0.701_05, 0.408_95, -0.584_21);

fn hit_box(obj: Object, ro: V3, rd: V3) -> Option<(F, F)> {
    let (lo3, hi3) = obj.bounds();
    let mut t0: F = -1e30;
    let mut t1: F = 1e30;
    for k in 0..3 {
        let (o, d, lo, hi) = (ro.get(k), rd.get(k), lo3.get(k), hi3.get(k));
        if d.abs() < 1e-12 {
            if o < lo || o > hi {
                return None;
            }
            continue;
        }
        let (a, b) = ((lo - o) / d, (hi - o) / d);
        t0 = t0.max(a.min(b));
        t1 = t1.min(a.max(b));
    }
    if t1 < t0.max(0.0) {
        None
    } else {
        Some((t0, t1))
    }
}

fn march(obj: Object, ro: V3, rd: V3) -> Option<(F, u8)> {
    let (t0, t1) = hit_box(obj, ro, rd)?;
    let mut t = t0.max(0.0);
    for _ in 0..160 {
        let (d, m) = obj.map(ro + rd * t);
        if d < 5e-4 {
            return Some((t, m));
        }
        t += d * 0.9;
        if t > t1 {
            return None;
        }
    }
    None
}

fn normal(obj: Object, p: V3) -> V3 {
    let e = 5e-4;
    let a = obj.map(p + v3(e, -e, -e)).0;
    let b = obj.map(p + v3(-e, -e, e)).0;
    let c = obj.map(p + v3(-e, e, -e)).0;
    let d = obj.map(p + v3(e, e, e)).0;
    v3(a - b - c + d, -a - b + c + d, -a + b - c + d).norm()
}

/// How much of the key light reaches ro (1 all, 0 none), with soft edges.
fn soft_shadow(obj: Object, ro: V3, rd: V3, k: F) -> F {
    let Some((t0, t1)) = hit_box(obj, ro, rd) else { return 1.0 };
    let mut t = t0.max(0.01);
    let mut res: F = 1.0;
    for _ in 0..48 {
        if t > t1 {
            break;
        }
        let h = obj.map(ro + rd * t).0;
        res = res.min(k * h / t);
        if res < 0.002 {
            return 0.0;
        }
        t += h.clamp(0.01, 0.15);
    }
    let r = res.clamp(0.0, 1.0);
    r * r * (3.0 - 2.0 * r)
}

fn shade(obj: Object, p: V3, n: V3, rd: V3, m: u8) -> V3 {
    let (alb, ks, emit) = obj.look(p, n, m);
    if emit {
        return alb;
    }
    let sh = soft_shadow(obj, p + n * 0.004, KEY, 10.0);
    let dk = n.dot(KEY).max(0.0);
    let df = n.dot(FILL).max(0.0);
    let amb = 0.24 + 0.07 * n.y;
    let h = (KEY - rd).norm();
    let sp = n.dot(h).max(0.0).powi(32) * ks * sh * 0.75;
    let l = amb + 0.62 * dk * sh + 0.16 * df;
    v3(alb.x * l + sp, alb.y * l + sp, alb.z * l + sp)
}

/// The floor under the object: the backdrop's colour, darkened by the object's shadow and by its closeness
/// (contact shadow). Seen only from above it; from below there is no floor.
fn ground(obj: Object, ro: V3, rd: V3) -> V3 {
    if ro.y <= 0.0 || rd.y >= 0.0 {
        return BACKDROP;
    }
    let g = ro + rd * (-ro.y / rd.y);
    let s = soft_shadow(obj, g + v3(0.0, 1e-3, 0.0), KEY, 6.0);
    let (lo, hi) = obj.bounds();
    let near = g.x > lo.x - 0.5 && g.x < hi.x + 0.5 && g.z > lo.z - 0.5 && g.z < hi.z + 0.5;
    let mut ao: F = 1.0;
    if near {
        let mut occ = 0.0;
        let mut sca = 1.0;
        for i in 0..5 {
            let hh = 0.02 + REACH * i as F;
            occ += (hh - obj.map(g + v3(0.0, hh, 0.0)).0).max(0.0) * sca;
            sca *= 0.8;
        }
        ao = (1.0 - 1.6 * occ).clamp(0.0, 1.0);
    }
    BACKDROP * ((1.0 - SHADOW * (1.0 - s)) * (1.0 - CONTACT * (1.0 - ao)))
}

struct Sample {
    hit: bool,
    col: V3,
    counted: bool,
}

fn sample(obj: Object, cam: &Camera, px: F, py: F) -> Sample {
    let (ro, rd) = cam.ray(px, py);
    if let Some((t, m)) = march(obj, ro, rd) {
        let p = ro + rd * t;
        let c = shade(obj, p, normal(obj, p), rd, m);
        return Sample { hit: true, col: v3(c.x.clamp(0.0, 1.0), c.y.clamp(0.0, 1.0), c.z.clamp(0.0, 1.0)), counted: true };
    }
    let g = ground(obj, ro, rd);
    let diff = (g.x - BACKDROP.x).abs().max((g.y - BACKDROP.y).abs()).max((g.z - BACKDROP.z).abs());
    Sample { hit: false, col: g, counted: diff > MASK_STEP }
}

/// One view as drawn, kept in parts. Pictures are planar (channel-major: all red, then green, then blue).
#[derive(Clone)]
pub struct ViewImages {
    /// The object's colour times its coverage of each pixel (at gain 1).
    pub obj: Vec<F>,
    /// The share of each pixel covered by the object: the true mask.
    pub cov: Vec<F>,
    /// The floor and backdrop's colour times their share (the ground shadow is in here).
    pub ground: Vec<F>,
    /// The naive mask: the share of each pixel that differs from the backdrop by more than MASK_STEP.
    pub naive: Vec<F>,
}

/// Draw a view: one ray per pixel, then five per pixel wherever a pixel differs from a neighbour.
pub fn render_view(obj: Object, cam: &Camera) -> ViewImages {
    let (w, h) = (cam.w, cam.h);
    let np = w * h;
    let mut first: Vec<Sample> = Vec::with_capacity(np);
    for y in 0..h {
        for x in 0..w {
            first.push(sample(obj, cam, x as F + 0.5, y as F + 0.5));
        }
    }
    let mut out = ViewImages { obj: vec![0.0; 3 * np], cov: vec![0.0; np], ground: vec![0.0; 3 * np], naive: vec![0.0; np] };
    const SUB: [(F, F); 4] = [(0.125, 0.375), (0.375, -0.125), (-0.125, -0.375), (-0.375, 0.125)];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let s = &first[i];
            let mut edge = false;
            for (dx, dy) in [(-1i32, -1i32), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)] {
                let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                    continue;
                }
                let o = &first[ny as usize * w + nx as usize];
                let dc = (o.col.x - s.col.x).abs().max((o.col.y - s.col.y).abs()).max((o.col.z - s.col.z).abs());
                if o.hit != s.hit || o.counted != s.counted || dc > 0.1 {
                    edge = true;
                    break;
                }
            }
            let mut acc = |smp: &Sample, wgt: F| {
                if smp.hit {
                    out.obj[i] += smp.col.x * wgt;
                    out.obj[np + i] += smp.col.y * wgt;
                    out.obj[2 * np + i] += smp.col.z * wgt;
                    out.cov[i] += wgt;
                } else {
                    out.ground[i] += smp.col.x * wgt;
                    out.ground[np + i] += smp.col.y * wgt;
                    out.ground[2 * np + i] += smp.col.z * wgt;
                }
                if smp.counted {
                    out.naive[i] += wgt;
                }
            };
            if edge {
                acc(s, 0.2);
                for (ox, oy) in SUB {
                    let t = sample(obj, cam, x as F + 0.5 + ox, y as F + 0.5 + oy);
                    acc(&t, 0.2);
                }
            } else {
                acc(s, 1.0);
            }
        }
    }
    out
}

/// A view as planned and as it really is.
#[derive(Clone, Debug)]
pub struct ViewPlan {
    pub planned: Camera,
    pub truth: Camera,
    /// The object's brightness in this view (1 = the middle exposure).
    pub gain: F,
    pub held: bool,
}

/// The views: cameras over the sphere from 15 degrees below the horizon to 70 above, spread by the golden
/// angle; each really drawn from a camera that stands 0.5 to 1.5 degrees away round the middle and is
/// aimed 1 to 2 degrees off, each view with its own exposure. Camera errors and exposures average out over the
/// trained views, so that "the middle" of them is the truth.
pub fn plan_views(seed: u64, res: usize, centre: V3) -> Vec<ViewPlan> {
    let mut rng = Rng::new(seed.wrapping_mul(0x2545_F491_4F6C_DD1D).wrapping_add(11));
    let az0 = rng.uniform() * std::f64::consts::TAU as F;
    let golden = std::f64::consts::PI as F * (3.0 - (5.0 as F).sqrt());
    let (s_lo, s_hi) = ((-15.0 as F).to_radians().sin(), (70.0 as F).to_radians().sin());
    let mut eyes = Vec::new();
    for k in 0..VIEWS {
        let s = s_lo + (s_hi - s_lo) * (k as F + 0.5) / VIEWS as F;
        let el = s.asin();
        let az = az0 + k as F * golden;
        eyes.push(centre + v3(el.cos() * az.cos(), el.sin(), el.cos() * az.sin()) * RADIUS);
    }
    let held: Vec<bool> = (0..VIEWS).map(|k| k % HOLD_EVERY == 0).collect();
    let mut turns = Vec::new();
    let mut aims = Vec::new();
    let mut logs = Vec::new();
    for eye in &eyes {
        let d = (*eye - centre).norm();
        let a = v3(rng.normal(), rng.normal(), rng.normal());
        let axis = (a - d * a.dot(d)).norm();
        turns.push(axis * rng.range(0.5, 1.5).to_radians());
        let b = v3(rng.normal(), rng.normal(), rng.normal());
        let off = (b - d * b.dot(d)).norm();
        aims.push(off * rng.range(1.0, 2.0).to_radians());
        logs.push(rng.range(-0.25, 0.25));
    }
    let trained = held.iter().filter(|h| !**h).count() as F;
    let mean = |xs: &Vec<V3>| xs.iter().zip(&held).filter(|(_, h)| !**h).fold(v3(0.0, 0.0, 0.0), |a, (x, _)| a + *x) * (1.0 / trained);
    let (mt, ma) = (mean(&turns), mean(&aims));
    let ml = logs.iter().zip(&held).filter(|(_, h)| !**h).map(|(x, _)| *x).sum::<F>() / trained;
    let mut plans: Vec<ViewPlan> = (0..VIEWS)
        .map(|k| {
            let planned = Camera::look_at(eyes[k], centre, FOV, res, res);
            // The true camera: the planned one carried around the object's middle (turn), then turned on the
            // spot (aim). Both are rotations of the whole camera, so its error is at most their sum.
            let q = rodrigues(turns[k] - mt);
            let eye = centre + mv(&q, eyes[k] - centre);
            let r = mm(&mm(&planned.r, &tr(&q)), &tr(&rodrigues(aims[k] - ma)));
            let truth = Camera { r, t: V3::default() - mv(&r, eye), ..planned };
            ViewPlan { planned, truth, gain: (logs[k] - ml).exp(), held: held[k] }
        })
        .collect();
    // The trainer can only line cameras up relative to each other: it holds the middle of its corrections at
    // nothing. So that the truth is what it can reach, the middle of the true cameras' errors, measured the
    // same way, is taken out here as well (a common motion of all the cameras, which changes no view).
    for _ in 0..3 {
        let (w, t) = mean_motion(plans.iter().filter(|p| !p.held).map(|p| (&p.planned, &p.truth)));
        for p in plans.iter_mut() {
            p.truth = undo_motion(&p.truth, w, t);
        }
    }
    plans
}

/// The middle of the motions taking each given camera to its camera now, as motions of the world
/// (rotation vector, shift).
pub fn mean_motion<'a>(pairs: impl Iterator<Item = (&'a Camera, &'a Camera)>) -> (V3, V3) {
    let (mut w, mut t, mut n) = (V3::default(), V3::default(), 0.0);
    for (given, now) in pairs {
        w += rot_log(&mm(&tr(&given.r), &now.r));
        t += mtv(&given.r, now.t - given.t);
        n += 1.0;
    }
    (w * (1.0 / n), t * (1.0 / n))
}

/// The camera with a motion of the world (rotation vector w, shift t) taken back out.
pub fn undo_motion(c: &Camera, w: V3, t: V3) -> Camera {
    let r = mm(&c.r, &tr(&rodrigues(w)));
    Camera { r, t: c.t - mv(&r, t), ..*c }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn views_are_imperfect_by_the_stated_amounts() {
        let centre = Object::Robot.centre();
        let plans = plan_views(1, 32, centre);
        assert_eq!(plans.len(), VIEWS);
        assert_eq!(plans.iter().filter(|p| p.held).count(), VIEWS / HOLD_EVERY);
        for p in &plans {
            let off = p.planned.angle_to(&p.truth);
            assert!(off > 0.2 && off < 3.5, "camera off by {off} degrees");
            assert!(p.gain > 0.7 && p.gain < 1.4);
            // the object's middle stays near the picture's middle
            let (u, v, _) = p.truth.project(centre);
            assert!((u - 16.0).abs() < 3.0 && (v - 16.0).abs() < 3.0);
        }
    }

    #[test]
    fn a_view_shows_each_object_and_its_shadow() {
        for obj in OBJECTS {
        let centre = obj.centre();
        let plans = plan_views(3, 48, centre);
        // a view from above the horizon
        let p = plans.iter().find(|p| p.truth.center().y > centre.y + 1.5).unwrap();
        let v = render_view(obj, &p.truth);
        let np = 48 * 48;
        let area: F = v.cov.iter().sum();
        let naive: F = v.naive.iter().sum();
        assert!(area > 0.08 * np as F && area < 0.7 * np as F, "{obj:?} covers {area}");
        assert!(naive > area * 1.01, "{obj:?}: the shadow adds to the naive mask: {naive} vs {area}");
        for i in 0..np {
            assert!(v.naive[i] + 1e-5 >= v.cov[i]);
            // obj + ground is a picture in 0..1
            for c in 0..3 {
                let x = v.obj[c * np + i] + v.ground[c * np + i];
                assert!((-1e-5..=1.0 + 1e-5).contains(&x));
            }
        }
        }
    }
}
