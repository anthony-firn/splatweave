//! Stand-ins for the GPU stages, for testing the loop: a video model that draws the procedural object (`object`)
//! from the cameras the clip asks for, with drift (it climbs short of its guides, wanders off the asked direction,
//! draws the object a little larger or smaller, now and then much larger or off to one side) and noise; the geometry
//! judge (edge and size checks on the drawn picture's outline); placement (the camera the picture was drawn from,
//! found again to within a fraction of a degree, its outline overlap measured); and the fit (admission and a
//! held-out score that falls as the admitted views cover the band). Seeded: the same run gives the same events.

use super::object::{self, Blob};
use super::{Planned, RunState};
use crate::geom::Rng;
use crate::json::Json;
use crate::lattice::frame::{self, Lens, Pose, Slot};
use crate::lattice::{deg, V3};

#[derive(Clone, Debug)]
pub struct Stub {
    /// The picture's size (the frame's, scaled down).
    pub w: usize,
    pub h: usize,
    /// Degrees the drawn camera wanders from the asked one (standard deviation).
    pub drift_deg: f64,
    /// Share of its guides' climb the model draws from one held picture.
    pub climb_follow: f64,
    /// The object's size off by this share (standard deviation).
    pub size_jitter: f64,
    /// Share of frames drawn badly: much larger (`bad_scale`) or off to one side (half of them each).
    pub bad_rate: f64,
    pub bad_scale: f64,
    /// Noise on every channel (0..1).
    pub noise: f64,
    /// Degrees placement misses by (standard deviation).
    pub place_deg: f64,
    /// Clip attempts that fail (the device lost, out of memory): (clip index, how many attempts in a row).
    pub fail: Vec<(usize, usize)>,
    /// A held-out score that stops improving (for the plateau test).
    pub flat_score: bool,
}

impl Default for Stub {
    fn default() -> Stub {
        Stub { w: 160, h: 90, drift_deg: 1.5, climb_follow: 0.8, size_jitter: 0.03, bad_rate: 0.05, bad_scale: 1.3, noise: 0.03, place_deg: 0.15, fail: vec![], flat_score: false }
    }
}

/// One frame the model draws: the view, the camera it is drawn from (at the stub's size), the camera it was asked
/// for, and the noise seed.
#[derive(Clone, Debug)]
pub struct Drawn {
    pub view: String,
    pub pose: Pose,
    pub k: Lens,
    pub asked_pose: Pose,
    pub asked_k: Lens,
    pub asked: V3,
    pub seed: u32,
}

fn rotate_about(d: V3, axis: V3, a: f64) -> V3 {
    let k = axis.unit();
    d * a.cos() + k.cross(d) * a.sin() + k * (k.dot(d) * (1.0 - a.cos()))
}

fn up_of(x: V3) -> f64 {
    (x.y / x.norm()).asin().to_degrees()
}

fn scale_k(k: &Lens, s: f64) -> Lens {
    [[k[0][0] * s, 0.0, k[0][2] * s], [0.0, k[1][1] * s, k[1][2] * s], [0.0, 0.0, 1.0]]
}

impl Stub {
    pub fn object(&self, st: &RunState) -> Vec<Blob> {
        object::object(st.s.target_y)
    }

    /// Whether this attempt at the pending clip fails, and why.
    pub fn fails(&self, st: &RunState) -> Option<String> {
        let (_, tries) = self.fail.iter().copied().find(|f| f.0 == st.clips)?;
        (st.attempts < tries).then(|| if st.attempts % 2 == 0 { "device lost".to_string() } else { "out of memory".to_string() })
    }

    /// The cameras the model draws the clip's new frames from.
    pub fn cameras(&self, st: &RunState, p: &Planned) -> Vec<Drawn> {
        let net = &st.net;
        let cfg = &net.cfg;
        let target = V3::new(0.0, net.o.target_y, 0.0);
        let frames: Vec<(usize, bool)> = p.frames.iter().map(|(v, g)| (net.idx(v).unwrap(), *g)).collect();
        let at = |v: usize, g: bool| -> V3 {
            if g && v != net.hero {
                let f = net.fitted(v).and_then(|f| f.get("pose")).map(|p| p.arr()[0].nums()[3]);
                if f.is_some() {
                    let pose = net.fitted(v).unwrap().get("pose").unwrap();
                    let r: Vec<Vec<f64>> = pose.arr().iter().map(|r| r.nums()).collect();
                    return V3::new(r[0][3], r[1][3], r[2][3]) - target;
                }
            }
            if v == net.hero {
                return frame::position(&net.o.views[v].pose) - target;
            }
            net.x[v]
        };
        let (slots, climbed) = frame::slots(cfg, &frames, &at);
        let step = cfg.frame.between + 1;
        let held: Vec<usize> = frames.iter().enumerate().filter(|f| f.1 .1).map(|f| f.0).collect();
        let e0 = held.first().map(|&g| up_of(at(frames[g].0, true)));
        let lens = net.lens();
        let s = self.w as f64 / cfg.frame.width;
        let mut out = Vec::new();
        for (fi, &(v, g)) in frames.iter().enumerate() {
            if g {
                continue;
            }
            let Slot::At(guide) = slots[fi * step] else { continue };
            let mut rng = Rng::new(st.seed.wrapping_mul(1_000_003).wrapping_add(fi as u64 * 7919 + 17));
            // the model climbs short of its guides from one held picture
            let mut dir = guide.unit();
            if let (Some(e0), true) = (e0, held.len() == 1) {
                let e = (e0 + self.climb_follow * (up_of(guide) - e0)).to_radians();
                let flat = V3::new(guide.x, 0.0, guide.z).unit();
                dir = flat * e.cos() + V3::new(0.0, e.sin(), 0.0);
            }
            let axis = dir.cross(V3::new(rng.normal(), rng.normal(), rng.normal())).unit();
            dir = rotate_about(dir, axis, (self.drift_deg * rng.normal()).to_radians()).unit();
            let r = guide.norm() * (1.0 + 0.01 * rng.normal());
            let pose = frame::look_at(target + dir * r, target, V3::new(0.0, 1.0, 0.0));
            let mut size = 1.0 + self.size_jitter * rng.normal();
            let mut shift = 0.0;
            let bad = rng.uniform();
            if bad < self.bad_rate / 2.0 {
                size *= self.bad_scale;
            } else if bad < self.bad_rate {
                shift = 0.3 * cfg.frame.width;
            }
            let f = lens * r * size;
            let k = [[f, 0.0, cfg.frame.width / 2.0 + shift], [0.0, f, cfg.frame.height / 2.0], [0.0, 0.0, 1.0]];
            let asked = net.x[v];
            let (ap, ak) = frame::sphere_view(cfg, asked.unit(), target, Some(asked.norm()), None, lens);
            out.push(Drawn { view: net.name(v).into(), pose, k: scale_k(&k, s), asked_pose: ap, asked_k: scale_k(&ak, s), asked: asked.unit(), seed: (st.seed as u32).wrapping_mul(97).wrapping_add(fi as u32) });
        }
        let _ = climbed;
        out
    }

    /// The CPU's drawing of a frame (the page draws it with WebGPU instead).
    pub fn render(&self, obj: &[Blob], d: &Drawn) -> Vec<u8> {
        object::render(obj, &d.pose, &d.k, self.w, self.h, d.seed, self.noise)
    }

    /// The clip's event from the drawn pictures: the judge's verdict on each new frame and its placed camera.
    pub fn observe(&self, st: &RunState, p: &Planned, drawn: &[Drawn], pictures: &[Vec<u8>]) -> Json {
        let net = &st.net;
        let cfg = &net.cfg;
        let obj = self.object(st);
        let target = V3::new(0.0, net.o.target_y, 0.0);
        let s = self.w as f64 / cfg.frame.width;
        let mut views = Vec::new();
        for (d, rgba) in drawn.iter().zip(pictures) {
            let mask = object::mask_of(rgba);
            let mut rng = Rng::new(d.seed as u64 ^ 0x5eed);
            let mut verdict = ("keep", String::new());
            let e = frame::edge_of(&mask, self.w, self.h);
            let want = object::rows(&object::silhouette(&obj, &d.asked_pose, &d.asked_k, self.w, self.h), self.w);
            let got = object::rows(&mask, self.w);
            if got.is_none() {
                verdict = ("retire", "placement: nothing drawn".into());
            } else if frame::too_near_edge(cfg, &frame::Edge { margin: (e.margin as f64 / s).floor() as i64, ..e.clone() }) {
                verdict = ("retire", format!("edge: {} px from the frame's edge", (e.margin as f64 / s).round()));
            } else if let (Some(a), Some(b)) = (want, got) {
                let ratio = (b.1 - b.0 + 1) as f64 / (a.1 - a.0 + 1) as f64;
                if (ratio - 1.0).abs() > cfg.shell.drop_depth {
                    verdict = ("retire", format!("framing: drawn {ratio:.2} times the size asked"));
                }
            }
            // placement: the camera found again, a little off
            let pos = frame::position(&d.pose) - target;
            let axis = pos.cross(V3::new(rng.normal(), rng.normal(), rng.normal())).unit();
            let fpos = rotate_about(pos, axis, (self.place_deg * rng.normal()).to_radians());
            let fpose = frame::look_at(target + fpos, target, V3::new(0.0, 1.0, 0.0));
            let fk = d.k;
            let overlap = object::iou(&mask, &object::silhouette(&obj, &fpose, &fk, self.w, self.h));
            let full = [[fk[0][0] / s, 0.0, fk[0][2] / s], [0.0, fk[1][1] / s, fk[1][2] / s], [0.0, 0.0, 1.0]];
            let dir = fpos.unit();
            let fitted = Json::Obj(vec![
                ("dir".into(), Json::from_f64s(&[dir.x, dir.y, dir.z])),
                ("distance".into(), Json::Float(fpos.norm())),
                ("overlap".into(), Json::Float((overlap * 1e4).round() / 1e4)),
                ("K".into(), Json::Arr(full.iter().map(|r| Json::from_f64s(r)).collect())),
                ("pose".into(), Json::Arr(fpose.iter().map(|r| Json::from_f64s(r)).collect())),
                ("lens".into(), Json::Float(1.0)),
                ("shift_px".into(), Json::from_f64s(&[full[0][2] - cfg.frame.width / 2.0, full[1][2] - cfg.frame.height / 2.0])),
                ("moved_deg".into(), Json::Float((deg(dir, d.asked) * 100.0).round() / 100.0)),
            ]);
            let mut r = vec![("verdict".to_string(), Json::Str(verdict.0.into())), ("asked".into(), Json::from_f64s(&[d.asked.x, d.asked.y, d.asked.z])), ("fitted".into(), fitted)];
            if !verdict.1.is_empty() {
                r.push(("why".into(), Json::Str(verdict.1)));
            }
            views.push((d.view.clone(), Json::Obj(r)));
        }
        Json::Obj(vec![("t".into(), Json::Str("clip".into())), ("clip".into(), Json::Str(p.name.clone())), ("seed".into(), Json::Int(st.seed as i64)), ("views".into(), Json::Obj(views))])
    }

    pub fn failed(&self, p: &Planned, why: &str) -> Json {
        Json::Obj(vec![("t".into(), Json::Str("clip_failed".into())), ("clip".into(), Json::Str(p.name.clone())), ("why".into(), Json::Str(why.into()))])
    }

    /// The held-out score: falls as the admitted views come near every direction of the band.
    fn score(&self, st: &RunState, admitted: &[V3]) -> f64 {
        if self.flat_score {
            return 0.2;
        }
        // held-out views far from every admitted view score badly: a share for how far, more for those beyond reach
        let samples = st.band_samples();
        let far: Vec<f64> = samples.iter().map(|x| admitted.iter().map(|v| deg(*x, *v)).fold(f64::MAX, f64::min)).collect();
        let mean = far.iter().map(|d| (d / 30.0).min(1.0)).sum::<f64>() / far.len() as f64;
        let beyond = far.iter().filter(|&&d| d > st.s.cover_deg).count() as f64 / far.len() as f64;
        0.05 + 0.15 * mean + 0.5 * beyond
    }

    /// A fit: views placed well enough are admitted, the others refused (they are doubted and made again).
    pub fn fit(&self, st: &RunState, fresh: bool, last: bool) -> Json {
        let net = &st.net;
        let (mut ok, mut no) = (Vec::new(), Vec::new());
        for &i in &net.names {
            let n = net.name(i);
            if !net.made(i) || st.admitted.contains(n) || st.refused.contains(n) {
                continue;
            }
            let ov = net.fitted(i).and_then(|f| f.get("overlap")).and_then(|x| x.f64()).unwrap_or(0.0);
            if ov >= st.s.admit_overlap && net.off(i) <= net.cfg.shell.fit_off {
                ok.push(n.to_string());
            } else {
                no.push(n.to_string());
            }
        }
        let mut dirs = st.admitted_dirs();
        for n in &ok {
            let a = net.fitted(net.idx(n).unwrap()).unwrap().get("dir").unwrap().nums();
            dirs.push(V3::new(a[0], a[1], a[2]));
        }
        Json::Obj(vec![
            ("t".into(), Json::Str("fit".into())),
            ("fresh".into(), Json::Bool(fresh)),
            ("last".into(), Json::Bool(last)),
            ("admitted".into(), Json::from_strs(&ok)),
            ("refused".into(), Json::from_strs(&no)),
            ("lpips".into(), Json::Float(self.score(st, &dirs))),
        ])
    }

    pub fn kfold(&self, st: &RunState) -> Json {
        Json::Obj(vec![("t".into(), Json::Str("kfold".into())), ("lpips".into(), Json::Float(self.score(st, &st.admitted_dirs())))])
    }
}
