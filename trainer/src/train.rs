//! The fit, as the reference project's GPU fit does it, on the CPU:
//!   - L1 + 0.2 SSIM between the fit and the view's object laid on a random plain colour (a new colour each step),
//!     plus 0.2 times the difference between the fit's opacity and the view's mask;
//!   - Adam with one learning rate per parameter group, decaying over the planned steps;
//!   - penalties on opacity, on each Gaussian's thinnest axis (flat discs) and on its widest;
//!   - relocation of Gaussians that faded to nothing, beside ones that count, most where the pictures still disagree;
//!   - one exposure gain per view (the middle of them held at 1);
//!   - each view's camera lined up on the fit (the middle of the corrections held at nothing);
//!   - Gaussians started on the outline hull of the trained views (the space that at most about 1 in 14 of them sees through);
//!   - held-out views, never trained on, scored from where their camera really was.

use crate::geom::*;
use crate::loss::Ssim;
use crate::num::*;
use crate::scene::*;
use crate::splat::*;

#[derive(Clone, Debug)]
pub struct Settings {
    pub count: usize,
    pub sh_deg: usize,
    /// Imperfections in the views.
    pub exposure_differs: bool,
    pub camera_error: bool,
    pub shadow_in_mask: bool,
    /// Corrections in the fit.
    pub fix_exposure: bool,
    pub lineup: bool,
    /// Weight of the SSIM term (0.2 in the source).
    pub ssim: F,
    /// The steps the learning rates are planned over (training may go on past them at the last rates).
    pub steps: usize,
    pub seed: u64,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            count: 4000,
            sh_deg: 1,
            exposure_differs: true,
            camera_error: true,
            shadow_in_mask: false,
            fix_exposure: true,
            lineup: true,
            ssim: 0.2,
            steps: 3000,
            seed: 1,
        }
    }
}

/// Learning rates and the other numbers of the method, in one place.
#[derive(Clone, Debug)]
pub struct Rates {
    pub means: F,
    pub log_scales: F,
    pub quats: F,
    pub opac: F,
    pub sh0: F,
    pub sh1: F,
    pub tone: F,
    pub cam_w: F,
    pub cam_v: F,
    /// The cameras start moving after this share of the planned steps; their rate falls to cam_end of itself.
    pub cam_from: F,
    pub cam_end: F,
    /// The exposures' rate falls to tone_end of itself over the planned steps.
    pub tone_end: F,
    /// End of the decay, as a share of the starting rate: the means, and the other Gaussian groups.
    pub means_end: F,
    pub rest_end: F,
    pub opacity_penalty: F,
    pub flat_penalty: F,
    pub wide_penalty: F,
    /// Largest scale a Gaussian may have.
    pub top: F,
    pub reloc_every: usize,
    pub opac0: F,
    /// Relocation picks where to put faded Gaussians by opacity times (the push on their position since the last
    /// relocation) to this power: 0 is by opacity alone; 1 favours places the pictures still disagree with.
    pub reloc_error: F,
    /// The share of the trained views that may see through a point of space before the starting hull loses it
    /// (rounded to a number of views): a thin part that rough cameras miss in a view or two stays in.
    pub hull_miss: F,
}

impl Default for Rates {
    fn default() -> Self {
        Rates {
            means: 6e-4,
            log_scales: 5e-3,
            quats: 2e-3,
            opac: 3e-2,
            sh0: 4e-3,
            sh1: 2e-4,
            tone: 1.5e-2,
            cam_w: 3e-3,
            cam_v: 9e-3,
            cam_from: 0.1,
            cam_end: 0.1,
            tone_end: 0.1,
            means_end: 0.02,
            rest_end: 0.1,
            opacity_penalty: 0.01,
            flat_penalty: 50.0,
            wide_penalty: 0.01,
            top: 0.12,
            reloc_every: 100,
            opac0: 1.0,
            reloc_error: 1.0,
            hull_miss: 0.07,
        }
    }
}

/// The subject's views as drawn, made one at a time (so a page can show progress).
pub struct Scene {
    pub res: usize,
    pub seed: u64,
    pub obj: Object,
    /// Where the planned cameras look.
    pub centre: V3,
    pub plans: Vec<ViewPlan>,
    pub images: Vec<ViewImages>,
}

impl Scene {
    pub fn new(seed: u64, res: usize, obj: Object) -> Self {
        let centre = obj.centre();
        Scene { res, seed, obj, centre, plans: plan_views(seed, res, centre), images: Vec::new() }
    }
    /// Draw the next view; false once all are drawn.
    pub fn render_next(&mut self) -> bool {
        let k = self.images.len();
        if k >= self.plans.len() {
            return false;
        }
        self.images.push(render_view(self.obj, &self.plans[k].truth));
        true
    }
    /// The corners of the box round the object, where camera errors are measured in pixels.
    pub fn corners(&self) -> [V3; 8] {
        let (lo, hi) = self.obj.bounds();
        std::array::from_fn(|b| v3(if b & 1 == 0 { lo.x } else { hi.x }, if b & 2 == 0 { lo.y } else { hi.y }, if b & 4 == 0 { lo.z } else { hi.z }))
    }
    pub fn ready(&self) -> bool {
        self.images.len() == self.plans.len()
    }
    pub fn render_all(seed: u64, res: usize, obj: Object) -> Self {
        let mut s = Scene::new(seed, res, obj);
        while s.render_next() {}
        s
    }
    /// How much the naive mask adds to the object's true outline, per view (as a share of the outline).
    pub fn shadow_extra(&self) -> Vec<F> {
        self.images.iter().map(|im| {
            let area: F = im.cov.iter().sum();
            let naive: F = im.naive.iter().sum();
            (naive - area) / area.max(1.0)
        }).collect()
    }
}

#[derive(Clone)]
struct Adam {
    m: Vec<F>,
    v: Vec<F>,
    t: i32,
}

impl Adam {
    fn new(n: usize) -> Self {
        Adam { m: vec![0.0; n], v: vec![0.0; n], t: 0 }
    }
    fn step(&mut self, p: &mut [F], g: &[F], lr: F) {
        self.t += 1;
        let bc1 = 1.0 - (0.9 as F).powi(self.t);
        let bc2 = 1.0 - (0.999 as F).powi(self.t);
        let (a, b) = (lr / bc1, 1.0 / bc2);
        for i in 0..p.len() {
            let gi = g[i];
            let m = 0.9 * self.m[i] + 0.1 * gi;
            let v = 0.999 * self.v[i] + 0.001 * gi * gi;
            self.m[i] = m;
            self.v[i] = v;
            p[i] -= a * m / ((v * b).sqrt() + 1e-15);
        }
    }
    fn forget(&mut self, from: usize, len: usize) {
        for k in from..from + len {
            self.m[k] = 0.0;
            self.v[k] = 0.0;
        }
    }
}

/// One view as the trainer is given it.
pub struct InputView {
    pub cam: Camera,
    /// The object: colour times mask share (planar), and the mask.
    pub fg: Vec<F>,
    pub mask: Vec<F>,
    /// Never trained on; scored.
    pub held: bool,
}

/// What the trainer holds for one view.
pub struct ViewState {
    /// The camera the trainer was given (the planned one when cameras are in error).
    pub given_cam: Camera,
    /// The camera now (lined up).
    pub cam: Camera,
    /// The view's exposure correction (log gain).
    pub tone: F,
    /// The view's object as given: colour times mask share (planar), and the mask.
    pub fg: Vec<F>,
    pub mask: Vec<F>,
    pub held: bool,
    adam_cam: Adam,
    adam_tone: Adam,
}

pub struct Trainer {
    pub set: Settings,
    pub rates: Rates,
    pub g: Gaussians,
    grads: Grads,
    adam: Vec<Adam>,
    work: Work,
    pub views: Vec<ViewState>,
    pub trained: Vec<usize>,
    pub held: Vec<usize>,
    pub step: usize,
    rng: Rng,
    res: usize,
    pub last_loss: F,
    pub relocated: usize,
    /// Each Gaussian's summed position gradient since the last relocation.
    push: Vec<F>,
}

const STEP_HULL: F = 0.04;

impl Trainer {
    pub fn new(scene: &Scene, set: Settings, rates: Rates) -> Self {
        assert!(scene.ready());
        let np = scene.res * scene.res;
        let mut views = Vec::new();
        for (plan, im) in scene.plans.iter().zip(&scene.images) {
            let gain = if set.exposure_differs && !plan.held { plan.gain } else { 1.0 };
            let mask = if set.shadow_in_mask && !plan.held { im.naive.clone() } else { im.cov.clone() };
            let mut fg = vec![0.0; 3 * np];
            for i in 0..np {
                let extra = (mask[i] - im.cov[i]).max(0.0);
                let rest = (1.0 - im.cov[i]).max(1e-6);
                for c in 0..3 {
                    let own = (gain * im.obj[c * np + i]).min(im.cov[i]);
                    fg[c * np + i] = own + extra * im.ground[c * np + i] / rest;
                }
            }
            let cam = if set.camera_error { plan.planned } else { plan.truth };
            views.push(InputView { cam, fg, mask, held: plan.held });
        }
        Trainer::from_views(views, scene.res, (scene.centre, 1.36, STEP_HULL), set, rates)
    }

    /// A fit of any views: each one's object as colour times mask share (planar, res x res), its mask and its
    /// camera. The starting hull is searched in a cube (middle, half its width, cell size).
    pub fn from_views(input: Vec<InputView>, res: usize, cube: (V3, F, F), set: Settings, rates: Rates) -> Self {
        let views: Vec<ViewState> = input
            .into_iter()
            .map(|v| ViewState { given_cam: v.cam, cam: v.cam, tone: 0.0, fg: v.fg, mask: v.mask, held: v.held, adam_cam: Adam::new(6), adam_tone: Adam::new(1) })
            .collect();
        let trained: Vec<usize> = (0..views.len()).filter(|&k| !views[k].held).collect();
        let held: Vec<usize> = (0..views.len()).filter(|&k| views[k].held).collect();
        let mut rng = Rng::new(set.seed.wrapping_mul(0x9E37_79B9).wrapping_add(5));
        let g = init_on_hull(&views, &trained, res, cube, set.count, set.sh_deg, &rates, &mut rng);
        let n = g.n;
        Trainer {
            grads: Grads::new(n),
            adam: vec![Adam::new(3 * n), Adam::new(3 * n), Adam::new(4 * n), Adam::new(n), Adam::new(3 * n), Adam::new(9 * n)],
            work: Work::new(res, res),
            g,
            views,
            trained,
            held,
            step: 0,
            rng,
            res,
            last_loss: 0.0,
            relocated: 0,
            push: vec![0.0; n],
            set,
            rates,
        }
    }

    fn gain(&self, k: usize) -> F {
        if self.set.fix_exposure {
            fexp(self.views[k].tone.clamp(-0.3, 0.3))
        } else {
            1.0
        }
    }

    /// One step on one view.
    pub fn step(&mut self) {
        let k = self.trained[self.rng.below(self.trained.len())];
        let bg = [self.rng.uniform(), self.rng.uniform(), self.rng.uniform()];
        let cam = self.views[k].cam;
        let gain = self.gain(k);
        self.grads.zero();
        let v = &self.views[k];
        let (loss, dgain) = view_loss(&mut self.work, &self.g, &cam, gain, bg, &v.fg, &v.mask, self.set.ssim, Some(&mut self.grads));
        self.last_loss = loss;
        if self.rates.reloc_error > 0.0 {
            let gm = &self.grads.means;
            for (i, p) in self.push.iter_mut().enumerate() {
                *p += (gm[3 * i] * gm[3 * i] + gm[3 * i + 1] * gm[3 * i + 1] + gm[3 * i + 2] * gm[3 * i + 2]).sqrt();
            }
        }
        self.penalties_into_grads();
        self.update(k, dgain * gain);
        self.step += 1;
    }

    fn penalties_into_grads(&mut self) {
        penalties(&self.g, &self.rates, Some(&mut self.grads));
    }

    fn update(&mut self, k: usize, dgain: F) {
        let r = self.rates.clone();
        let f = (self.step as F / self.set.steps as F).min(1.0);
        let decay = |end: F| end.powf(f);
        let lr = [r.means * decay(r.means_end), r.log_scales * decay(r.rest_end), r.quats * decay(r.rest_end), r.opac * decay(r.rest_end), r.sh0 * decay(r.rest_end), r.sh1 * decay(r.rest_end)];
        let g = &mut self.g;
        let gr = &self.grads;
        self.adam[0].step(&mut g.means, &gr.means, lr[0]);
        self.adam[1].step(&mut g.log_scales, &gr.log_scales, lr[1]);
        self.adam[2].step(&mut g.quats, &gr.quats, lr[2]);
        self.adam[3].step(&mut g.opac, &gr.opac, lr[3]);
        self.adam[4].step(&mut g.sh0, &gr.sh0, lr[4]);
        if g.sh_deg >= 1 {
            self.adam[5].step(&mut g.sh1, &gr.sh1, lr[5]);
        }
        let top = r.top.ln();
        for x in g.log_scales.iter_mut() {
            *x = x.min(top);
        }
        // the view's exposure: then the middle of the trained views' gains is put back to nothing
        if self.set.fix_exposure {
            let t = self.views[k].tone;
            let dt = if t.abs() < 0.3 { dgain } else { 0.0 };
            let mut p = [t];
            self.views[k].adam_tone.step(&mut p, &[dt], r.tone * decay(r.tone_end));
            self.views[k].tone = p[0];
            let mean = self.trained.iter().map(|&j| self.views[j].tone).sum::<F>() / self.trained.len() as F;
            for &j in &self.trained {
                self.views[j].tone -= mean;
            }
        }
        // the view's camera, once the fit has a shape
        if self.set.lineup && f >= r.cam_from {
            let cam_decay = r.cam_end.powf(((f - r.cam_from) / (1.0 - r.cam_from)).min(1.0));
            let gw = self.grads.cam_w;
            let gv = self.grads.cam_v;
            let mut p = [0.0; 6];
            let v = &mut self.views[k];
            // Adam on a motion from where the camera is now: each step starts at zero and is applied at once
            let g6 = [gw.x, gw.y, gw.z, gv.x, gv.y, gv.z];
            v.adam_cam.t += 1;
            let bc1 = 1.0 - (0.9 as F).powi(v.adam_cam.t);
            let bc2 = 1.0 - (0.999 as F).powi(v.adam_cam.t);
            for c in 0..6 {
                let m = 0.9 * v.adam_cam.m[c] + 0.1 * g6[c];
                let s = 0.999 * v.adam_cam.v[c] + 0.001 * g6[c] * g6[c];
                v.adam_cam.m[c] = m;
                v.adam_cam.v[c] = s;
                let l = if c < 3 { r.cam_w } else { r.cam_v } * cam_decay;
                p[c] = -l * (m / bc1) / ((s / bc2).sqrt() + 1e-15);
            }
            v.cam = v.cam.moved(v3(p[0], p[1], p[2]), v3(p[3], p[4], p[5]));
            self.hold_cameras_in_place();
        }
        if r.reloc_every > 0 && self.step % r.reloc_every == r.reloc_every - 1 && (self.step as F) < 0.8 * self.set.steps as F {
            self.relocate();
        }
    }

    /// The cameras' corrections, seen as motions of the world, average to nothing: the fit cannot drift away
    /// from the frame of the cameras it was given.
    fn hold_cameras_in_place(&mut self) {
        let (w, t) = mean_motion(self.trained.iter().map(|&k| (&self.views[k].given_cam, &self.views[k].cam)));
        for &k in &self.trained {
            self.views[k].cam = undo_motion(&self.views[k].cam, w, t);
        }
    }

    /// Gaussians that came to nothing start again beside ones that count (the reference fit's relocation), chosen
    /// by opacity and, with reloc_error, by how hard the pictures still push them.
    fn relocate(&mut self) {
        let n = self.g.n;
        let op: Vec<F> = (0..n).map(|i| sigmoid(self.g.opac[i])).collect();
        let dead: Vec<usize> = (0..n).filter(|&i| op[i] < 0.02).collect();
        if dead.is_empty() {
            return;
        }
        let mut cum = Vec::with_capacity(n);
        let mut s = 0.0;
        let mean_push = self.push.iter().sum::<F>() / n as F + 1e-20;
        for (i, &o) in op.iter().enumerate() {
            s += if self.rates.reloc_error > 0.0 { o * (self.push[i] / mean_push + 1e-3).powf(self.rates.reloc_error) } else { o };
            cum.push(s);
        }
        self.push.iter_mut().for_each(|p| *p = 0.0);
        let src: Vec<usize> = dead.iter().map(|_| {
            let u = self.rng.uniform() * s;
            cum.partition_point(|&c| c < u).min(n - 1)
        }).collect();
        let g = &mut self.g;
        let mut shrunk = vec![false; n];
        for &s in &src {
            if !shrunk[s] {
                shrunk[s] = true;
                for k in 0..3 {
                    g.log_scales[3 * s + k] -= 0.2;
                }
            }
        }
        for (&d, &s) in dead.iter().zip(&src) {
            for k in 0..4 {
                g.quats[4 * d + k] = g.quats[4 * s + k];
            }
            for k in 0..3 {
                g.sh0[3 * d + k] = g.sh0[3 * s + k];
                g.log_scales[3 * d + k] = g.log_scales[3 * s + k];
            }
            for k in 0..9 {
                g.sh1[9 * d + k] = g.sh1[9 * s + k];
            }
            // a new place within the source's own disc
            let q = &g.quats[4 * s..4 * s + 4];
            let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt().max(1e-12);
            let rq = quat_mat([q[0] / l, q[1] / l, q[2] / l, q[3] / l]);
            let off = v3(self.rng.normal() * fexp(g.log_scales[3 * s]), self.rng.normal() * fexp(g.log_scales[3 * s + 1]), self.rng.normal() * fexp(g.log_scales[3 * s + 2]));
            let o = mv(&rq, off);
            for k in 0..3 {
                g.means[3 * d + k] = g.means[3 * s + k] + o.get(k);
            }
            g.opac[d] = g.opac[s].min(0.0);
            for (a, len) in self.adam.iter_mut().zip([3, 3, 4, 1, 3, 9]) {
                a.forget(len * d, len);
            }
        }
        self.relocated += dead.len();
    }

    /// Draw the fit from a camera on a plain backdrop with a gain: planar picture and opacity.
    pub fn render(&mut self, cam: &Camera, gain: F, bg: V3, pix: &mut [F], alpha: &mut [F]) {
        let np = self.res * self.res;
        let r = &mut self.work.raster;
        r.forward(&self.g, cam);
        for i in 0..np {
            let t = r.trans[i];
            alpha[i] = 1.0 - t;
            for c in 0..3 {
                pix[c * np + i] = gain * r.color[c * np + i] + bg.get(c) * t;
            }
        }
    }

    /// A view's difference: the fit drawn on grey against the view's true object on grey (both at the middle
    /// exposure), mean absolute difference over the colours, over the pixels that are object in either of them.
    /// Held-out views are drawn from where their camera really was.
    pub fn difference(&mut self, scene: &Scene, k: usize) -> F {
        let np = self.res * self.res;
        let cam = if self.views[k].held { scene.plans[k].truth } else { self.views[k].cam };
        let gain = if self.views[k].held { 1.0 } else { self.gain(k) };
        let mut pix = vec![0.0; 3 * np];
        let mut al = vec![0.0; np];
        self.render(&cam, gain, v3(0.5, 0.5, 0.5), &mut pix, &mut al);
        let im = &scene.images[k];
        let g = if self.views[k].held || !self.set.exposure_differs { 1.0 } else { scene.plans[k].gain };
        let (mut s, mut n): (F, F) = (0.0, 0.0);
        for i in 0..np {
            if im.cov[i] > 0.5 || al[i] > 0.5 {
                let mut d = 0.0;
                for c in 0..3 {
                    let truth = (g * im.obj[c * np + i]).min(im.cov[i]) + 0.5 * (1.0 - im.cov[i]);
                    d += (pix[c * np + i] - truth).abs();
                }
                s += d / 3.0;
                n += 1.0;
            }
        }
        s / n.max(1.0)
    }

    /// The held-out score: the mean difference of the held-out views.
    pub fn held_out(&mut self, scene: &Scene) -> F {
        let held = self.held.clone();
        held.iter().map(|&k| self.difference(scene, k)).sum::<F>() / held.len().max(1) as F
    }

    /// A view's difference against what the trainer was given (for views with no known truth): the fit drawn on
    /// grey from the view's camera at its gain, against the given object on grey, over the pixels that are
    /// object in either.
    pub fn given_difference(&mut self, k: usize) -> F {
        let np = self.res * self.res;
        let cam = self.views[k].cam;
        let gain = self.gain(k);
        let mut pix = vec![0.0; 3 * np];
        let mut al = vec![0.0; np];
        self.render(&cam, gain, v3(0.5, 0.5, 0.5), &mut pix, &mut al);
        let v = &self.views[k];
        let (mut s, mut n): (F, F) = (0.0, 0.0);
        for i in 0..np {
            if v.mask[i] > 0.5 || al[i] > 0.5 {
                let d: F = (0..3).map(|c| (pix[c * np + i] - v.fg[c * np + i] - 0.5 * (1.0 - v.mask[i])).abs()).sum();
                s += d / 3.0;
                n += 1.0;
            }
        }
        s / n.max(1.0)
    }

    /// The held-out score against the given pictures (negative when no view is held out).
    pub fn given_held_out(&mut self) -> F {
        if self.held.is_empty() {
            return -1.0;
        }
        let held = self.held.clone();
        held.iter().map(|&k| self.given_difference(k)).sum::<F>() / held.len() as F
    }

    /// Mean camera error of the trained views now, in degrees and in pixels (at the corners of the box round the object).
    pub fn camera_error(&self, scene: &Scene, given: bool) -> (F, F) {
        let mut deg = 0.0;
        let mut px = 0.0;
        let corners = scene.corners();
        for &k in &self.trained {
            let c = if given { &self.views[k].given_cam } else { &self.views[k].cam };
            let t = &scene.plans[k].truth;
            deg += c.angle_to(t);
            let mut e = 0.0;
            for p in &corners {
                let (u1, v1, _) = c.project(*p);
                let (u2, v2, _) = t.project(*p);
                e += ((u1 - u2) * (u1 - u2) + (v1 - v2) * (v1 - v2)).sqrt();
            }
            px += e / 8.0;
        }
        let n = self.trained.len() as F;
        (deg / n, px / n)
    }

    /// Mean exposure error of the trained views now, as a share (0.1 = 10%): |gain the fit uses / true gain - 1|.
    pub fn exposure_error(&self, scene: &Scene, given: bool) -> F {
        let mut e = 0.0;
        for &k in &self.trained {
            let truth = if self.set.exposure_differs { scene.plans[k].gain } else { 1.0 };
            let fit = if given || !self.set.fix_exposure { 1.0 } else { fexp(self.views[k].tone.clamp(-0.3, 0.3)) };
            e += (fit / truth - 1.0).abs();
        }
        e / self.trained.len() as F
    }

    pub fn alive(&self) -> usize {
        self.g.opac.iter().filter(|&&o| sigmoid(o) >= 0.02).count()
    }

    pub fn gain_of(&self, k: usize) -> F {
        self.gain(k)
    }

    /// Gaussian-pixel blends in the last forward pass.
    pub fn blends(&self) -> u64 {
        self.work.raster.work
    }
}

/// The rasteriser, the SSIM and the per-view buffers of one loss evaluation.
pub struct Work {
    pub raster: Raster,
    ssim: Ssim,
    pix: Vec<F>,
    tgt: Vec<F>,
    dpix: Vec<F>,
    dc: Vec<F>,
    dt: Vec<F>,
}

impl Work {
    pub fn new(w: usize, h: usize) -> Self {
        let np = w * h;
        Work { raster: Raster::new(w, h), ssim: Ssim::new(w, h), pix: vec![0.0; 3 * np], tgt: vec![0.0; 3 * np], dpix: vec![0.0; 3 * np], dc: vec![0.0; 3 * np], dt: vec![0.0; np] }
    }
}

/// One view's loss: the fit drawn from cam with the view's gain on the plain colour bg, against the view's
/// object (fg: colour times mask, planar; mask) laid on the same colour:
///   (1 - ws) L1 + 0.2 |opacity - mask| + ws (1 - SSIM).
/// With grads, adds the loss's gradient to them (Gaussians and camera) and returns dloss/dgain as well.
#[allow(clippy::too_many_arguments)]
pub fn view_loss(work: &mut Work, g: &Gaussians, cam: &Camera, gain: F, bg: [F; 3], fg: &[F], mask: &[F], ws: F, grads: Option<&mut Grads>) -> (F, F) {
    let np = cam.w * cam.h;
    work.raster.forward(g, cam);
    let r = &work.raster;
    let s1 = (1.0 - ws) / (3 * np) as F;
    let sa = 0.2 / np as F;
    let (mut l1, mut la) = (0.0, 0.0);
    for i in 0..np {
        let t = r.trans[i];
        la += ((1.0 - t) - mask[i]).abs();
        let rest = 1.0 - mask[i];
        for c in 0..3 {
            let j = c * np + i;
            let p = gain * r.color[j] + bg[c] * t;
            let y = fg[j] + rest * bg[c];
            work.pix[j] = p;
            work.tgt[j] = y;
            l1 += (p - y).abs();
            work.dpix[j] = if p > y { s1 } else { -s1 };
        }
    }
    let mut loss = (1.0 - ws) * l1 / (3 * np) as F + 0.2 * la / np as F;
    let want = grads.is_some();
    if ws > 0.0 {
        let s = work.ssim.run(&work.pix, &work.tgt, if want { Some((&mut work.dpix, -ws)) } else { None });
        loss += ws * (1.0 - s);
    }
    let Some(grads) = grads else { return (loss, 0.0) };
    let mut dgain = 0.0;
    for i in 0..np {
        let al = 1.0 - r.trans[i];
        let mut dt = if al > mask[i] { -sa } else { sa };
        for c in 0..3 {
            let j = c * np + i;
            dt += bg[c] * work.dpix[j];
            work.dc[j] = gain * work.dpix[j];
            dgain += work.dpix[j] * r.color[j];
        }
        work.dt[i] = dt;
    }
    work.raster.backward(g, cam, &work.dc, &work.dt, grads);
    (loss, dgain)
}

/// The penalties: opacity, each Gaussian's thinnest axis (flat discs) and its widest, as means over the
/// Gaussians. With grads, adds their gradient.
pub fn penalties(g: &Gaussians, r: &Rates, mut grads: Option<&mut Grads>) -> F {
    let n = g.n as F;
    let mut total = 0.0;
    for i in 0..g.n {
        let ls = &g.log_scales[3 * i..3 * i + 3];
        let (mut kmin, mut kmax) = (0, 0);
        for k in 1..3 {
            if ls[k] < ls[kmin] {
                kmin = k;
            }
            if ls[k] > ls[kmax] {
                kmax = k;
            }
        }
        let (smin, smax) = (fexp(ls[kmin]), fexp(ls[kmax]));
        let o = sigmoid(g.opac[i]);
        total += (r.flat_penalty * smin + r.wide_penalty * smax + r.opacity_penalty * o) / n;
        if let Some(gr) = grads.as_mut() {
            gr.log_scales[3 * i + kmin] += r.flat_penalty / n * smin;
            gr.log_scales[3 * i + kmax] += r.wide_penalty / n * smax;
            gr.opac[i] += r.opacity_penalty / n * o * (1.0 - o);
        }
    }
    total
}

/// Points on the surface of the space few trained views see through (each view's mask, a pixel wider), with
/// the hull's outward direction and each point's first colour: the middle of what the views facing it show.
/// The space searched is a cube round the point the cameras look at, as wide as their pictures.
#[allow(clippy::too_many_arguments)]
fn init_on_hull(views: &[ViewState], trained: &[usize], res: usize, cube: (V3, F, F), count: usize, sh_deg: usize, rates: &Rates, rng: &mut Rng) -> Gaussians {
    let (centre, half, s) = cube;
    let (x0, y0, z0) = (centre.x - half, centre.y - half, centre.z - half);
    let n = (2.0 * half / s).ceil() as usize;
    let (nx, ny, nz) = (n, n, n);
    let idx = |i: usize, j: usize, k: usize| (i * ny + j) * nz + k;
    let mut miss = vec![0u16; nx * ny * nz];
    let mut seen = vec![0u16; nx * ny * nz];
    let slack = (rates.hull_miss.max(0.0) * trained.len() as F + 0.5).floor() as u16;
    let np = res * res;
    for &v in trained {
        let vs = &views[v];
        // the mask, a pixel wider
        let mut m = vec![false; np];
        for y in 0..res {
            for x in 0..res {
                let mut any = false;
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let (xx, yy) = (x as i32 + dx, y as i32 + dy);
                        if xx >= 0 && yy >= 0 && (xx as usize) < res && (yy as usize) < res && vs.mask[yy as usize * res + xx as usize] > 0.3 {
                            any = true;
                        }
                    }
                }
                m[y * res + x] = any;
            }
        }
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let id = idx(i, j, k);
                    if miss[id] > slack {
                        continue;
                    }
                    let p = v3(x0 + s * i as F, y0 + s * j as F, z0 + s * k as F);
                    let (u, w, z) = vs.cam.project(p);
                    if z > 0.1 && u >= 0.0 && w >= 0.0 && u < res as F && w < res as F {
                        seen[id] += 1;
                        if !m[w as usize * res + u as usize] {
                            miss[id] += 1;
                        }
                    }
                }
            }
        }
    }
    // kept: inside the outline in all but a few views, and inside the picture of at least half of them
    let half_views = trained.len().div_ceil(2) as u16;
    let occ: Vec<bool> = miss.iter().zip(&seen).map(|(&c, &v)| c <= slack && v >= half_views).collect();
    let mut skin = Vec::new();
    let mut normals = Vec::new();
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                if !occ[idx(i, j, k)] {
                    continue;
                }
                let mut n = V3::default();
                let mut edge = false;
                for (d, dv) in [((1i32, 0i32, 0i32), v3(1.0, 0.0, 0.0)), ((-1, 0, 0), v3(-1.0, 0.0, 0.0)), ((0, 1, 0), v3(0.0, 1.0, 0.0)), ((0, -1, 0), v3(0.0, -1.0, 0.0)), ((0, 0, 1), v3(0.0, 0.0, 1.0)), ((0, 0, -1), v3(0.0, 0.0, -1.0))] {
                    let (a, b, c) = (i as i32 + d.0, j as i32 + d.1, k as i32 + d.2);
                    let empty = a < 0 || b < 0 || c < 0 || a >= nx as i32 || b >= ny as i32 || c >= nz as i32 || !occ[idx(a as usize, b as usize, c as usize)];
                    if empty {
                        n += dv;
                        edge = true;
                    }
                }
                if edge {
                    skin.push(v3(x0 + s * i as F, y0 + s * j as F, z0 + s * k as F));
                    normals.push(if n.len() > 0.0 { n.norm() } else { v3(0.0, 1.0, 0.0) });
                }
            }
        }
    }
    let mut g = Gaussians::new(count, sh_deg);
    if skin.is_empty() {
        skin.push(centre);
        normals.push(v3(0.0, 1.0, 0.0));
    }
    let area = skin.len() as F * s * s;
    let size = 0.6 * (area / count as F).sqrt();
    let mut cols = Vec::with_capacity(trained.len());
    for i in 0..count {
        let pick = rng.below(skin.len());
        let p = skin[pick] + v3(rng.range(-0.5, 0.5), rng.range(-0.5, 0.5), rng.range(-0.5, 0.5)) * s;
        let n = normals[pick];
        g.means[3 * i] = p.x;
        g.means[3 * i + 1] = p.y;
        g.means[3 * i + 2] = p.z;
        let q = quat_z_to(n);
        g.quats[4 * i..4 * i + 4].copy_from_slice(&q);
        g.log_scales[3 * i] = size.ln();
        g.log_scales[3 * i + 1] = size.ln();
        g.log_scales[3 * i + 2] = (0.3 * size).ln();
        g.opac[i] = rates.opac0;
        // first colour: the middle of what the views that face this point show there
        let mut col = [0.5; 3];
        for c in 0..3 {
            cols.clear();
            for &v in trained {
                let vs = &views[v];
                let cp = vs.cam.center();
                let to = cp - p;
                if n.dot(to) < 0.35 * to.len() {
                    continue;
                }
                let (u, w, z) = vs.cam.project(p);
                if z <= 0.1 || u < 0.0 || w < 0.0 || u >= res as F || w >= res as F {
                    continue;
                }
                let pi = w as usize * res + u as usize;
                if vs.mask[pi] < 0.5 {
                    continue;
                }
                cols.push(vs.fg[c * np + pi] / vs.mask[pi]);
            }
            if !cols.is_empty() {
                cols.sort_by(|a, b| a.partial_cmp(b).unwrap());
                col[c] = cols[cols.len() / 2];
            }
        }
        for c in 0..3 {
            g.sh0[3 * i + c] = (col[c] - 0.5) / SH_C0;
        }
    }
    g
}
