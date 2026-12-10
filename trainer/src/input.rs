//! Training from pictures the caller gives: each an RGBA picture (alpha = the object's mask) with a camera.
//! Cameras are camera-to-world matrices with OpenCV axes (x right, y down, z forward) and focal lengths in
//! pixels. The fit runs in a frame of its own, moved and scaled so the cameras stand where the built-in
//! scenes' cameras stand (all rates and penalties are set for that); results go back in the caller's frame.

use crate::export;
use crate::geom::*;
use crate::num::F;
use crate::scene::RADIUS;
use crate::splat::Gaussians;
use crate::train::*;

/// One given picture.
pub struct Picture {
    pub w: usize,
    pub h: usize,
    /// RGBA bytes, straight (not premultiplied) alpha.
    pub rgba: Vec<u8>,
    /// Camera to world, row-major 4 x 4 (the last row is not read).
    pub to_world: [F; 16],
    pub fx: F,
    pub fy: F,
    pub cx: F,
    pub cy: F,
    pub held: bool,
}

/// The fit's frame: a point in the caller's world is (p - origin) * scale here.
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub origin: V3,
    pub scale: F,
}

impl Frame {
    /// A camera given as camera to world in the caller's frame, as a world-to-camera camera in the fit's frame.
    fn camera_in(&self, p: &Picture, f: (F, F, F, F), res: usize) -> Camera {
        let m = &p.to_world;
        let r_c2w = [[m[0], m[1], m[2]], [m[4], m[5], m[6]], [m[8], m[9], m[10]]];
        let r = tr(&r_c2w);
        let c = (v3(m[3], m[7], m[11]) - self.origin) * self.scale;
        Camera { r, t: -mv(&r, c), fx: f.0, fy: f.1, cx: f.2, cy: f.3, w: res, h: res }
    }
    /// A fit camera back as camera to world (row-major 4 x 4) in the caller's frame.
    pub fn camera_out(&self, cam: &Camera) -> [F; 16] {
        let r = &cam.r;
        let c = cam.center() * (1.0 / self.scale) + self.origin;
        [r[0][0], r[1][0], r[2][0], c.x, r[0][1], r[1][1], r[2][1], c.y, r[0][2], r[1][2], r[2][2], c.z, 0.0, 0.0, 0.0, 1.0]
    }
    /// The Gaussians in the caller's frame.
    pub fn gaussians_out(&self, g: &Gaussians) -> Gaussians {
        let mut o = g.clone();
        for i in 0..g.n {
            for k in 0..3 {
                o.means[3 * i + k] = g.means[3 * i + k] / self.scale + self.origin.get(k);
                o.log_scales[3 * i + k] = g.log_scales[3 * i + k] - self.scale.ln();
            }
        }
        o
    }
}

/// The point nearest every camera's line of sight (least squares), or the cameras' middle pushed one mean
/// distance along their mean direction when the lines are all parallel.
fn looked_at(cams: &[(V3, V3)]) -> V3 {
    let mut a = [[0.0 as F; 3]; 3];
    let mut b = [0.0 as F; 3];
    for (c, d) in cams {
        for i in 0..3 {
            for j in 0..3 {
                let m = if i == j { 1.0 } else { 0.0 } - d.get(i) * d.get(j);
                a[i][j] += m;
                b[i] += m * c.get(j);
            }
        }
    }
    let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    let n = cams.len().max(1) as F;
    if det.abs() < 1e-6 * n * n * n {
        let mid = cams.iter().fold(V3::default(), |s, (c, _)| s + *c) * (1.0 / n);
        let dir = cams.iter().fold(V3::default(), |s, (_, d)| s + *d) * (1.0 / n);
        return mid + dir;
    }
    // Cramer's rule
    let col = |k: usize| {
        let mut m = a;
        for i in 0..3 {
            m[i][k] = b[i];
        }
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    v3(col(0) / det, col(1) / det, col(2) / det)
}

/// A picture cut to its middle square and averaged down (or spread up) to res x res: colour times alpha
/// (planar) and alpha. Returns them with the focal lengths and middle for the new size.
fn resample(p: &Picture, res: usize) -> (Vec<F>, Vec<F>, (F, F, F, F)) {
    let side = p.w.min(p.h);
    let (ox, oy) = ((p.w - side) / 2, (p.h - side) / 2);
    let k = res as F / side as F;
    let np = res * res;
    let mut fg = vec![0.0; 3 * np];
    let mut mask = vec![0.0; np];
    // each output pixel covers [x / k, (x + 1) / k) of the square, in input pixels; weigh inputs by overlap
    let span = |o: usize| {
        let (a, b) = (o as F / k, (o + 1) as F / k);
        let mut out = Vec::new();
        let mut i = a.floor() as usize;
        while (i as F) < b && i < side {
            let w = (b.min(i as F + 1.0) - a.max(i as F)).max(0.0);
            if w > 0.0 {
                out.push((i, w));
            }
            i += 1;
        }
        out
    };
    let spans: Vec<Vec<(usize, F)>> = (0..res).map(span).collect();
    for y in 0..res {
        for x in 0..res {
            let (mut sum, mut c, mut al) = (0.0, [0.0 as F; 3], 0.0);
            for &(iy, wy) in &spans[y] {
                for &(ix, wx) in &spans[x] {
                    let q = 4 * ((oy + iy) * p.w + ox + ix);
                    let w = wx * wy;
                    let a = p.rgba[q + 3] as F / 255.0;
                    for (ch, cv) in c.iter_mut().enumerate() {
                        *cv += w * a * p.rgba[q + ch] as F / 255.0;
                    }
                    al += w * a;
                    sum += w;
                }
            }
            let i = y * res + x;
            let s = 1.0 / sum.max(1e-12);
            for ch in 0..3 {
                fg[ch * np + i] = c[ch] * s;
            }
            mask[i] = al * s;
        }
    }
    (fg, mask, (p.fx * k, p.fy * k, (p.cx - ox as F) * k, (p.cy - oy as F) * k))
}

/// A fit of the given pictures at res x res, and the frame it runs in.
pub fn start(pics: &[Picture], res: usize, set: Settings, rates: Rates) -> (Trainer, Frame) {
    let axes: Vec<(V3, V3)> = pics
        .iter()
        .map(|p| {
            let m = &p.to_world;
            (v3(m[3], m[7], m[11]), v3(m[2], m[6], m[10]).norm())
        })
        .collect();
    let origin = looked_at(&axes);
    let dist = axes.iter().map(|(c, _)| (*c - origin).len()).sum::<F>() / axes.len().max(1) as F;
    let frame = Frame { origin, scale: RADIUS / dist.max(1e-9) };
    let mut views = Vec::with_capacity(pics.len());
    let mut reach = 0.0;
    for p in pics {
        let (fg, mask, f) = resample(p, res);
        let cam = frame.camera_in(p, f, res);
        // half the picture's width, at the distance of the middle
        reach += (cam.center()).len() * 0.5 * res as F / f.0.min(f.1);
        views.push(InputView { cam, fg, mask, held: p.held });
    }
    let half = 1.06 * reach / pics.len().max(1) as F;
    let t = Trainer::from_views(views, res, (V3::default(), half, half / 34.0), set, rates);
    (t, frame)
}

/// The fit as a 3DGS .ply in the caller's frame.
pub fn ply(t: &Trainer, frame: &Frame, comment: &str) -> Vec<u8> {
    export::ply(&frame.gaussians_out(&t.g), comment)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::objects::Object;

    /// The robot's views as given pictures: straight colour, alpha = the object's share, cameras as camera to world.
    /// Cameras: 0 the planned ones, 1 planned for trained views and true for held-out ones, 2 the true ones.
    fn pictures(res: usize, cams: u8, move_world: impl Fn(V3) -> V3, turn: M3) -> (Scene, Vec<Picture>) {
        let s = Scene::render_all(1, res, Object::Robot);
        let np = res * res;
        let pics = s
            .plans
            .iter()
            .zip(&s.images)
            .map(|(pl, im)| {
                let mut rgba = vec![0u8; 4 * np];
                for i in 0..np {
                    let a = im.cov[i];
                    for c in 0..3 {
                        let v = if a > 0.0 { im.obj[c * np + i] / a } else { 0.0 };
                        rgba[4 * i + c] = (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    }
                    rgba[4 * i + 3] = (a.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                }
                let cam = if cams == 2 || (cams == 1 && pl.held) { pl.truth } else { pl.planned };
                let r_c2w = mm(&turn, &tr(&cam.r));
                let c = move_world(cam.center());
                let to_world = [r_c2w[0][0], r_c2w[0][1], r_c2w[0][2], c.x, r_c2w[1][0], r_c2w[1][1], r_c2w[1][2], c.y, r_c2w[2][0], r_c2w[2][1], r_c2w[2][2], c.z, 0.0, 0.0, 0.0, 1.0];
                Picture { w: res, h: res, rgba, to_world, fx: cam.fx, fy: cam.fy, cx: cam.cx, cy: cam.cy, held: pl.held }
            })
            .collect();
        (s, pics)
    }

    fn set() -> Settings {
        Settings { exposure_differs: false, camera_error: false, steps: 300, ..Settings::default() }
    }

    #[test]
    fn the_frame_finds_the_cameras_target_and_maps_back() {
        let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let (s, pics) = pictures(32, 0, |p| p, id);
        let (t, f) = start(&pics, 32, set(), Rates::default());
        assert!((f.origin - s.centre).len() < 1e-3, "{:?} vs {:?}", f.origin, s.centre);
        assert!((f.scale - 1.0).abs() < 1e-3);
        for (k, p) in pics.iter().enumerate() {
            let back = f.camera_out(&t.views[k].cam);
            for i in 0..12 {
                assert!((back[i] - p.to_world[i]).abs() < 1e-4, "view {k} entry {i}");
            }
        }
    }

    #[test]
    fn a_moved_and_scaled_world_trains_the_same() {
        let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let turn = rodrigues(v3(0.3, -1.1, 0.4));
        let shift = v3(5.0, -2.0, 1.0);
        let (s1, a) = pictures(48, 1, |p| p, id);
        let (_, b) = pictures(48, 1, |p| mv(&turn, p) * 10.0 + shift, turn);
        let st = Settings { lineup: true, fix_exposure: true, ..set() };
        let (mut ta, fa) = start(&a, 48, st.clone(), Rates::default());
        let (mut tb, fb) = start(&b, 48, st, Rates::default());
        for _ in 0..200 {
            ta.step();
            tb.step();
        }
        let (ha, hb) = (ta.given_held_out(), tb.given_held_out());
        assert!((ha - hb).abs() < 0.15 * ha, "{ha} vs {hb}");
        // the internal path on the same views and cameras scores alike
        let mut ti = Trainer::new(&s1, Settings { camera_error: true, lineup: true, fix_exposure: true, ..set() }, Rates::default());
        for _ in 0..200 {
            ti.step();
        }
        let hi = ti.held_out(&s1);
        assert!((ha - hi).abs() < 0.15 * hi, "{ha} vs internal {hi}");
        // the Gaussians come back in each caller's frame
        let (ga, gb) = (fa.gaussians_out(&ta.g), fb.gaussians_out(&tb.g));
        let mean = |g: &Gaussians| (0..g.n).fold(V3::default(), |s, i| s + V3::from_slice(&g.means[3 * i..3 * i + 3])) * (1.0 / g.n as F);
        let (ma, mb) = (mean(&ga), mean(&gb));
        assert!((ma - s1.centre).len() < 0.3, "{ma:?}");
        assert!((mv(&turn, ma) * 10.0 + shift - mb).len() < 0.3 * 10.0, "{mb:?} vs {:?}", mv(&turn, ma) * 10.0 + shift);
    }

    #[test]
    fn big_pictures_are_cut_square_and_averaged_down() {
        let (w, h) = (300, 200);
        let mut rgba = vec![0u8; 4 * w * h];
        for y in 0..h {
            for x in 0..w {
                let q = 4 * (y * w + x);
                rgba[q] = 200;
                rgba[q + 3] = if x < 150 { 255 } else { 0 };
            }
        }
        let p = Picture { w, h, rgba, to_world: [0.0; 16], fx: 250.0, fy: 250.0, cx: 150.0, cy: 100.0, held: false };
        let (fg, mask, f) = resample(&p, 50);
        assert_eq!(f, (62.5, 62.5, 25.0, 25.0));
        // the square is x 50..250: alpha 1 left of x 150 (output 0..25), 0 right of it
        assert!((mask[10 * 50 + 10] - 1.0).abs() < 1e-6 && mask[10 * 50 + 40] == 0.0);
        assert!((fg[10 * 50 + 10] - 200.0 / 255.0).abs() < 1e-5);
    }
}
