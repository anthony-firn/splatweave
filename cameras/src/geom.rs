//! Cameras (COLMAP's SIMPLE_PINHOLE: one focal, a fixed principal point) and points triangulated from known cameras
//! with a RANSAC over a point's candidate observations.

use crate::math::{self, Rng, M3, V3};

/// A pinhole camera: r takes world to camera (x right, y down, z forward), c is its centre, f the focal (px), pp the
/// principal point (COLMAP's convention: the top-left pixel's centre is (0.5, 0.5)).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cam {
    pub r: M3,
    pub c: V3,
    pub f: f64,
    pub pp: [f64; 2],
}

impl Cam {
    /// From a camera-to-world 4 x 4 pose and K (world.json's layout).
    pub fn from_pose(pose: &[[f64; 4]; 4], k: &[[f64; 3]; 3]) -> Cam {
        let r = [[pose[0][0], pose[1][0], pose[2][0]], [pose[0][1], pose[1][1], pose[2][1]], [pose[0][2], pose[1][2], pose[2][2]]];
        Cam { r, c: [pose[0][3], pose[1][3], pose[2][3]], f: k[0][0], pp: [k[0][2], k[1][2]] }
    }
    pub fn pose(&self) -> [[f64; 4]; 4] {
        let rt = math::tr(&self.r);
        [[rt[0][0], rt[0][1], rt[0][2], self.c[0]], [rt[1][0], rt[1][1], rt[1][2], self.c[1]], [rt[2][0], rt[2][1], rt[2][2], self.c[2]], [0.0, 0.0, 0.0, 1.0]]
    }
    pub fn k(&self) -> [[f64; 3]; 3] {
        [[self.f, 0.0, self.pp[0]], [0.0, self.f, self.pp[1]], [0.0, 0.0, 1.0]]
    }
    #[inline]
    pub fn to_cam(&self, x: V3) -> V3 {
        math::mv(&self.r, math::sub(x, self.c))
    }
    #[inline]
    pub fn project(&self, x: V3) -> Option<[f64; 2]> {
        let p = self.to_cam(x);
        if p[2] <= 1e-9 {
            return None;
        }
        Some([self.f * p[0] / p[2] + self.pp[0], self.f * p[1] / p[2] + self.pp[1]])
    }
    /// unit ray in camera coordinates through pixel uv
    #[inline]
    pub fn ray_cam(&self, uv: [f64; 2]) -> V3 {
        math::unit([(uv[0] - self.pp[0]) / self.f, (uv[1] - self.pp[1]) / self.f, 1.0])
    }
    /// unit ray in world coordinates through pixel uv
    #[inline]
    pub fn ray_world(&self, uv: [f64; 2]) -> V3 {
        math::mtv(&self.r, self.ray_cam(uv))
    }
    /// the viewing direction (optical axis) in world coordinates
    pub fn axis(&self) -> V3 {
        self.r[2]
    }
}

/// Linear triangulation from unit world rays (least squares on the lines), then Gauss-Newton on reprojection error.
pub fn triangulate(cams: &[Cam], uv: &[[f64; 2]]) -> Option<V3> {
    // closest point to the rays
    let mut a = [[0.0; 3]; 3];
    let mut b = [0.0; 3];
    for (c, q) in cams.iter().zip(uv) {
        let d = c.ray_world(*q);
        for i in 0..3 {
            for j in 0..3 {
                let p = (if i == j { 1.0 } else { 0.0 }) - d[i] * d[j];
                a[i][j] += p;
                b[i] += p * c.c[j];
            }
        }
    }
    let ai = math::inv3(&a)?;
    let mut x = math::mv(&ai, b);
    // Gauss-Newton on pixel error
    for _ in 0..8 {
        let mut h = [[0.0; 3]; 3];
        let mut g = [0.0; 3];
        for (c, q) in cams.iter().zip(uv) {
            let p = c.to_cam(x);
            if p[2] <= 1e-9 {
                return None;
            }
            let z = p[2];
            let u = [c.f * p[0] / z + c.pp[0], c.f * p[1] / z + c.pp[1]];
            let r = [u[0] - q[0], u[1] - q[1]];
            let jp = [[c.f / z, 0.0, -c.f * p[0] / (z * z)], [0.0, c.f / z, -c.f * p[1] / (z * z)]];
            // d p / d x = R
            let mut j = [[0.0; 3]; 2];
            for k in 0..2 {
                for l in 0..3 {
                    j[k][l] = jp[k][0] * c.r[0][l] + jp[k][1] * c.r[1][l] + jp[k][2] * c.r[2][l];
                }
            }
            for k in 0..3 {
                for l in 0..3 {
                    h[k][l] += j[0][k] * j[0][l] + j[1][k] * j[1][l];
                }
                g[k] -= j[0][k] * r[0] + j[1][k] * r[1];
            }
        }
        let hi = math::inv3(&h)?;
        let dx = math::mv(&hi, g);
        x = math::add(x, dx);
        if math::norm(dx) < 1e-10 * (1.0 + math::norm(x)) {
            break;
        }
    }
    if x.iter().any(|v| !v.is_finite()) {
        return None;
    }
    Some(x)
}

/// The angle (degrees) at x between the rays to two camera centres.
pub fn tri_angle(a: V3, b: V3, x: V3) -> f64 {
    let u = math::unit(math::sub(a, x));
    let v = math::unit(math::sub(b, x));
    math::acos(math::dot(u, v)).to_degrees()
}

#[derive(Clone, Debug)]
pub struct TriOptions {
    pub max_error: f64,
    pub min_angle: f64,
    pub trials: usize,
}

impl Default for TriOptions {
    fn default() -> Self {
        TriOptions { max_error: 4.0, min_angle: 1.5, trials: 40 }
    }
}

/// A track's point from the observations whose frames have cameras: RANSAC over pairs of observations, then a refit on
/// the inliers. -> (point, inlier mask over `obs`) when at least two agree and their widest angle reaches min_angle.
pub fn triangulate_track(cams: &[Cam], obs: &[(usize, [f64; 2])], opt: &TriOptions, seed: u64) -> Option<(V3, Vec<bool>)> {
    let m = obs.len();
    if m < 2 {
        return None;
    }
    let th = opt.max_error * opt.max_error;
    let score = |x: V3| -> (usize, Vec<bool>) {
        let mut cnt = 0;
        let v: Vec<bool> = obs
            .iter()
            .map(|(f, q)| {
                let ok = cams[*f].project(x).map_or(false, |u| (u[0] - q[0]) * (u[0] - q[0]) + (u[1] - q[1]) * (u[1] - q[1]) <= th);
                cnt += ok as usize;
                ok
            })
            .collect();
        (cnt, v)
    };
    let mut cand: Vec<(usize, usize)> = Vec::new();
    for a in 0..m {
        for b in a + 1..m {
            cand.push((a, b));
        }
    }
    if cand.len() > opt.trials {
        let mut rng = Rng::new(seed);
        for i in 0..opt.trials {
            let j = i + rng.below(cand.len() - i);
            cand.swap(i, j);
        }
        cand.truncate(opt.trials);
    }
    let mut best: Option<(usize, Vec<bool>)> = None;
    for (a, b) in cand {
        let (fa, qa) = obs[a];
        let (fb, qb) = obs[b];
        let x = match triangulate(&[cams[fa], cams[fb]], &[qa, qb]) {
            Some(x) => x,
            None => continue,
        };
        if tri_angle(cams[fa].c, cams[fb].c, x) < opt.min_angle {
            continue;
        }
        let (cnt, v) = score(x);
        if cnt >= 2 && best.as_ref().map_or(true, |b| cnt > b.0) {
            best = Some((cnt, v));
            if cnt == m {
                break;
            }
        }
    }
    let (_, mut inl) = best?;
    let mut x = None;
    for _ in 0..2 {
        let cs: Vec<Cam> = (0..m).filter(|&k| inl[k]).map(|k| cams[obs[k].0]).collect();
        let qs: Vec<[f64; 2]> = (0..m).filter(|&k| inl[k]).map(|k| obs[k].1).collect();
        let x2 = triangulate(&cs, &qs)?;
        let (cnt, v) = score(x2);
        if cnt < 2 {
            break;
        }
        x = Some(x2);
        if v == inl {
            break;
        }
        inl = v;
    }
    let x = x?;
    // widest angle among inliers
    let idx: Vec<usize> = (0..m).filter(|&k| inl[k]).collect();
    let mut widest: f64 = 0.0;
    for (i, &a) in idx.iter().enumerate() {
        for &b in &idx[i + 1..] {
            widest = widest.max(tri_angle(cams[obs[a].0].c, cams[obs[b].0].c, x));
        }
    }
    if widest < opt.min_angle || idx.len() < 2 {
        return None;
    }
    Some((x, inl))
}
