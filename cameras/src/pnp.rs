//! Absolute pose: P3P (Grunert's quartic, its coefficients built by polynomial arithmetic, its roots by
//! Durand-Kerner), the pose from the three camera-frame points by Horn's method, RANSAC over it, and a Gauss-Newton
//! refinement of the pose on the inliers. The lens is known (a placed clip's lens, as c5 places frames).

use crate::geom::Cam;
use crate::math::{self, Rng, M3, V3};

fn pmul(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut o = vec![0.0; a.len() + b.len() - 1];
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            o[i + j] += x * y;
        }
    }
    o
}
fn padd(a: &[f64], b: &[f64]) -> Vec<f64> {
    let n = a.len().max(b.len());
    (0..n).map(|i| a.get(i).copied().unwrap_or(0.0) + b.get(i).copied().unwrap_or(0.0)).collect()
}
fn pscale(a: &[f64], s: f64) -> Vec<f64> {
    a.iter().map(|x| x * s).collect()
}
fn peval(a: &[f64], x: f64) -> f64 {
    a.iter().rev().fold(0.0, |acc, c| acc * x + c)
}

/// Real roots of the polynomial (coefficients lowest first).
pub fn real_roots(p: &[f64]) -> Vec<f64> {
    let mut c: Vec<f64> = p.to_vec();
    let scale = c.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    if scale == 0.0 {
        return vec![];
    }
    while c.len() > 1 && c.last().unwrap().abs() <= 1e-14 * scale {
        c.pop();
    }
    let deg = c.len() - 1;
    if deg == 0 {
        return vec![];
    }
    let lead = *c.last().unwrap();
    let a: Vec<f64> = c.iter().map(|v| v / lead).collect();
    if deg == 1 {
        return vec![-a[0]];
    }
    // Durand-Kerner on the monic polynomial
    let bound = 1.0 + a[..deg].iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let mut z: Vec<(f64, f64)> = (0..deg)
        .map(|k| {
            let t = 2.0 * std::f64::consts::PI * k as f64 / deg as f64 + 0.4;
            (bound * math::cos(t), bound * math::sin(t))
        })
        .collect();
    let cmul = |x: (f64, f64), y: (f64, f64)| (x.0 * y.0 - x.1 * y.1, x.0 * y.1 + x.1 * y.0);
    let cdiv = |x: (f64, f64), y: (f64, f64)| {
        let d = y.0 * y.0 + y.1 * y.1;
        ((x.0 * y.0 + x.1 * y.1) / d, (x.1 * y.0 - x.0 * y.1) / d)
    };
    for _ in 0..200 {
        let mut moved = 0.0f64;
        for i in 0..deg {
            // p(z_i)
            let mut v = (1.0, 0.0);
            for k in (0..deg).rev() {
                v = cmul(v, z[i]);
                v.0 += a[k];
            }
            let mut den = (1.0, 0.0);
            for j in 0..deg {
                if j != i {
                    den = cmul(den, (z[i].0 - z[j].0, z[i].1 - z[j].1));
                }
            }
            if den.0 == 0.0 && den.1 == 0.0 {
                den = (1e-12, 0.0);
            }
            let d = cdiv(v, den);
            z[i] = (z[i].0 - d.0, z[i].1 - d.1);
            moved = moved.max(d.0.abs() + d.1.abs());
        }
        if moved < 1e-14 * bound {
            break;
        }
    }
    let mut out = Vec::new();
    for (re, im) in z {
        if im.abs() <= 1e-6 * (1.0 + re.abs()) {
            // polish with Newton on the real polynomial
            let mut x = re;
            let d: Vec<f64> = (1..=deg).map(|k| a[k] * k as f64).collect();
            for _ in 0..5 {
                let fx = peval(&a, x);
                let dx = peval(&d, x);
                if dx == 0.0 {
                    break;
                }
                x -= fx / dx;
            }
            out.push(x);
        }
    }
    out
}

/// P3P: world points x (3), unit bearings j (3, camera frame). -> candidate (R world->camera, t) with p = R x + t.
pub fn p3p(x: &[V3; 3], j: &[V3; 3]) -> Vec<(M3, V3)> {
    let cos_a = math::dot(j[1], j[2]);
    let cos_b = math::dot(j[0], j[2]);
    let cos_g = math::dot(j[0], j[1]);
    let a2 = math::dot(math::sub(x[1], x[2]), math::sub(x[1], x[2]));
    let b2 = math::dot(math::sub(x[0], x[2]), math::sub(x[0], x[2]));
    let c2 = math::dot(math::sub(x[0], x[1]), math::sub(x[0], x[1]));
    if b2 < 1e-20 || a2 < 1e-20 || c2 < 1e-20 {
        return vec![];
    }
    let k1 = (a2 - c2) / b2;
    let q = [1.0, -2.0 * cos_b, 1.0]; // 1 + v^2 - 2 v cos_b
    let nn = [k1 + 1.0, -2.0 * k1 * cos_b, k1 - 1.0];
    let dd = [2.0 * cos_g, -2.0 * cos_a];
    let d2 = pmul(&dd, &dd);
    let n2 = pmul(&nn, &nn);
    let nd = pmul(&nn, &dd);
    let qd2 = pmul(&q, &d2);
    let poly = padd(&padd(&d2, &n2), &padd(&pscale(&nd, -2.0 * cos_g), &pscale(&qd2, -c2 / b2)));
    let mut out = Vec::new();
    for v in real_roots(&poly) {
        if !(v > 0.0) {
            continue;
        }
        let dv = peval(&dd, v);
        if dv.abs() < 1e-12 {
            continue;
        }
        let u = peval(&nn, v) / dv;
        if !(u > 0.0) {
            continue;
        }
        let qv = peval(&q, v);
        if !(qv > 0.0) {
            continue;
        }
        let s1 = (b2 / qv).sqrt();
        let s = [s1, u * s1, v * s1];
        let p: Vec<V3> = (0..3).map(|i| math::scale(j[i], s[i])).collect();
        if let Some((r, t)) = absolute_orientation(&p, x) {
            out.push((r, t));
        }
    }
    out
}

/// R, t with p_i = R x_i + t (least squares; Horn).
pub fn absolute_orientation(p: &[V3], x: &[V3]) -> Option<(M3, V3)> {
    let n = p.len() as f64;
    let mut pc = [0.0; 3];
    let mut xc = [0.0; 3];
    for i in 0..p.len() {
        pc = math::add(pc, p[i]);
        xc = math::add(xc, x[i]);
    }
    pc = math::scale(pc, 1.0 / n);
    xc = math::scale(xc, 1.0 / n);
    let mut m = [[0.0; 3]; 3];
    for i in 0..p.len() {
        let a = math::sub(p[i], pc);
        let b = math::sub(x[i], xc);
        for r in 0..3 {
            for c in 0..3 {
                m[r][c] += a[r] * b[c];
            }
        }
    }
    let r = math::nearest_rotation(&m);
    if r.iter().flatten().any(|v| !v.is_finite()) {
        return None;
    }
    let t = math::sub(pc, math::mv(&r, xc));
    Some((r, t))
}

#[derive(Clone, Debug)]
pub struct PnpOptions {
    pub max_error: f64,
    pub min_inliers: usize,
    pub min_inlier_ratio: f64,
    pub max_iters: usize,
    pub confidence: f64,
}

impl Default for PnpOptions {
    fn default() -> Self {
        // COLMAP's absolute pose defaults, with c5's 15 inliers
        PnpOptions { max_error: 12.0, min_inliers: 15, min_inlier_ratio: 0.25, max_iters: 10000, confidence: 0.9999 }
    }
}

fn reproj2(cam: &Cam, x: V3, uv: [f64; 2]) -> f64 {
    match cam.project(x) {
        Some(u) => (u[0] - uv[0]) * (u[0] - uv[0]) + (u[1] - uv[1]) * (u[1] - uv[1]),
        None => f64::INFINITY,
    }
}

/// Pose of a camera of focal f (principal point pp) from 2D-3D correspondences. -> (camera, inlier mask).
pub fn pnp_ransac(xs: &[V3], uv: &[[f64; 2]], f: f64, pp: [f64; 2], opt: &PnpOptions, seed: u64) -> Option<(Cam, Vec<bool>)> {
    let n = xs.len();
    if n < opt.min_inliers.max(4) {
        return None;
    }
    let th = opt.max_error * opt.max_error;
    let base = Cam { r: math::eye(), c: [0.0; 3], f, pp };
    let bear: Vec<V3> = uv.iter().map(|q| base.ray_cam(*q)).collect();
    let mut rng = Rng::new(seed);
    let mut best: Option<(usize, Cam)> = None;
    let mut iters = opt.max_iters;
    let mut it = 0;
    let mut sample = Vec::new();
    while it < iters {
        it += 1;
        rng.sample(n, 3, &mut sample);
        let x3 = [xs[sample[0]], xs[sample[1]], xs[sample[2]]];
        let j3 = [bear[sample[0]], bear[sample[1]], bear[sample[2]]];
        for (r, t) in p3p(&x3, &j3) {
            let c = math::scale(math::mtv(&r, t), -1.0);
            let cam = Cam { r, c, f, pp };
            let cnt = (0..n).filter(|&k| reproj2(&cam, xs[k], uv[k]) <= th).count();
            if best.as_ref().map_or(true, |b| cnt > b.0) {
                best = Some((cnt, cam));
                let w = cnt as f64 / n as f64;
                let p = 1.0 - w * w * w;
                if p <= 1e-12 {
                    iters = it;
                } else {
                    let need = (math::ln(1.0 - opt.confidence) / math::ln(p)).ceil();
                    if need.is_finite() && (need as usize) < iters {
                        iters = (need as usize).max(it);
                    }
                }
            }
        }
    }
    let (_, mut cam) = best?;
    let mut inl: Vec<bool> = (0..n).map(|k| reproj2(&cam, xs[k], uv[k]) <= th).collect();
    for _ in 0..3 {
        let idx: Vec<usize> = (0..n).filter(|&k| inl[k]).collect();
        let xi: Vec<V3> = idx.iter().map(|&k| xs[k]).collect();
        let ui: Vec<[f64; 2]> = idx.iter().map(|&k| uv[k]).collect();
        cam = refine_pose(&cam, &xi, &ui, 2.0, 20);
        let inl2: Vec<bool> = (0..n).map(|k| reproj2(&cam, xs[k], uv[k]) <= th).collect();
        if inl2 == inl {
            break;
        }
        inl = inl2;
    }
    let cnt = inl.iter().filter(|&&v| v).count();
    if cnt < opt.min_inliers || (cnt as f64) < opt.min_inlier_ratio * n as f64 {
        return None;
    }
    Some((cam, inl))
}

/// Gauss-Newton on the pose (rotation and centre; focal held), Huber at `huber` px.
pub fn refine_pose(cam: &Cam, xs: &[V3], uv: &[[f64; 2]], huber: f64, iters: usize) -> Cam {
    let mut c = *cam;
    let cost = |c: &Cam| -> f64 {
        xs.iter()
            .zip(uv)
            .map(|(x, q)| {
                let e = reproj2(c, *x, *q).sqrt();
                if e <= huber {
                    e * e
                } else {
                    2.0 * huber * e - huber * huber
                }
            })
            .sum()
    };
    let mut cur = cost(&c);
    let mut lam = 1e-4;
    for _ in 0..iters {
        let mut h = [0.0; 36];
        let mut g = [0.0; 6];
        for (x, q) in xs.iter().zip(uv) {
            let p = c.to_cam(*x);
            if p[2] <= 1e-9 {
                continue;
            }
            let z = p[2];
            let u = [c.f * p[0] / z + c.pp[0], c.f * p[1] / z + c.pp[1]];
            let r = [u[0] - q[0], u[1] - q[1]];
            let e = (r[0] * r[0] + r[1] * r[1]).sqrt();
            let w = if e <= huber { 1.0 } else { huber / e };
            let a = [[c.f / z, 0.0, -c.f * p[0] / (z * z)], [0.0, c.f / z, -c.f * p[1] / (z * z)]];
            let sk = math::skew(p);
            let mut j = [[0.0; 6]; 2];
            for row in 0..2 {
                for col in 0..3 {
                    let mut s = 0.0;
                    let mut s2 = 0.0;
                    for t in 0..3 {
                        s -= a[row][t] * sk[t][col];
                        s2 += a[row][t] * c.r[t][col];
                    }
                    j[row][col] = s;
                    j[row][3 + col] = -s2;
                }
            }
            for x_ in 0..6 {
                for y_ in 0..6 {
                    h[x_ * 6 + y_] += w * (j[0][x_] * j[0][y_] + j[1][x_] * j[1][y_]);
                }
                g[x_] -= w * (j[0][x_] * r[0] + j[1][x_] * r[1]);
            }
        }
        let mut done = false;
        for _ in 0..10 {
            let mut hd = h;
            for d in 0..6 {
                hd[d * 6 + d] += lam * h[d * 6 + d] + 1e-12;
            }
            let dx = match math::chol_solve(&hd, &g, 6) {
                Some(v) => v,
                None => {
                    lam *= 10.0;
                    continue;
                }
            };
            let c2 = Cam { r: math::mm(&math::rot([dx[0], dx[1], dx[2]]), &c.r), c: math::add(c.c, [dx[3], dx[4], dx[5]]), ..c };
            let n2 = cost(&c2);
            if n2 < cur {
                done = (cur - n2) < 1e-10 * cur;
                c = c2;
                cur = n2;
                lam = (lam / 3.0).max(1e-9);
                break;
            }
            lam *= 6.0;
        }
        if done || lam > 1e6 {
            break;
        }
    }
    c
}
