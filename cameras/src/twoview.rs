//! Two-view geometry: the fundamental matrix by RANSAC over the normalised 8-point method (Hartley), inliers by
//! Sampson error (COLMAP's two-view check: 4 px, at least 15 inliers and a quarter of the matches), and the relative
//! pose from an essential matrix for the from-scratch mapper.

use crate::math::{self, Rng, M3, V3};

#[derive(Clone, Debug)]
pub struct TwoViewOptions {
    pub max_error: f64,
    pub min_inliers: usize,
    pub min_inlier_ratio: f64,
    pub max_iters: usize,
    pub confidence: f64,
}

impl Default for TwoViewOptions {
    fn default() -> Self {
        TwoViewOptions { max_error: 4.0, min_inliers: 15, min_inlier_ratio: 0.25, max_iters: 2000, confidence: 0.999 }
    }
}

fn normaliser(p: &[[f64; 2]]) -> M3 {
    let n = p.len() as f64;
    let (mut cx, mut cy) = (0.0, 0.0);
    for q in p {
        cx += q[0];
        cy += q[1];
    }
    cx /= n;
    cy /= n;
    let mut d = 0.0;
    for q in p {
        d += ((q[0] - cx) * (q[0] - cx) + (q[1] - cy) * (q[1] - cy)).sqrt();
    }
    let s = if d > 0.0 { std::f64::consts::SQRT_2 * n / d } else { 1.0 };
    [[s, 0.0, -s * cx], [0.0, s, -s * cy], [0.0, 0.0, 1.0]]
}

fn apply(t: &M3, p: [f64; 2]) -> [f64; 2] {
    [t[0][0] * p[0] + t[0][2], t[1][1] * p[1] + t[1][2]]
}

/// F (x2^T F x1 = 0) from >= 8 correspondences, least squares, rank 2.
pub fn eight_point(x1: &[[f64; 2]], x2: &[[f64; 2]]) -> Option<M3> {
    let t1 = normaliser(x1);
    let t2 = normaliser(x2);
    let mut ata = vec![0.0; 81];
    for (a, b) in x1.iter().zip(x2) {
        let p = apply(&t1, *a);
        let q = apply(&t2, *b);
        let r = [q[0] * p[0], q[0] * p[1], q[0], q[1] * p[0], q[1] * p[1], q[1], p[0], p[1], 1.0];
        for i in 0..9 {
            for j in i..9 {
                ata[i * 9 + j] += r[i] * r[j];
            }
        }
    }
    for i in 0..9 {
        for j in 0..i {
            ata[i * 9 + j] = ata[j * 9 + i];
        }
    }
    let (_, vecs) = math::sym_eigen(&ata, 9);
    let f: M3 = [[vecs[0], vecs[9], vecs[18]], [vecs[27], vecs[36], vecs[45]], [vecs[54], vecs[63], vecs[72]]];
    let (u, s, v) = math::svd3(&f);
    // rank 2: s0 u0 v0^T + s1 u1 v1^T
    let mut f2 = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            f2[i][j] = s[0] * u[i][0] * v[j][0] + s[1] * u[i][1] * v[j][1];
        }
    }
    let out = math::mm(&math::tr(&t2), &math::mm(&f2, &t1));
    if out.iter().flatten().any(|v| !v.is_finite()) {
        return None;
    }
    Some(out)
}

#[inline]
pub fn sampson(f: &M3, a: [f64; 2], b: [f64; 2]) -> f64 {
    let p = [a[0], a[1], 1.0];
    let q = [b[0], b[1], 1.0];
    let fp = math::mv(f, p);
    let ftq = math::mtv(f, q);
    let e = math::dot(q, fp);
    let d = fp[0] * fp[0] + fp[1] * fp[1] + ftq[0] * ftq[0] + ftq[1] * ftq[1];
    if d <= 0.0 {
        return f64::INFINITY;
    }
    e * e / d
}

/// RANSAC for F. -> (F, inlier mask) or None when the pair does not hold (too few inliers).
pub fn verify(x1: &[[f64; 2]], x2: &[[f64; 2]], opt: &TwoViewOptions, seed: u64) -> Option<(M3, Vec<bool>)> {
    let n = x1.len();
    if n < opt.min_inliers.max(8) {
        return None;
    }
    let th = opt.max_error * opt.max_error;
    let mut rng = Rng::new(seed);
    let mut best: Option<(usize, M3)> = None;
    let mut iters = opt.max_iters;
    let mut it = 0;
    let mut sample = Vec::new();
    let (mut s1, mut s2) = (Vec::with_capacity(8), Vec::with_capacity(8));
    while it < iters {
        it += 1;
        rng.sample(n, 8, &mut sample);
        s1.clear();
        s2.clear();
        for &k in &sample {
            s1.push(x1[k]);
            s2.push(x2[k]);
        }
        let f = match eight_point(&s1, &s2) {
            Some(f) => f,
            None => continue,
        };
        let cnt = (0..n).filter(|&k| sampson(&f, x1[k], x2[k]) <= th).count();
        if best.as_ref().map_or(true, |b| cnt > b.0) {
            best = Some((cnt, f));
            let w = cnt as f64 / n as f64;
            let w2 = w * w;
            let w4 = w2 * w2;
            let p = 1.0 - w4 * w4;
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
    let (_, mut f) = best?;
    // refit on the inliers, twice
    let mut inl: Vec<bool> = (0..n).map(|k| sampson(&f, x1[k], x2[k]) <= th).collect();
    for _ in 0..2 {
        let a: Vec<[f64; 2]> = (0..n).filter(|&k| inl[k]).map(|k| x1[k]).collect();
        let b: Vec<[f64; 2]> = (0..n).filter(|&k| inl[k]).map(|k| x2[k]).collect();
        if a.len() < 8 {
            break;
        }
        if let Some(f2) = eight_point(&a, &b) {
            let inl2: Vec<bool> = (0..n).map(|k| sampson(&f2, x1[k], x2[k]) <= th).collect();
            if inl2.iter().filter(|&&v| v).count() >= inl.iter().filter(|&&v| v).count() {
                f = f2;
                inl = inl2;
            } else {
                break;
            }
        }
    }
    let cnt = inl.iter().filter(|&&v| v).count();
    if cnt < opt.min_inliers || (cnt as f64) < opt.min_inlier_ratio * n as f64 {
        return None;
    }
    Some((f, inl))
}

/// The four (R, t) an essential matrix allows (x2 = R x1 + t up to scale), t of unit length.
pub fn decompose_essential(e: &M3) -> Vec<(M3, V3)> {
    let (mut u, _, mut v) = math::svd3(e);
    if math::det(&u) < 0.0 {
        for r in u.iter_mut() {
            r[2] = -r[2];
        }
    }
    if math::det(&v) < 0.0 {
        for r in v.iter_mut() {
            r[2] = -r[2];
        }
    }
    let w: M3 = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    let vt = math::tr(&v);
    let r1 = math::mm(&u, &math::mm(&w, &vt));
    let r2 = math::mm(&u, &math::mm(&math::tr(&w), &vt));
    let t = [u[0][2], u[1][2], u[2][2]];
    let nt = math::scale(t, -1.0);
    vec![(r1, t), (r1, nt), (r2, t), (r2, nt)]
}
