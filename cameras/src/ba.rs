//! Bundle adjustment as c5's `lens_adjust` (tools/car_resolve.py): every frame's pose and focal and every point
//! together, Levenberg-Marquardt with the points eliminated (Schur complement), errors over `huber` px counted
//! linearly (IRLS weights), and priors on log focal:
//!   tie   each frame's within s_frame of its clip's, each clip's within s_clip of one shared focal; the shared focal
//!         free, or within s_shared of a held value (c5: from the second solve on, .05%)
//!   keep  frames a solve before placed: their focal within keep_sigma of that solve's (c5: .5%)
//! c5 minimises the clip and shared focals out of the prior (a dense N x N matrix on the focals); here they stay as
//! unknowns of their own, which has the same minimum and keeps the reduced system sparse.
//! The same damping (lambda times the diagonal, from 1e-4, /3 on success, x6 on failure, stop past 1e4) and the same
//! stop (a relative gain under 1e-7). With no frame fixed, the first frame's pose and its distance to the frame farthest
//! from it hold the gauge.

use crate::geom::Cam;
use crate::clock::now_ms;
use crate::math::{self, V3};
use crate::par;
use crate::sparse::{analyse, BlockChol};

#[derive(Clone, Copy, Debug)]
pub struct Obs {
    pub frame: u32,
    pub point: u32,
    pub uv: [f64; 2],
}

#[derive(Clone, Debug)]
pub struct Tie {
    /// clip index of each frame
    pub clip: Vec<usize>,
    pub n_clips: usize,
    pub s_frame: f64,
    pub s_clip: f64,
    /// (focal px, s_shared): the shared focal held near this
    pub held: Option<(f64, f64)>,
}

#[derive(Clone, Debug)]
pub struct BaOptions {
    pub huber: f64,
    pub iters: usize,
    pub tie: Option<Tie>,
    /// per frame: the focal (px) to keep near, if any
    pub keep: Vec<Option<f64>>,
    pub keep_sigma: f64,
    /// per frame: pose and focal held
    pub fixed: Vec<bool>,
    /// per frame: focal held
    pub fix_focal: Vec<bool>,
    /// with no frame fixed: hold the first frame's pose and its distance to the farthest
    pub gauge: bool,
}

impl BaOptions {
    pub fn new(n: usize) -> Self {
        BaOptions { huber: 2.0, iters: 150, tie: None, keep: vec![None; n], keep_sigma: 0.005, fixed: vec![false; n], fix_focal: vec![false; n], gauge: true }
    }
}

#[derive(Clone, Debug, Default)]
pub struct BaReport {
    pub reproj_px: f64,
    pub iterations: usize,
    pub cost: f64,
    pub observations: usize,
    pub clip_f: Vec<f64>,
    pub shared_f: Option<f64>,
    /// mean error of each point over its valid observations
    pub point_err: Vec<f64>,
    /// error of each observation (NaN where not valid)
    pub obs_err: Vec<f64>,
    pub factor_values: usize,
    /// unknowns in the factor's dense tail
    pub dense_m: usize,
    /// time spent (ms): linearise, reduce (Schur complement), factor (sparse part), factor (dense tail), solve,
    /// step and evaluate
    pub ms: [f64; 6],
}

struct Eval {
    p: Vec<V3>,
    ok: Vec<bool>,
    u: Vec<[f64; 2]>,
    r: Vec<[f64; 2]>,
    e: Vec<f64>,
    cost: f64,
}

fn evaluate(cams: &[Cam], pts: &[V3], obs: &[Obs], huber: f64) -> Eval {
    let m = obs.len();
    let mut p = Vec::with_capacity(m);
    for o in obs {
        let c = &cams[o.frame as usize];
        p.push(c.to_cam(pts[o.point as usize]));
    }
    let mut az: Vec<f64> = p.iter().map(|q| q[2].abs()).collect();
    let med = if az.is_empty() {
        1.0
    } else {
        let k = az.len() / 2;
        let (_, v, _) = az.select_nth_unstable_by(k, |a, b| a.partial_cmp(b).unwrap());
        let hi = *v;
        if az.len() % 2 == 0 {
            let lo = az[..k].iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            0.5 * (lo + hi)
        } else {
            hi
        }
    };
    let mut ok = Vec::with_capacity(m);
    let mut u = Vec::with_capacity(m);
    let mut r = Vec::with_capacity(m);
    let mut e = Vec::with_capacity(m);
    let mut cost = 0.0;
    for (k, o) in obs.iter().enumerate() {
        let c = &cams[o.frame as usize];
        let q = p[k];
        let good = q[2] > 1e-3 * med;
        let z = if good { q[2] } else { 1.0 };
        let uu = [c.f * q[0] / z + c.pp[0], c.f * q[1] / z + c.pp[1]];
        let rr = if good { [uu[0] - o.uv[0], uu[1] - o.uv[1]] } else { [0.0, 0.0] };
        let ee = (rr[0] * rr[0] + rr[1] * rr[1]).sqrt();
        cost += if ee <= huber { ee * ee } else { 2.0 * huber * ee - huber * huber };
        ok.push(good);
        u.push(uu);
        r.push(rr);
        e.push(ee);
    }
    Eval { p, ok, u, r, e, cost }
}

struct Priors<'a> {
    tie: Option<&'a Tie>,
    keep: &'a [Option<f64>],
    keep_w: f64,
    gauge: Option<(usize, f64)>,
}

impl Priors<'_> {
    /// cost of the priors: phi per frame, latents (clips, then shared)
    fn cost(&self, cams: &[Cam], lat: &[f64]) -> f64 {
        let mut s = 0.0;
        if let Some(t) = self.tie {
            let a = 1.0 / (t.s_frame * t.s_frame);
            let b = 1.0 / (t.s_clip * t.s_clip);
            let g = lat[t.n_clips];
            for (i, c) in cams.iter().enumerate() {
                let d = math::ln(c.f) - lat[t.clip[i]];
                s += a * d * d;
            }
            for k in 0..t.n_clips {
                let d = lat[k] - g;
                s += b * d * d;
            }
            if let Some((f0, ss)) = t.held {
                let d = g - math::ln(f0);
                s += d * d / (ss * ss);
            }
        }
        for (i, c) in cams.iter().enumerate() {
            if let Some(kf) = self.keep[i] {
                let d = math::ln(c.f) - math::ln(kf);
                s += self.keep_w * d * d;
            }
        }
        if let Some((k, d0)) = self.gauge {
            let d = math::norm(math::sub(cams[k].c, cams[0].c));
            let res = 1e4 * (d / d0 - 1.0);
            s += res * res;
        }
        s
    }
}

/// Adjust `cams` and `pts` in place. -> the report (mean error over the valid observations, as c5's reproj_px).
pub fn adjust(cams: &mut [Cam], pts: &mut [V3], obs: &[Obs], opt: &BaOptions) -> BaReport {
    let n = cams.len();
    let np = pts.len();
    let huber = opt.huber;
    let mut free = vec![[true; 7]; n];
    for i in 0..n {
        if opt.fixed[i] {
            free[i] = [false; 7];
        }
        if opt.fix_focal[i] {
            free[i][6] = false;
        }
    }
    let mut gauge = None;
    if !opt.fixed.iter().any(|&b| b) && opt.gauge && n > 1 {
        for k in 0..6 {
            free[0][k] = false;
        }
        let mut best = (0usize, 0.0f64);
        for i in 1..n {
            let d = math::norm(math::sub(cams[i].c, cams[0].c));
            if d > best.1 {
                best = (i, d);
            }
        }
        if best.1 > 0.0 {
            gauge = Some(best);
        }
    }
    let tie = opt.tie.as_ref();
    let nc = tie.map_or(0, |t| t.n_clips);
    let nl = if tie.is_some() { nc + 1 } else { 0 };
    let priors = Priors { tie, keep: &opt.keep, keep_w: 1.0 / (opt.keep_sigma * opt.keep_sigma), gauge };
    // latents: each clip's mean log focal, the shared one their mean (or the held value)
    let mut lat = vec![0.0; nl];
    if let Some(t) = tie {
        let mut cnt = vec![0usize; nc];
        for (i, c) in cams.iter().enumerate() {
            lat[t.clip[i]] += math::ln(c.f);
            cnt[t.clip[i]] += 1;
        }
        let mut g = 0.0;
        let mut gc = 0;
        for k in 0..nc {
            if cnt[k] > 0 {
                lat[k] /= cnt[k] as f64;
                g += lat[k];
                gc += 1;
            }
        }
        lat[nc] = match t.held {
            Some((f0, _)) => math::ln(f0),
            None => g / gc.max(1) as f64,
        };
        for k in 0..nc {
            if cnt[k] == 0 {
                lat[k] = lat[nc];
            }
        }
    }
    // observations by point
    let mut pstart = vec![0usize; np + 1];
    for o in obs {
        pstart[o.point as usize + 1] += 1;
    }
    for j in 0..np {
        pstart[j + 1] += pstart[j];
    }
    let mut pobs = vec![0usize; obs.len()];
    {
        let mut fill = pstart.clone();
        for (k, o) in obs.iter().enumerate() {
            let j = o.point as usize;
            pobs[fill[j]] = k;
            fill[j] += 1;
        }
    }
    // pattern: cameras sharing a point, frames to their clip, clips to the shared focal, the gauge pair
    let mut edges = Vec::new();
    for j in 0..np {
        let ks = &pobs[pstart[j]..pstart[j + 1]];
        for a in 0..ks.len() {
            for b in a + 1..ks.len() {
                let (fa, fb) = (obs[ks[a]].frame as usize, obs[ks[b]].frame as usize);
                if fa != fb {
                    edges.push((fa, fb));
                }
            }
        }
    }
    if let Some(t) = tie {
        for i in 0..n {
            edges.push((i, n + t.clip[i]));
        }
        for k in 0..nc {
            edges.push((n + k, n + nc));
        }
    }
    if let Some((k, _)) = gauge {
        edges.push((0, k));
    }
    let point_ids: Vec<usize> = (0..np).collect();
    let nn = n + nl;
    let pat = analyse(nn, &edges);
    drop(edges);
    let dims: Vec<usize> = (0..nn).map(|i| if i < n { 7 } else { 1 }).collect();
    let mut sys = BlockChol::new(pat, dims);
    let size = sys.size();
    let base: Vec<usize> = sys.base.clone();

    // linearisation at the current values
    struct Lin {
        u: Vec<[f64; 49]>,
        v: Vec<[f64; 9]>,
        w: Vec<[f64; 21]>,
        gc: Vec<f64>,
        gp: Vec<[f64; 3]>,
        // latent / prior blocks: (node a, node b, value) entries of H restricted to latent rows, and cam-latent
        lat_h: Vec<(usize, usize, usize, usize, f64)>,
        cost: f64,
    }
    let linearise = |cams: &[Cam], pts: &[V3], lat: &[f64]| -> (Lin, Eval) {
        let ev = evaluate(cams, pts, obs, huber);
        let mut u = vec![[0.0; 49]; n];
        let mut v = vec![[0.0; 9]; np];
        let mut w = vec![[0.0; 21]; obs.len()];
        let mut gc = vec![0.0; size];
        let mut gp = vec![[0.0; 3]; np];
        for (k, o) in obs.iter().enumerate() {
            if !ev.ok[k] {
                continue;
            }
            let i = o.frame as usize;
            let j = o.point as usize;
            let c = &cams[i];
            let p = ev.p[k];
            let z = p[2];
            let f = c.f;
            let e = ev.e[k];
            let wt = if e <= huber { 1.0 } else { huber / e.max(1e-12) };
            let a = [[f / z, 0.0, -f * p[0] / (z * z)], [0.0, f / z, -f * p[1] / (z * z)]];
            let sk = math::skew(p);
            let mut jc = [[0.0; 7]; 2];
            let mut jp = [[0.0; 3]; 2];
            for row in 0..2 {
                for col in 0..3 {
                    // A @ -skew(p)
                    let mut s = 0.0;
                    for t in 0..3 {
                        s -= a[row][t] * sk[t][col];
                    }
                    jc[row][col] = s;
                    // A @ -R ; A @ R
                    let mut s2 = 0.0;
                    for t in 0..3 {
                        s2 += a[row][t] * c.r[t][col];
                    }
                    jc[row][3 + col] = -s2;
                    jp[row][col] = s2;
                }
                jc[row][6] = ev.u[k][row] - c.pp[row];
                for col in 0..7 {
                    if !free[i][col] {
                        jc[row][col] = 0.0;
                    }
                }
            }
            let r = ev.r[k];
            let uu = &mut u[i];
            for x in 0..7 {
                for y in 0..7 {
                    uu[x * 7 + y] += wt * (jc[0][x] * jc[0][y] + jc[1][x] * jc[1][y]);
                }
            }
            let vv = &mut v[j];
            for x in 0..3 {
                for y in 0..3 {
                    vv[x * 3 + y] += wt * (jp[0][x] * jp[0][y] + jp[1][x] * jp[1][y]);
                }
            }
            let ww = &mut w[k];
            for x in 0..7 {
                for y in 0..3 {
                    ww[x * 3 + y] = wt * (jc[0][x] * jp[0][y] + jc[1][x] * jp[1][y]);
                }
            }
            let b = base[i];
            for x in 0..7 {
                gc[b + x] -= wt * (jc[0][x] * r[0] + jc[1][x] * r[1]);
            }
            for x in 0..3 {
                gp[j][x] -= wt * (jp[0][x] * r[0] + jp[1][x] * r[1]);
            }
        }
        // priors
        let mut lat_h = Vec::new();
        if let Some(t) = tie {
            let a = 1.0 / (t.s_frame * t.s_frame);
            let bb = 1.0 / (t.s_clip * t.s_clip);
            let g = lat[nc];
            for i in 0..n {
                let k = t.clip[i];
                let d = math::ln(cams[i].f) - lat[k];
                if free[i][6] {
                    u[i][48] += a;
                    gc[base[i] + 6] -= a * d;
                    lat_h.push((i, 6, n + k, 0, -a));
                }
                lat_h.push((n + k, 0, n + k, 0, a));
                gc[base[n + k]] += a * d;
            }
            for k in 0..nc {
                let d = lat[k] - g;
                lat_h.push((n + k, 0, n + k, 0, bb));
                lat_h.push((n + nc, 0, n + nc, 0, bb));
                lat_h.push((n + k, 0, n + nc, 0, -bb));
                gc[base[n + k]] -= bb * d;
                gc[base[n + nc]] += bb * d;
            }
            if let Some((f0, ss)) = t.held {
                let d = g - math::ln(f0);
                lat_h.push((n + nc, 0, n + nc, 0, 1.0 / (ss * ss)));
                gc[base[n + nc]] -= d / (ss * ss);
            }
        }
        for i in 0..n {
            if let (Some(kf), true) = (opt.keep[i], free[i][6]) {
                let d = math::ln(cams[i].f) - math::ln(kf);
                u[i][48] += priors.keep_w;
                gc[base[i] + 6] -= priors.keep_w * d;
            }
        }
        if let Some((k, d0)) = gauge {
            let dv = math::sub(cams[k].c, cams[0].c);
            let dn = math::norm(dv);
            let res = 1e4 * (dn / d0 - 1.0);
            let jac: Vec<f64> = (0..3).map(|t| 1e4 * dv[t] / dn / d0).collect();
            for x in 0..3 {
                if !free[k][3 + x] {
                    continue;
                }
                gc[base[k] + 3 + x] -= jac[x] * res;
                for y in 0..3 {
                    if free[k][3 + y] {
                        u[k][(3 + x) * 7 + 3 + y] += jac[x] * jac[y];
                    }
                }
            }
        }
        let cost = ev.cost + priors.cost(cams, lat);
        (Lin { u, v, w, gc, gp, lat_h, cost }, ev)
    };

    // reduced system at damping lam -> (rhs, Vd^-1 per point) or None (not positive definite)
    let reduce = |sys: &mut BlockChol, lin: &Lin, lam: f64| -> Option<(Vec<f64>, Vec<[f64; 9]>)> {
        sys.clear();
        let mut rhs = lin.gc.clone();
        // cameras
        for i in 0..n {
            let mut blk = lin.u[i];
            for d in 0..7 {
                blk[d * 7 + d] += lam * lin.u[i][d * 7 + d];
            }
            sys.add(i, i, &blk);
        }
        // latents (damped on their own diagonal)
        let mut ldiag = vec![0.0; nl];
        for &(a, ia, b, ib, v) in &lin.lat_h {
            if a >= n && a == b {
                ldiag[a - n] += v;
            }
            if a < n {
                // cross block camera a (index ia) with latent b
                let mut blk = [0.0; 7];
                blk[ia] = v;
                sys.add(a, b, &blk);
            } else {
                sys.add(a, b, &[v]);
                let _ = (ia, ib);
            }
        }
        for k in 0..nl {
            sys.add_diag(n + k, 0, lam * ldiag[k]);
        }
        // points eliminated: each point's Vd^-1 and T_a = W_a Vd^-1 (7x3) per observation, on threads
        let per: Vec<Option<([f64; 9], Vec<[f64; 21]>)>> = par::map(&point_ids, |&j| {
            let v = &lin.v[j];
            let m = [
                [v[0] * (1.0 + lam) + 1e-9, v[1], v[2]],
                [v[3], v[4] * (1.0 + lam) + 1e-9, v[5]],
                [v[6], v[7], v[8] * (1.0 + lam) + 1e-9],
            ];
            let vi = math::inv3(&m)?;
            let flat = [vi[0][0], vi[0][1], vi[0][2], vi[1][0], vi[1][1], vi[1][2], vi[2][0], vi[2][1], vi[2][2]];
            let ts = pobs[pstart[j]..pstart[j + 1]]
                .iter()
                .map(|&k| {
                    let w = &lin.w[k];
                    let mut t = [0.0; 21];
                    for x in 0..7 {
                        for y in 0..3 {
                            t[x * 3 + y] = w[x * 3] * flat[y] + w[x * 3 + 1] * flat[3 + y] + w[x * 3 + 2] * flat[6 + y];
                        }
                    }
                    t
                })
                .collect();
            Some((flat, ts))
        });
        let mut vinv = Vec::with_capacity(np);
        let mut ts_all = Vec::with_capacity(np);
        for p in per {
            let (vi, ts) = p?;
            vinv.push(vi);
            ts_all.push(ts);
        }
        // the right-hand side, point by point
        for j in 0..np {
            let g = lin.gp[j];
            for (a, &ka) in pobs[pstart[j]..pstart[j + 1]].iter().enumerate() {
                let ta = &ts_all[j][a];
                let ba = base[obs[ka].frame as usize];
                for x in 0..7 {
                    rhs[ba + x] -= ta[x * 3] * g[0] + ta[x * 3 + 1] * g[1] + ta[x * 3 + 2] * g[2];
                }
            }
        }
        // the camera blocks -T_a W_b^T, point by point (each thread adds the blocks whose storage it owns)
        sys.add_parallel(|owns, add| {
            for j in 0..np {
                let ks = &pobs[pstart[j]..pstart[j + 1]];
                for (a, &ka) in ks.iter().enumerate() {
                    let fa = obs[ka].frame as usize;
                    let ta = &ts_all[j][a];
                    for &kb in &ks[a..] {
                        let fb = obs[kb].frame as usize;
                        if !owns(fa, fb) {
                            continue;
                        }
                        let wb = &lin.w[kb];
                        let mut blk = [0.0; 49];
                        for x in 0..7 {
                            for y in 0..7 {
                                blk[x * 7 + y] = -(ta[x * 3] * wb[y * 3] + ta[x * 3 + 1] * wb[y * 3 + 1] + ta[x * 3 + 2] * wb[y * 3 + 2]);
                            }
                        }
                        add(fa, fb, &blk);
                    }
                }
            }
        });
        // fixed unknowns (and free ones nothing informs): identity rows
        for i in 0..n {
            for d in 0..7 {
                if !free[i][d] || !(lin.u[i][d * 7 + d] > 0.0) {
                    sys.pin(i, d);
                    rhs[base[i] + d] = 0.0;
                }
            }
        }
        Some((rhs, vinv))
    };

    let step = |cams: &[Cam], pts: &[V3], lat: &[f64], dx: &[f64], vinv: &[[f64; 9]], lin: &Lin, base: &[usize]| -> (Vec<Cam>, Vec<V3>, Vec<f64>) {
        let mut c2 = cams.to_vec();
        for i in 0..n {
            let b = base[i];
            let d = &dx[b..b + 7];
            c2[i].r = math::mm(&math::rot([d[0], d[1], d[2]]), &cams[i].r);
            c2[i].c = math::add(cams[i].c, [d[3], d[4], d[5]]);
            c2[i].f = cams[i].f * math::exp(d[6]);
        }
        let mut p2 = pts.to_vec();
        for j in 0..np {
            let mut g = lin.gp[j];
            for &k in &pobs[pstart[j]..pstart[j + 1]] {
                let b = base[obs[k].frame as usize];
                let w = &lin.w[k];
                for y in 0..3 {
                    let mut s = 0.0;
                    for x in 0..7 {
                        s += w[x * 3 + y] * dx[b + x];
                    }
                    g[y] -= s;
                }
            }
            let vi = &vinv[j];
            let d = [
                vi[0] * g[0] + vi[1] * g[1] + vi[2] * g[2],
                vi[3] * g[0] + vi[4] * g[1] + vi[5] * g[2],
                vi[6] * g[0] + vi[7] * g[1] + vi[8] * g[2],
            ];
            p2[j] = math::add(pts[j], d);
        }
        let mut l2 = lat.to_vec();
        for k in 0..nl {
            l2[k] += dx[base[n + k]];
        }
        (c2, p2, l2)
    };

    let mut ms = [0.0f64; 6];
    let mut lam = 1e-4;
    let mut it = 0;
    let t = now_ms();
    let (mut lin, _) = linearise(cams, pts, &lat);
    ms[0] += now_ms() - t;
    let mut cost = lin.cost;
    let mut factor_values = 0;
    for k in 1..=opt.iters {
        it = k;
        let t = now_ms();
        let reduced = reduce(&mut sys, &lin, lam);
        ms[1] += now_ms() - t;
        let solved = reduced.and_then(|(rhs, vinv)| {
            let ok = sys.factor();
            let (a, b) = sys.factor_ms;
            ms[2] += a;
            ms[3] += b;
            if ok {
                let t = now_ms();
                let mut x = rhs;
                sys.solve(&mut x);
                ms[4] += now_ms() - t;
                Some((x, vinv))
            } else {
                None
            }
        });
        factor_values = factor_values.max(sys.stored());
        let accepted = match solved {
            Some((dx, vinv)) if dx.iter().all(|v| v.is_finite()) => {
                let t = now_ms();
                let (c2, p2, l2) = step(cams, pts, &lat, &dx, &vinv, &lin, &base);
                let ev2 = evaluate(&c2, &p2, obs, huber);
                let cost2 = ev2.cost + priors.cost(&c2, &l2);
                ms[5] += now_ms() - t;
                if cost2 < cost {
                    let done = (cost - cost2) < 1e-7 * cost;
                    cams.copy_from_slice(&c2);
                    pts.copy_from_slice(&p2);
                    lat = l2;
                    lam = (lam / 3.0).max(1e-7);
                    let t = now_ms();
                    let (l, _) = linearise(cams, pts, &lat);
                    ms[0] += now_ms() - t;
                    lin = l;
                    cost = lin.cost;
                    if done {
                        break;
                    }
                    true
                } else {
                    false
                }
            }
            _ => false,
        };
        if !accepted {
            lam *= 6.0;
            if lam > 1e4 {
                break;
            }
        }
    }
    let _ = size;
    let ev = evaluate(cams, pts, obs, huber);
    let mut sum = 0.0;
    let mut cnt = 0usize;
    let mut pe = vec![0.0; np];
    let mut pc = vec![0usize; np];
    let mut oe = vec![f64::NAN; obs.len()];
    for (k, o) in obs.iter().enumerate() {
        if ev.ok[k] {
            sum += ev.e[k];
            cnt += 1;
            pe[o.point as usize] += ev.e[k];
            pc[o.point as usize] += 1;
            oe[k] = ev.e[k];
        }
    }
    for j in 0..np {
        pe[j] = if pc[j] > 0 { pe[j] / pc[j] as f64 } else { f64::INFINITY };
    }
    let (clip_f, shared_f) = match tie {
        Some(_) => (lat[..nc].iter().map(|&x| math::exp(x)).collect(), Some(math::exp(lat[nc]))),
        None => (vec![], None),
    };
    BaReport {
        reproj_px: if cnt > 0 { sum / cnt as f64 } else { f64::NAN },
        iterations: it,
        cost: ev.cost + priors.cost(cams, &lat),
        observations: cnt,
        clip_f,
        shared_f,
        point_err: pe,
        obs_err: oe,
        factor_values,
        dense_m: sys.shape().1,
        ms,
    }
}
