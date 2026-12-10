//! Differentiable EWA splatting on the CPU: each Gaussian projected to a 2D ellipse, the ellipses binned to
//! 16x16 tiles in depth order, every pixel composited front to back; and the exact backward pass of all of it
//! (to means, log-scales, quaternions, opacity, colour of SH degree 0 and 1, and the camera).
//!
//! Follows the original 3D Gaussian splatting rasteriser (Kerbl et al. 2023) and gsplat in its conventions:
//! a 0.3 pixel blur added to every 2D covariance, alpha capped at 0.99, contributions under 1/255 skipped,
//! a pixel finished once its transmittance would fall under 1e-4, colour = SH + 0.5 clamped at 0.

use crate::geom::*;
use crate::num::*;

pub const SH_C0: F = 0.282_094_8;
pub const SH_C1: F = 0.488_602_5;
pub const TILE: usize = 8;
pub const NEAR: F = 0.05;
pub const BLUR: F = 0.3;
pub const ALPHA_MAX: F = 0.99;
pub const T_MIN: F = 1e-4;

/// The Gaussians, one array per parameter group (each Gaussian's values next to each other).
#[derive(Clone, Debug)]
pub struct Gaussians {
    pub n: usize,
    pub sh_deg: usize,
    pub means: Vec<F>,
    pub log_scales: Vec<F>,
    /// (w, x, y, z), not necessarily of unit length.
    pub quats: Vec<F>,
    /// Opacity before the sigmoid.
    pub opac: Vec<F>,
    /// Colour, SH degree 0 (r, g, b).
    pub sh0: Vec<F>,
    /// SH degree 1: three coefficients of (r, g, b) each, in the order of the basis (-y, z, -x).
    pub sh1: Vec<F>,
}

impl Gaussians {
    pub fn new(n: usize, sh_deg: usize) -> Self {
        let mut quats = vec![0.0; 4 * n];
        for i in 0..n {
            quats[4 * i] = 1.0;
        }
        Gaussians { n, sh_deg, means: vec![0.0; 3 * n], log_scales: vec![0.0; 3 * n], quats, opac: vec![0.0; n], sh0: vec![0.0; 3 * n], sh1: vec![0.0; 9 * n] }
    }
}

/// Gradients in the same layout, plus the camera's (a small motion in its own frame: rotation w, shift v).
#[derive(Clone, Debug)]
pub struct Grads {
    pub means: Vec<F>,
    pub log_scales: Vec<F>,
    pub quats: Vec<F>,
    pub opac: Vec<F>,
    pub sh0: Vec<F>,
    pub sh1: Vec<F>,
    pub cam_w: V3,
    pub cam_v: V3,
}

impl Grads {
    pub fn new(n: usize) -> Self {
        Grads {
            means: vec![0.0; 3 * n],
            log_scales: vec![0.0; 3 * n],
            quats: vec![0.0; 4 * n],
            opac: vec![0.0; n],
            sh0: vec![0.0; 3 * n],
            sh1: vec![0.0; 9 * n],
            cam_w: V3::default(),
            cam_v: V3::default(),
        }
    }
    pub fn zero(&mut self) {
        for v in [&mut self.means, &mut self.log_scales, &mut self.quats, &mut self.opac, &mut self.sh0, &mut self.sh1] {
            v.iter_mut().for_each(|x| *x = 0.0);
        }
        self.cam_w = V3::default();
        self.cam_v = V3::default();
    }
}

/// Everything one Gaussian's projection computes; recomputed in the backward pass.
struct Proj {
    p: V3,
    qn: [F; 4],
    qlen: F,
    rq: M3,
    s: [F; 3],
    m: M3,
    sc: M3,
    j: [[F; 3]; 2],
    clamp: [Option<F>; 2],
    conic: [F; 3],
    u: F,
    v: F,
    dir: V3,
    dlen: F,
    col_raw: [F; 3],
    op: F,
    det: F,
    cov2: [F; 3],
}

fn project(g: &Gaussians, i: usize, cam: &Camera, campos: V3) -> Option<Proj> {
    let mu = V3::from_slice(&g.means[3 * i..3 * i + 3]);
    let p = mv(&cam.r, mu) + cam.t;
    if p.z < NEAR {
        return None;
    }
    let q = &g.quats[4 * i..4 * i + 4];
    let qlen = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt().max(1e-12);
    let qn = [q[0] / qlen, q[1] / qlen, q[2] / qlen, q[3] / qlen];
    let rq = quat_mat(qn);
    let ls = &g.log_scales[3 * i..3 * i + 3];
    let s = [fexp(ls[0]), fexp(ls[1]), fexp(ls[2])];
    let mut m = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            m[r][c] = rq[r][c] * s[c];
        }
    }
    let sig = mm(&m, &tr(&m));
    let sc = mm(&mm(&cam.r, &sig), &tr(&cam.r));
    let iz = 1.0 / p.z;
    let iz2 = iz * iz;
    let lim = [1.3 * 0.5 * cam.w as F / cam.fx, 1.3 * 0.5 * cam.h as F / cam.fy];
    let mut clamp = [None, None];
    let mut tt = [p.x, p.y];
    for k in 0..2 {
        let r = tt[k] * iz;
        if r < -lim[k] {
            clamp[k] = Some(-lim[k]);
            tt[k] = -lim[k] * p.z;
        } else if r > lim[k] {
            clamp[k] = Some(lim[k]);
            tt[k] = lim[k] * p.z;
        }
    }
    let j = [[cam.fx * iz, 0.0, -cam.fx * tt[0] * iz2], [0.0, cam.fy * iz, -cam.fy * tt[1] * iz2]];
    let mut js = [[0.0; 3]; 2];
    for r in 0..2 {
        for c in 0..3 {
            js[r][c] = j[r][0] * sc[0][c] + j[r][1] * sc[1][c] + j[r][2] * sc[2][c];
        }
    }
    let a = js[0][0] * j[0][0] + js[0][1] * j[0][1] + js[0][2] * j[0][2] + BLUR;
    let b = js[0][0] * j[1][0] + js[0][1] * j[1][1] + js[0][2] * j[1][2];
    let c = js[1][0] * j[1][0] + js[1][1] * j[1][1] + js[1][2] * j[1][2] + BLUR;
    let det = a * c - b * b;
    if det <= 1e-12 {
        return None;
    }
    let conic = [c / det, -b / det, a / det];
    let u = cam.fx * p.x * iz + cam.cx;
    let v = cam.fy * p.y * iz + cam.cy;
    let d = mu - campos;
    let dlen = d.len().max(1e-12);
    let dir = d * (1.0 / dlen);
    let mut col_raw = [0.0; 3];
    for ch in 0..3 {
        let mut x = SH_C0 * g.sh0[3 * i + ch] + 0.5;
        if g.sh_deg >= 1 {
            let k = &g.sh1[9 * i..9 * i + 9];
            x += SH_C1 * (-dir.y * k[ch] + dir.z * k[3 + ch] - dir.x * k[6 + ch]);
        }
        col_raw[ch] = x;
    }
    let op = sigmoid(g.opac[i]);
    Some(Proj { p, qn, qlen, rq, s, m, sc, j, clamp, conic, u, v, dir, dlen, col_raw, op, det, cov2: [a, b, c] })
}

/// One projected Gaussian as the rasteriser reads it.
#[derive(Clone, Copy, Default, Debug)]
pub struct Splat {
    pub u: F,
    pub v: F,
    pub ca: F,
    pub cb: F,
    pub cc: F,
    pub op: F,
    /// The exponent under which alpha is below 1/255: -ln(255 opacity).
    pub pmin: F,
    pub col: [F; 3],
}

/// The 2D gradient of one splat: (u, v, conic a, b, c, opacity, r, g, b).
type G2 = [F; 9];

/// The rasteriser and its buffers (kept between calls: nothing is allocated per step).
pub struct Raster {
    pub w: usize,
    pub h: usize,
    tiles_x: usize,
    tiles_y: usize,
    splats: Vec<Splat>,
    depth: Vec<F>,
    rect: Vec<[u16; 4]>,
    vis: Vec<u32>,
    tile_start: Vec<u32>,
    tile_list: Vec<u32>,
    local: Vec<Splat>,
    local_g: Vec<G2>,
    g2: Vec<G2>,
    /// The composited colour without backdrop (planar r, g, b), the transmittance left, and the number of list
    /// entries each pixel went through.
    pub color: Vec<F>,
    pub trans: Vec<F>,
    ncontrib: Vec<u32>,
    /// How many Gaussian-pixel pairs the last forward pass blended (for the speed report).
    pub work: u64,
}

impl Raster {
    pub fn new(w: usize, h: usize) -> Self {
        let tiles_x = w.div_ceil(TILE);
        let tiles_y = h.div_ceil(TILE);
        Raster {
            w,
            h,
            tiles_x,
            tiles_y,
            splats: Vec::new(),
            depth: Vec::new(),
            rect: Vec::new(),
            vis: Vec::new(),
            tile_start: vec![0; tiles_x * tiles_y + 1],
            tile_list: Vec::new(),
            local: Vec::new(),
            local_g: Vec::new(),
            g2: Vec::new(),
            color: vec![0.0; 3 * w * h],
            trans: vec![1.0; w * h],
            ncontrib: vec![0; w * h],
            work: 0,
        }
    }

    /// Project every Gaussian, keep the visible ones in depth order, and list them per tile.
    fn prepare(&mut self, g: &Gaussians, cam: &Camera) {
        let n = g.n;
        self.splats.resize(n, Splat::default());
        self.depth.resize(n, 0.0);
        self.rect.resize(n, [0; 4]);
        self.vis.clear();
        let campos = cam.center();
        let (tw, th) = (self.tiles_x as i32, self.tiles_y as i32);
        for i in 0..n {
            let Some(pr) = project(g, i, cam, campos) else { continue };
            if pr.op * 255.0 <= 1.0 {
                continue;
            }
            let (a, c) = (pr.cov2[0], pr.cov2[2]);
            let mid = 0.5 * (a + c);
            let lam = mid + (mid * mid - pr.det).max(0.1).sqrt();
            let l255 = (255.0 * pr.op).ln();
            let rad = (2.0 * l255 * lam).sqrt();
            let x0 = ((pr.u - rad) / TILE as F).floor() as i32;
            let x1 = ((pr.u + rad) / TILE as F).floor() as i32;
            let y0 = ((pr.v - rad) / TILE as F).floor() as i32;
            let y1 = ((pr.v + rad) / TILE as F).floor() as i32;
            if x1 < 0 || y1 < 0 || x0 >= tw || y0 >= th {
                continue;
            }
            self.rect[i] = [x0.max(0) as u16, y0.max(0) as u16, x1.min(tw - 1) as u16, y1.min(th - 1) as u16];
            self.splats[i] = Splat {
                u: pr.u,
                v: pr.v,
                ca: pr.conic[0],
                cb: pr.conic[1],
                cc: pr.conic[2],
                op: pr.op,
                pmin: -l255,
                col: [pr.col_raw[0].max(0.0), pr.col_raw[1].max(0.0), pr.col_raw[2].max(0.0)],
            };
            self.depth[i] = pr.p.z;
            self.vis.push(i as u32);
        }
        let depth = &self.depth;
        self.vis.sort_unstable_by(|&a, &b| depth[a as usize].partial_cmp(&depth[b as usize]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
        let nt = self.tiles_x * self.tiles_y;
        let mut count = vec![0u32; nt + 1];
        for &i in &self.vis {
            let [x0, y0, x1, y1] = self.rect[i as usize];
            for ty in y0..=y1 {
                for tx in x0..=x1 {
                    count[ty as usize * self.tiles_x + tx as usize] += 1;
                }
            }
        }
        let mut acc = 0;
        for t in 0..nt {
            self.tile_start[t] = acc;
            acc += count[t];
        }
        self.tile_start[nt] = acc;
        self.tile_list.resize(acc as usize, 0);
        let mut fill: Vec<u32> = self.tile_start[..nt].to_vec();
        for &i in &self.vis {
            let [x0, y0, x1, y1] = self.rect[i as usize];
            for ty in y0..=y1 {
                for tx in x0..=x1 {
                    let t = ty as usize * self.tiles_x + tx as usize;
                    self.tile_list[fill[t] as usize] = i;
                    fill[t] += 1;
                }
            }
        }
    }

    /// Draw: fills color (premultiplied, no backdrop) and trans (transmittance left).
    pub fn forward(&mut self, g: &Gaussians, cam: &Camera) {
        assert!(cam.w == self.w && cam.h == self.h);
        self.prepare(g, cam);
        let (w, h, np) = (self.w, self.h, self.w * self.h);
        let mut work = 0u64;
        for ty in 0..self.tiles_y {
            for tx in 0..self.tiles_x {
                let t = ty * self.tiles_x + tx;
                let list = &self.tile_list[self.tile_start[t] as usize..self.tile_start[t + 1] as usize];
                self.local.clear();
                self.local.extend(list.iter().map(|&i| self.splats[i as usize]));
                for py in ty * TILE..((ty + 1) * TILE).min(h) {
                    let fy = py as F + 0.5;
                    for px in tx * TILE..((tx + 1) * TILE).min(w) {
                        let fx = px as F + 0.5;
                        let mut tr = 1.0;
                        let (mut cr, mut cg, mut cb) = (0.0, 0.0, 0.0);
                        let mut last = 0;
                        for (k, s) in self.local.iter().enumerate() {
                            let dx = s.u - fx;
                            let dy = s.v - fy;
                            let power = -0.5 * (s.ca * dx * dx + s.cc * dy * dy) - s.cb * dx * dy;
                            if power > 0.0 || power < s.pmin {
                                continue;
                            }
                            let alpha = (s.op * fexp(power)).min(ALPHA_MAX);
                            let nt = tr * (1.0 - alpha);
                            if nt < T_MIN {
                                break;
                            }
                            let wgt = alpha * tr;
                            cr += s.col[0] * wgt;
                            cg += s.col[1] * wgt;
                            cb += s.col[2] * wgt;
                            tr = nt;
                            last = k + 1;
                        }
                        work += last as u64;
                        let p = py * w + px;
                        self.color[p] = cr;
                        self.color[np + p] = cg;
                        self.color[2 * np + p] = cb;
                        self.trans[p] = tr;
                        self.ncontrib[p] = last as u32;
                    }
                }
            }
        }
        self.work = work;
    }

    /// The backward pass of the last forward pass. dl_dc: the loss's gradient with respect to color (planar),
    /// dl_dt: with respect to trans. Adds to grads (Gaussians and camera).
    pub fn backward(&mut self, g: &Gaussians, cam: &Camera, dl_dc: &[F], dl_dt: &[F], grads: &mut Grads) {
        let (w, h, np) = (self.w, self.h, self.w * self.h);
        self.g2.clear();
        self.g2.resize(g.n, [0.0; 9]);
        for ty in 0..self.tiles_y {
            for tx in 0..self.tiles_x {
                let t = ty * self.tiles_x + tx;
                let list = &self.tile_list[self.tile_start[t] as usize..self.tile_start[t + 1] as usize];
                if list.is_empty() {
                    continue;
                }
                self.local.clear();
                self.local.extend(list.iter().map(|&i| self.splats[i as usize]));
                self.local_g.clear();
                self.local_g.resize(list.len(), [0.0; 9]);
                for py in ty * TILE..((ty + 1) * TILE).min(h) {
                    let fy = py as F + 0.5;
                    for px in tx * TILE..((tx + 1) * TILE).min(w) {
                        let fx = px as F + 0.5;
                        let p = py * w + px;
                        let n = self.ncontrib[p] as usize;
                        if n == 0 {
                            continue;
                        }
                        let tf = self.trans[p];
                        let dc = [dl_dc[p], dl_dc[np + p], dl_dc[2 * np + p]];
                        let dt = dl_dt[p];
                        let mut tr = tf;
                        let mut acc = [0.0; 3];
                        let mut last_a = 0.0;
                        let mut last_c = [0.0; 3];
                        for k in (0..n).rev() {
                            let s = &self.local[k];
                            let dx = s.u - fx;
                            let dy = s.v - fy;
                            let power = -0.5 * (s.ca * dx * dx + s.cc * dy * dy) - s.cb * dx * dy;
                            if power > 0.0 || power < s.pmin {
                                continue;
                            }
                            let ex = fexp(power);
                            let raw = s.op * ex;
                            let alpha = raw.min(ALPHA_MAX);
                            let om = 1.0 - alpha;
                            tr /= om;
                            let wgt = alpha * tr;
                            let lg = &mut self.local_g[k];
                            lg[6] += wgt * dc[0];
                            lg[7] += wgt * dc[1];
                            lg[8] += wgt * dc[2];
                            for ch in 0..3 {
                                acc[ch] = last_a * last_c[ch] + (1.0 - last_a) * acc[ch];
                            }
                            last_c = s.col;
                            last_a = alpha;
                            if raw >= ALPHA_MAX {
                                continue;
                            }
                            let mut da = tr * ((s.col[0] - acc[0]) * dc[0] + (s.col[1] - acc[1]) * dc[1] + (s.col[2] - acc[2]) * dc[2]);
                            da -= dt * tf / om;
                            lg[5] += ex * da;
                            let dp = alpha * da;
                            lg[0] -= dp * (s.ca * dx + s.cb * dy);
                            lg[1] -= dp * (s.cc * dy + s.cb * dx);
                            lg[2] -= dp * 0.5 * dx * dx;
                            lg[4] -= dp * 0.5 * dy * dy;
                            lg[3] -= dp * dx * dy;
                        }
                    }
                }
                for (k, &i) in list.iter().enumerate() {
                    let d = &mut self.g2[i as usize];
                    let s = &self.local_g[k];
                    for c in 0..9 {
                        d[c] += s[c];
                    }
                }
            }
        }
        let campos = cam.center();
        let mut dcampos = V3::default();
        for vi in 0..self.vis.len() {
            let i = self.vis[vi] as usize;
            let d2 = self.g2[i];
            if d2.iter().all(|x| *x == 0.0) {
                continue;
            }
            let pr = project(g, i, cam, campos).expect("visible Gaussian projects");
            project_back(g, i, cam, &pr, &d2, grads, &mut dcampos);
        }
        // the camera's position moves with its shift v only (to first order): centre = -R^T t
        let rg = mv(&cam.r, dcampos);
        grads.cam_v = grads.cam_v - rg;
    }
}

fn project_back(g: &Gaussians, i: usize, cam: &Camera, pr: &Proj, d2: &G2, grads: &mut Grads, dcampos: &mut V3) {
    let [du, dv, d_a, d_b, d_c, dop, dr, dg, db] = *d2;
    let mut dmu = V3::default();
    // colour
    let dcol = [
        if pr.col_raw[0] > 0.0 { dr } else { 0.0 },
        if pr.col_raw[1] > 0.0 { dg } else { 0.0 },
        if pr.col_raw[2] > 0.0 { db } else { 0.0 },
    ];
    for ch in 0..3 {
        grads.sh0[3 * i + ch] += SH_C0 * dcol[ch];
    }
    if g.sh_deg >= 1 {
        let k = &g.sh1[9 * i..9 * i + 9];
        let dir = pr.dir;
        let mut ddir = V3::default();
        for ch in 0..3 {
            grads.sh1[9 * i + ch] += -SH_C1 * dir.y * dcol[ch];
            grads.sh1[9 * i + 3 + ch] += SH_C1 * dir.z * dcol[ch];
            grads.sh1[9 * i + 6 + ch] += -SH_C1 * dir.x * dcol[ch];
            ddir.x += -SH_C1 * k[6 + ch] * dcol[ch];
            ddir.y += -SH_C1 * k[ch] * dcol[ch];
            ddir.z += SH_C1 * k[3 + ch] * dcol[ch];
        }
        let dd = (ddir - dir * dir.dot(ddir)) * (1.0 / pr.dlen);
        dmu += dd;
        *dcampos = *dcampos - dd;
    }
    // opacity
    grads.opac[i] += dop * pr.op * (1.0 - pr.op);
    // conic -> 2D covariance: d(X^-1) = -X^-1 dX X^-1
    let [qa, qb, qc] = pr.conic;
    let (g00, g01, g11) = (d_a, 0.5 * d_b, d_c);
    let t00 = qa * g00 + qb * g01;
    let t01 = qa * g01 + qb * g11;
    let t10 = qb * g00 + qc * g01;
    let t11 = qb * g01 + qc * g11;
    let s00 = -(t00 * qa + t01 * qb);
    let s01 = -(t00 * qb + t01 * qc);
    let s11 = -(t10 * qb + t11 * qc);
    let g2m = [[s00, s01], [s01, s11]];
    // 2D covariance = J Sc J^T + blur
    let j = &pr.j;
    let mut gj = [[0.0; 3]; 2];
    for r in 0..2 {
        for c in 0..3 {
            gj[r][c] = g2m[r][0] * j[0][c] + g2m[r][1] * j[1][c];
        }
    }
    let mut dsc = [[0.0; 3]; 3];
    for k in 0..3 {
        for l in 0..3 {
            dsc[k][l] = j[0][k] * gj[0][l] + j[1][k] * gj[1][l];
        }
    }
    let mut dj = [[0.0; 3]; 2];
    for r in 0..2 {
        for c in 0..3 {
            dj[r][c] = 2.0 * (gj[r][0] * pr.sc[0][c] + gj[r][1] * pr.sc[1][c] + gj[r][2] * pr.sc[2][c]);
        }
    }
    // J and the 2D mean -> the point in the camera
    let p = pr.p;
    let iz = 1.0 / p.z;
    let iz2 = iz * iz;
    let iz3 = iz2 * iz;
    let (fx, fy) = (cam.fx, cam.fy);
    let mut dp = V3::default();
    dp.z += dj[0][0] * (-fx * iz2) + dj[1][1] * (-fy * iz2);
    match pr.clamp[0] {
        None => {
            dp.x += dj[0][2] * (-fx * iz2);
            dp.z += dj[0][2] * (2.0 * fx * p.x * iz3);
        }
        Some(l) => dp.z += dj[0][2] * (fx * l * iz2),
    }
    match pr.clamp[1] {
        None => {
            dp.y += dj[1][2] * (-fy * iz2);
            dp.z += dj[1][2] * (2.0 * fy * p.y * iz3);
        }
        Some(l) => dp.z += dj[1][2] * (fy * l * iz2),
    }
    dp.x += du * fx * iz;
    dp.z -= du * fx * p.x * iz2;
    dp.y += dv * fy * iz;
    dp.z -= dv * fy * p.y * iz2;
    // the camera: a turn w moves the point by w x p and turns the covariance; a shift v moves the point
    let a = {
        let x = mm(&pr.sc, &dsc);
        let y = mm(&dsc, &pr.sc);
        let mut a = [[0.0; 3]; 3];
        for r in 0..3 {
            for c in 0..3 {
                a[r][c] = x[r][c] - y[r][c];
            }
        }
        a
    };
    grads.cam_w += p.cross(dp) + v3(2.0 * a[1][2], 2.0 * a[2][0], 2.0 * a[0][1]);
    grads.cam_v += dp;
    // the world point
    dmu += mtv(&cam.r, dp);
    for k in 0..3 {
        grads.means[3 * i + k] += dmu.get(k);
    }
    // the world covariance Sigma = M M^T, M = Rq diag(s)
    let dsig = mm(&mm(&tr(&cam.r), &dsc), &cam.r);
    let dm = {
        let x = mm(&dsig, &pr.m);
        let mut d = [[0.0; 3]; 3];
        for r in 0..3 {
            for c in 0..3 {
                d[r][c] = 2.0 * x[r][c];
            }
        }
        d
    };
    let mut drq = [[0.0; 3]; 3];
    for c in 0..3 {
        let mut ds = 0.0;
        for r in 0..3 {
            drq[r][c] = dm[r][c] * pr.s[c];
            ds += dm[r][c] * pr.rq[r][c];
        }
        grads.log_scales[3 * i + c] += ds * pr.s[c];
    }
    let dqn = quat_mat_back(pr.qn, &drq);
    let dot = pr.qn[0] * dqn[0] + pr.qn[1] * dqn[1] + pr.qn[2] * dqn[2] + pr.qn[3] * dqn[3];
    for k in 0..4 {
        grads.quats[4 * i + k] += (dqn[k] - pr.qn[k] * dot) / pr.qlen;
    }
}
