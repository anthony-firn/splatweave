//! SIFT on the CPU, written from Lowe (2004) and VLFeat's published algorithm (BSD): the same detector and descriptor
//! COLMAP runs on the CPU, with its defaults (first octave -1, 4 octaves of 3 levels, peak threshold 0.02 / 3, edge
//! threshold 10, up to 2 orientations, RootSIFT descriptors stored as bytes at 512x). Keypoints are kept only inside
//! the mask (the outline widened by 4 px, as c5 gives COLMAP), and the work is done only on the mask's box plus a
//! margin. Coordinates follow COLMAP: the centre of the top-left pixel is (0.5, 0.5).

use crate::image::{Gray, Mask};
use crate::math::{atan2f, cosf, expf, powf, sinf};

#[derive(Clone, Debug)]
pub struct SiftOptions {
    pub first_octave: i32,
    pub num_octaves: usize,
    pub levels: usize,
    pub peak: f32,
    pub edge: f32,
    pub max_orientations: usize,
    pub max_features: usize,
    /// pixels added round the mask's box before the pyramid is built (0: the whole picture)
    pub margin: usize,
}

impl Default for SiftOptions {
    fn default() -> Self {
        SiftOptions { first_octave: -1, num_octaves: 4, levels: 3, peak: 0.02 / 3.0, edge: 10.0, max_orientations: 2, max_features: 8192, margin: 64 }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Keypoint {
    pub x: f32,
    pub y: f32,
    pub scale: f32,
    pub angle: f32,
}

#[derive(Clone, Debug, Default)]
pub struct Features {
    pub kp: Vec<Keypoint>,
    /// 128 bytes a keypoint
    pub desc: Vec<u8>,
}

impl Features {
    pub fn len(&self) -> usize {
        self.kp.len()
    }
    pub fn is_empty(&self) -> bool {
        self.kp.is_empty()
    }
    pub fn d(&self, i: usize) -> &[u8] {
        &self.desc[i * 128..i * 128 + 128]
    }
    /// Little-endian bytes: n, then per keypoint x y scale angle (f32), then the descriptors.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(4 + self.kp.len() * (16 + 128));
        out.extend_from_slice(&(self.kp.len() as u32).to_le_bytes());
        for k in &self.kp {
            for v in [k.x, k.y, k.scale, k.angle] {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out.extend_from_slice(&self.desc);
        out
    }
    pub fn from_bytes(b: &[u8]) -> Option<Features> {
        if b.len() < 4 {
            return None;
        }
        let n = u32::from_le_bytes(b[0..4].try_into().ok()?) as usize;
        if b.len() != 4 + n * (16 + 128) {
            return None;
        }
        let f = |o: usize| f32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let kp = (0..n).map(|i| {
            let o = 4 + i * 16;
            Keypoint { x: f(o), y: f(o + 4), scale: f(o + 8), angle: f(o + 12) }
        });
        Some(Features { kp: kp.collect(), desc: b[4 + n * 16..].to_vec() })
    }
}

struct Img {
    w: usize,
    h: usize,
    p: Vec<f32>,
}

impl Img {
    #[inline]
    fn at(&self, x: usize, y: usize) -> f32 {
        self.p[y * self.w + x]
    }
}

pub(crate) fn gauss_kernel(sigma: f32) -> Vec<f32> {
    let r = (4.0 * sigma).ceil().max(1.0) as i32;
    let mut k: Vec<f32> = (-r..=r).map(|i| expf(-0.5 * (i * i) as f32 / (sigma * sigma))).collect();
    let s: f32 = k.iter().sum();
    for v in &mut k {
        *v /= s;
    }
    k
}

/// Separable Gaussian blur, the borders continued (VLFeat's padding by continuity).
fn blur(src: &Img, sigma: f32) -> Img {
    let k = gauss_kernel(sigma);
    let r = (k.len() / 2) as isize;
    let (w, h) = (src.w, src.h);
    let mut tmp = vec![0f32; w * h];
    let ru = r as usize;
    for y in 0..h {
        let row = &src.p[y * w..y * w + w];
        let out = &mut tmp[y * w..y * w + w];
        for x in 0..w {
            let mut acc = 0f32;
            if x >= ru && x + ru < w {
                // inside: no clamping (the same sum, in the same order)
                let win = &row[x - ru..x + ru + 1];
                for (kv, v) in k.iter().zip(win) {
                    acc += kv * v;
                }
            } else {
                for (i, kv) in k.iter().enumerate() {
                    let xx = (x as isize + i as isize - r).clamp(0, w as isize - 1) as usize;
                    acc += kv * row[xx];
                }
            }
            out[x] = acc;
        }
    }
    let mut out = vec![0f32; w * h];
    // columns: accumulate row by row (cache friendly)
    for y in 0..h {
        let o = &mut out[y * w..y * w + w];
        for (i, kv) in k.iter().enumerate() {
            let yy = (y as isize + i as isize - r).clamp(0, h as isize - 1) as usize;
            let row = &tmp[yy * w..yy * w + w];
            for x in 0..w {
                o[x] += kv * row[x];
            }
        }
    }
    Img { w, h, p: out }
}

/// VLFeat's upsampling by 2: out[2i] = in[i], out[2i + 1] = (in[i] + in[i + 1]) / 2, the last repeated.
fn upsample(src: &Img) -> Img {
    let (w, h) = (src.w, src.h);
    let (w2, h2) = (2 * w, 2 * h);
    let mut rows = vec![0f32; w2 * h];
    for y in 0..h {
        for x in 0..w {
            let a = src.at(x, y);
            let b = if x + 1 < w { src.at(x + 1, y) } else { a };
            rows[y * w2 + 2 * x] = a;
            rows[y * w2 + 2 * x + 1] = if x + 1 < w { 0.5 * (a + b) } else { a };
        }
    }
    let mut out = vec![0f32; w2 * h2];
    for y in 0..h {
        for x in 0..w2 {
            let a = rows[y * w2 + x];
            let b = if y + 1 < h { rows[(y + 1) * w2 + x] } else { a };
            out[2 * y * w2 + x] = a;
            out[(2 * y + 1) * w2 + x] = if y + 1 < h { 0.5 * (a + b) } else { a };
        }
    }
    Img { w: w2, h: h2, p: out }
}

fn downsample(src: &Img) -> Img {
    let (w, h) = (src.w.div_ceil(2), src.h.div_ceil(2));
    let mut p = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            p[y * w + x] = src.at(2 * x, 2 * y);
        }
    }
    Img { w, h, p }
}

/// gradient modulus and angle (0..2 pi) of one level, as VLFeat: central differences, one-sided at the border
fn gradient(g: &Img) -> (Vec<f32>, Vec<f32>) {
    let (w, h) = (g.w, g.h);
    let mut m = vec![0f32; w * h];
    let mut a = vec![0f32; w * h];
    let tau = 2.0 * std::f32::consts::PI;
    for y in 0..h {
        for x in 0..w {
            let gx = if w < 2 {
                0.0
            } else if x == 0 {
                g.at(1, y) - g.at(0, y)
            } else if x == w - 1 {
                g.at(x, y) - g.at(x - 1, y)
            } else {
                0.5 * (g.at(x + 1, y) - g.at(x - 1, y))
            };
            let gy = if h < 2 {
                0.0
            } else if y == 0 {
                g.at(x, 1) - g.at(x, 0)
            } else if y == h - 1 {
                g.at(x, y) - g.at(x, y - 1)
            } else {
                0.5 * (g.at(x, y + 1) - g.at(x, y - 1))
            };
            m[y * w + x] = (gx * gx + gy * gy).sqrt();
            let mut t = atan2f(gy, gx);
            if t < 0.0 {
                t += tau;
            }
            if t >= tau {
                t -= tau;
            }
            a[y * w + x] = t;
        }
    }
    (m, a)
}

pub(crate) struct Raw {
    pub x: f32,
    pub y: f32,
    pub sigma: f32,
    /// the pixel it was found at, before refining
    pub at: (u32, u32),
}

/// One orientation of one keypoint, described (`ok`: a descriptor was made), in the order the pyramid finds them:
/// octave, level, the detection's row and column, the orientation's rank.
pub(crate) struct Described<'a> {
    pub oct: u32,
    pub s: u32,
    pub rank: u32,
    pub xper: f32,
    pub k: &'a Raw,
    pub th: f32,
    pub d: &'a [f32; 128],
    pub ok: bool,
}

/// The box (x0, y0, x1, y1) the pyramid is built on: the mask's box plus the margin, or the whole picture. None when
/// the mask is empty (no features).
pub(crate) fn work_box(img: &Gray, mask: Option<&Mask>, opt: &SiftOptions) -> Option<(usize, usize, usize, usize)> {
    match mask.map(|m| m.bbox()) {
        Some(Some((a, b, c, d))) if opt.margin > 0 => {
            Some((a.saturating_sub(opt.margin), b.saturating_sub(opt.margin), (c + opt.margin).min(img.w), (d + opt.margin).min(img.h)))
        }
        Some(None) => None,
        _ => Some((0, 0, img.w, img.h)),
    }
}

/// The box's grey values, 0 .. 1.
pub(crate) fn work_image(img: &Gray, (x0, y0, x1, y1): (usize, usize, usize, usize)) -> Vec<f32> {
    let (cw, ch) = (x1 - x0, y1 - y0);
    let mut p = vec![0f32; cw * ch];
    for y in 0..ch {
        for x in 0..cw {
            p[y * cw + x] = img.px[(y + y0) * img.w + x + x0] as f32 / 255.0;
        }
    }
    p
}

/// The sigmas of the pyramid: the first blur (None when the first level is sharp enough already), and the step from
/// Gaussian level s to s + 1 of an octave, s = 0 .. S + 1.
pub(crate) fn sigmas(opt: &SiftOptions) -> (Option<f32>, Vec<f32>) {
    let s_levels = opt.levels;
    let sigk = powf(2.0, 1.0 / s_levels as f32);
    let sb = SIGMAN * powf(2.0, -opt.first_octave as f32);
    let first = if SIGMA0 > sb { Some((SIGMA0 * SIGMA0 - sb * sb).sqrt()) } else { None };
    (first, (0..=s_levels + 1).map(|s| SIGMA0 * powf(sigk, s as f32) * (sigk * sigk - 1.0).sqrt()).collect())
}

/// Lowe's indexing: level s has sigma SIGMA0 * 2^(s/S), s = 0 .. S + 2; the picture is taken to have SIGMAN.
pub(crate) const SIGMA0: f32 = 1.6;
const SIGMAN: f32 = 0.5;

/// One described keypoint (octave coordinates, `xper` pixels a unit) into `out` as COLMAP keeps it: only inside the
/// mask, picture coordinates, RootSIFT (L1, square root) stored as bytes at 512x, the angle in [0, 2 pi).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit(out: &mut Features, mask: Option<&Mask>, x0: usize, y0: usize, xper: f32, k: &Raw, th: f32, d: &[f32; 128]) {
    let tau = 2.0 * std::f32::consts::PI;
    let l1: f32 = d.iter().map(|v| v.abs()).sum();
    let fx = x0 as f32 + k.x * xper + 0.5;
    let fy = y0 as f32 + k.y * xper + 0.5;
    if let Some(m) = mask {
        let (px, py) = (fx.floor() as isize, fy.floor() as isize);
        if px < 0 || py < 0 || px >= m.w as isize || py >= m.h as isize || !m.at(px as usize, py as usize) {
            return;
        }
    }
    let mut bytes = [0u8; 128];
    for i in 0..128 {
        let v = if l1 > 0.0 { (d[i] / l1).sqrt() } else { 0.0 };
        bytes[i] = (512.0 * v).round().min(255.0) as u8;
    }
    let mut ang = th;
    if ang >= tau {
        ang -= tau;
    }
    out.kp.push(Keypoint { x: fx, y: fy, scale: k.sigma * xper, angle: ang });
    out.desc.extend_from_slice(&bytes);
}

/// At most `max` features: the largest scales (COLMAP drops the finest octaves first), in their order.
pub(crate) fn keep_largest(f: Features, max: usize) -> Features {
    if f.kp.len() <= max {
        return f;
    }
    let mut idx: Vec<usize> = (0..f.kp.len()).collect();
    idx.sort_by(|&a, &b| f.kp[b].scale.partial_cmp(&f.kp[a].scale).unwrap().then(a.cmp(&b)));
    idx.truncate(max);
    idx.sort();
    let kp = idx.iter().map(|&i| f.kp[i]).collect();
    let mut desc = Vec::with_capacity(idx.len() * 128);
    for &i in &idx {
        desc.extend_from_slice(f.d(i));
    }
    Features { kp, desc }
}

/// SIFT keypoints and descriptors of `img` inside `mask` (None: everywhere).
pub fn sift(img: &Gray, mask: Option<&Mask>, opt: &SiftOptions) -> Features {
    let bx = match work_box(img, mask, opt) {
        Some(b) => b,
        None => return Features::default(),
    };
    let mut out = Features::default();
    described(img, bx, opt, &mut |e| {
        if e.ok {
            emit(&mut out, mask, bx.0, bx.1, e.xper, e.k, e.th, e.d);
        }
    });
    keep_largest(out, opt.max_features)
}

/// The pyramid on the box `bx` of `img`: every orientation of every keypoint to `sink`, described.
pub(crate) fn described(img: &Gray, bx: (usize, usize, usize, usize), opt: &SiftOptions, sink: &mut dyn FnMut(&Described)) {
    let (x0, y0) = (bx.0, bx.1);
    let base = Img { w: bx.2 - x0, h: bx.3 - y0, p: work_image(img, bx) };
    let s_levels = opt.levels;
    let sigma0 = SIGMA0;
    let (first_sigma, steps) = sigmas(opt);
    let mut o = opt.first_octave;
    let mut img0 = base;
    for _ in o..0 {
        img0 = upsample(&img0);
    }
    for _ in 0..o.max(0) {
        img0 = downsample(&img0);
    }
    let first = match first_sigma {
        Some(sg) => blur(&img0, sg),
        None => img0,
    };
    let mut level0 = Some(first);
    for oct in 0..opt.num_octaves {
        let g0 = match level0.take() {
            Some(g) => g,
            None => break,
        };
        let (w, h) = (g0.w, g0.h);
        if w < 8 || h < 8 {
            break;
        }
        // A rolling window over the octave's Gaussian levels 0 .. S + 2 and DoG levels 0 .. S + 1: at level s it holds
        // Gaussian levels s .. s + 2 and DoG levels s - 1 .. s + 1, finds the extrema of DoG level s and describes them
        // on the gradients of Gaussian level s, before moving on (8 images held, not the whole octave's 17). The same
        // arithmetic and the same order (level, then y, then x) as holding them all.
        let sd = |s: usize| steps[s];
        let dog = |a: &Img, b: &Img| Img { w, h, p: b.p.iter().zip(&a.p).map(|(x, y)| x - y).collect() };
        let xper = powf(2.0, o as f32);
        let tp = opt.peak;
        let te = opt.edge;
        let g1 = blur(&g0, sd(0));
        let mut dm = dog(&g0, &g1);
        drop(g0);
        let mut gcur = g1;
        let mut gnext = blur(&gcur, sd(1));
        let mut dc = dog(&gcur, &gnext);
        for s in 1..=s_levels {
            let gnn = blur(&gnext, sd(s + 1));
            let dp = dog(&gnext, &gnn);
            let mut raws: Vec<Raw> = Vec::new();
            {
                let (dm, dc, dp) = (&dm, &dc, &dp);
                for y in 1..h - 1 {
                    for x in 1..w - 1 {
                        let v = dc.at(x, y);
                        let is_max = v >= 0.8 * tp && {
                            let mut ok = true;
                            'a: for (k, im) in [dm, dc, dp].iter().enumerate() {
                                for dy in 0..3 {
                                    for dx in 0..3 {
                                        if k == 1 && dx == 1 && dy == 1 {
                                            continue;
                                        }
                                        if !(v > im.at(x + dx - 1, y + dy - 1)) {
                                            ok = false;
                                            break 'a;
                                        }
                                    }
                                }
                            }
                            ok
                        };
                        let is_min = !is_max && v <= -0.8 * tp && {
                            let mut ok = true;
                            'b: for (k, im) in [dm, dc, dp].iter().enumerate() {
                                for dy in 0..3 {
                                    for dx in 0..3 {
                                        if k == 1 && dx == 1 && dy == 1 {
                                            continue;
                                        }
                                        if !(v < im.at(x + dx - 1, y + dy - 1)) {
                                            ok = false;
                                            break 'b;
                                        }
                                    }
                                }
                            }
                            ok
                        };
                        if !(is_max || is_min) {
                            continue;
                        }
                        // refine (VLFeat): up to 5 moves of one pixel in x, y
                        let (mut xi, mut yi) = (x as isize, y as isize);
                        let mut b = [0f64; 3];
                        let (mut dxx, mut dyy, mut dxy) = (0f64, 0f64, 0f64);
                        let mut grad = [0f64; 3];
                        let mut d0 = 0f64;
                        for _ in 0..5 {
                            let at = |im: &Img, ddx: isize, ddy: isize| im.at((xi + ddx) as usize, (yi + ddy) as usize) as f64;
                            d0 = at(dc, 0, 0);
                            let gx = 0.5 * (at(dc, 1, 0) - at(dc, -1, 0));
                            let gy = 0.5 * (at(dc, 0, 1) - at(dc, 0, -1));
                            let gsd = 0.5 * (at(dp, 0, 0) - at(dm, 0, 0));
                            dxx = at(dc, 1, 0) + at(dc, -1, 0) - 2.0 * d0;
                            dyy = at(dc, 0, 1) + at(dc, 0, -1) - 2.0 * d0;
                            let dss = at(dp, 0, 0) + at(dm, 0, 0) - 2.0 * d0;
                            dxy = 0.25 * (at(dc, 1, 1) + at(dc, -1, -1) - at(dc, -1, 1) - at(dc, 1, -1));
                            let dxs = 0.25 * (at(dp, 1, 0) + at(dm, -1, 0) - at(dm, 1, 0) - at(dp, -1, 0));
                            let dys = 0.25 * (at(dp, 0, 1) + at(dm, 0, -1) - at(dm, 0, 1) - at(dp, 0, -1));
                            grad = [gx, gy, gsd];
                            let a = [[dxx, dxy, dxs], [dxy, dyy, dys], [dxs, dys, dss]];
                            b = solve3_pivot(a, [-gx, -gy, -gsd]).unwrap_or([0.0; 3]);
                            let mdx = (if b[0] > 0.6 && xi < w as isize - 2 { 1 } else { 0 }) + (if b[0] < -0.6 && xi > 1 { -1 } else { 0 });
                            let mdy = (if b[1] > 0.6 && yi < h as isize - 2 { 1 } else { 0 }) + (if b[1] < -0.6 && yi > 1 { -1 } else { 0 });
                            if mdx == 0 && mdy == 0 {
                                break;
                            }
                            xi += mdx;
                            yi += mdy;
                        }
                        let val = d0 + 0.5 * (grad[0] * b[0] + grad[1] * b[1] + grad[2] * b[2]);
                        let score = (dxx + dyy) * (dxx + dyy) / (dxx * dyy - dxy * dxy);
                        let (xn, yn, sn) = (xi as f64 + b[0], yi as f64 + b[1], s as f64 + b[2]);
                        let tef = te as f64;
                        let good = val.abs() > tp as f64
                            && score < (tef + 1.0) * (tef + 1.0) / tef
                            && score >= 0.0
                            && b[0].abs() < 1.5
                            && b[1].abs() < 1.5
                            && b[2].abs() < 1.5
                            && xn >= 0.0
                            && xn <= (w - 1) as f64
                            && yn >= 0.0
                            && yn <= (h - 1) as f64
                            && sn >= 0.0
                            && sn <= (s_levels + 2) as f64;
                        if good {
                            raws.push(Raw {
                                x: xn as f32,
                                y: yn as f32,
                                sigma: sigma0 * powf(2.0, sn as f32 / s_levels as f32),
                                at: (y as u32, x as u32),
                            });
                        }
                    }
                }
            }
            if !raws.is_empty() {
                let (gm, ga) = gradient(&gcur);
                for k in &raws {
                    let angles = orientations(&gm, &ga, w, h, k);
                    for (rank, &th) in angles.iter().take(opt.max_orientations).enumerate() {
                        let mut d = [0f32; 128];
                        let ok = descriptor(&gm, &ga, w, h, k, th, &mut d);
                        sink(&Described { oct: oct as u32, s: s as u32, rank: rank as u32, xper, k, th, d: &d, ok });
                    }
                }
            }
            // next octave from level S (twice the base sigma)
            if s == s_levels {
                level0 = Some(downsample(&gcur));
            }
            gcur = gnext;
            gnext = gnn;
            dm = dc;
            dc = dp;
        }
        o += 1;
    }
}

fn solve3_pivot(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for j in 0..3 {
        let mut p = j;
        for i in j + 1..3 {
            if a[i][j].abs() > a[p][j].abs() {
                p = i;
            }
        }
        if a[p][j].abs() < 1e-10 {
            return None;
        }
        a.swap(j, p);
        b.swap(j, p);
        for i in j + 1..3 {
            let t = a[i][j] / a[j][j];
            for k in j..3 {
                a[i][k] -= t * a[j][k];
            }
            b[i] -= t * b[j];
        }
    }
    let mut x = [0f64; 3];
    for i in (0..3).rev() {
        let mut s = b[i];
        for k in i + 1..3 {
            s -= a[i][k] * x[k];
        }
        x[i] = s / a[i][i];
    }
    Some(x)
}

fn orientations(gm: &[f32], ga: &[f32], w: usize, h: usize, k: &Raw) -> Vec<f32> {
    let tau = 2.0 * std::f32::consts::PI;
    let xi = (k.x + 0.5) as isize;
    let yi = (k.y + 0.5) as isize;
    let sigmaw = 1.5 * k.sigma;
    let wr = ((3.0 * sigmaw).floor() as isize).max(1);
    let nb = 36usize;
    let mut hist = [0f64; 36];
    if xi < 0 || xi > w as isize - 1 || yi < 0 || yi > h as isize - 1 {
        return vec![];
    }
    for ys in (-wr).max(-yi)..=wr.min(h as isize - 1 - yi) {
        for xs in (-wr).max(-xi)..=wr.min(w as isize - 1 - xi) {
            let dx = (xi + xs) as f32 - k.x;
            let dy = (yi + ys) as f32 - k.y;
            let r2 = dx * dx + dy * dy;
            if r2 >= (wr * wr) as f32 + 0.6 {
                continue;
            }
            let wgt = expf(-r2 / (2.0 * sigmaw * sigmaw));
            let i = ((yi + ys) as usize) * w + (xi + xs) as usize;
            let fbin = nb as f32 * ga[i] / tau;
            let bin = (fbin.floor() as isize).rem_euclid(nb as isize) as usize;
            hist[bin] += (gm[i] * wgt) as f64;
        }
    }
    for _ in 0..6 {
        let mut prev = hist[nb - 1];
        let first = hist[0];
        for i in 0..nb - 1 {
            let nh = (prev + hist[i] + hist[i + 1]) / 3.0;
            prev = hist[i];
            hist[i] = nh;
        }
        hist[nb - 1] = (prev + hist[nb - 1] + first) / 3.0;
    }
    let maxh = hist.iter().cloned().fold(0.0, f64::max);
    let mut peaks: Vec<(f64, f32)> = Vec::new();
    for i in 0..nb {
        let h0 = hist[i];
        let hm = hist[(i + nb - 1) % nb];
        let hp = hist[(i + 1) % nb];
        if h0 > 0.8 * maxh && h0 > hm && h0 > hp {
            let di = -0.5 * (hp - hm) / (hp + hm - 2.0 * h0);
            let th = (tau as f64 * (i as f64 + di + 0.5) / nb as f64) as f32;
            peaks.push((h0, th));
        }
    }
    // strongest first (VLFeat lists them by bin; COLMAP keeps the first two)
    peaks.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    peaks.into_iter().take(4).map(|p| p.1).collect()
}

fn descriptor(gm: &[f32], ga: &[f32], w: usize, h: usize, k: &Raw, angle0: f32, d: &mut [f32; 128]) -> bool {
    const NBP: isize = 4;
    const NBO: isize = 8;
    let tau = 2.0 * std::f32::consts::PI;
    let magnif = 3.0f32;
    let xi = (k.x + 0.5) as isize;
    let yi = (k.y + 0.5) as isize;
    if xi < 0 || xi >= w as isize || yi < 0 || yi >= h as isize - 1 {
        return false;
    }
    let st0 = sinf(angle0);
    let ct0 = cosf(angle0);
    let sbp = magnif * k.sigma + f32::EPSILON;
    let wr = (std::f32::consts::SQRT_2 * sbp * (NBP + 1) as f32 / 2.0 + 0.5).floor() as isize;
    let wsigma = (NBP / 2) as f32;
    for v in d.iter_mut() {
        *v = 0.0;
    }
    // bins: index (biny + 2) * 32 + (binx + 2) * 8 + bint
    for dyi in (-wr).max(1 - yi)..=wr.min(h as isize - yi - 2) {
        for dxi in (-wr).max(1 - xi)..=wr.min(w as isize - xi - 2) {
            let i = ((yi + dyi) as usize) * w + (xi + dxi) as usize;
            let m = gm[i];
            let mut theta = ga[i] - angle0;
            theta = theta.rem_euclid(tau);
            let dx = (xi + dxi) as f32 - k.x;
            let dy = (yi + dyi) as f32 - k.y;
            let nx = (ct0 * dx + st0 * dy) / sbp;
            let ny = (-st0 * dx + ct0 * dy) / sbp;
            let nt = NBO as f32 * theta / tau;
            let win = expf(-(nx * nx + ny * ny) / (2.0 * wsigma * wsigma));
            let binx = (nx - 0.5).floor() as isize;
            let biny = (ny - 0.5).floor() as isize;
            let bint = nt.floor() as isize;
            let rbinx = nx - (binx as f32 + 0.5);
            let rbiny = ny - (biny as f32 + 0.5);
            let rbint = nt - bint as f32;
            for dbx in 0..2isize {
                for dby in 0..2isize {
                    let bx = binx + dbx;
                    let by = biny + dby;
                    if bx < -(NBP / 2) || bx >= NBP / 2 || by < -(NBP / 2) || by >= NBP / 2 {
                        continue;
                    }
                    for dbt in 0..2isize {
                        let wgt = win * m * (1.0 - dbx as f32 - rbinx).abs() * (1.0 - dby as f32 - rbiny).abs() * (1.0 - dbt as f32 - rbint).abs();
                        let bt = (bint + dbt).rem_euclid(NBO);
                        let idx = ((by + 2) * NBP * NBO + (bx + 2) * NBO + bt) as usize;
                        d[idx] += wgt;
                    }
                }
            }
        }
    }
    let n: f32 = d.iter().map(|v| v * v).sum::<f32>().sqrt();
    if n <= 0.0 {
        return false;
    }
    for v in d.iter_mut() {
        *v = (*v / n).min(0.2);
    }
    let n2: f32 = d.iter().map(|v| v * v).sum::<f32>().sqrt();
    if n2 > 0.0 {
        for v in d.iter_mut() {
            *v /= n2;
        }
    }
    true
}
