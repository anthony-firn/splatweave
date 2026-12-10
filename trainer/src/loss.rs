//! The image loss and its gradient: L1, and the standard SSIM (11x11 Gaussian window, sigma 1.5, valid
//! region only, the constants of Wang et al. 2004), as the source project's tested `fit_eval.ssim_map`.
//! Pictures are planar: channel-major, each channel row-major.

use crate::num::F;

const WIN: usize = 11;
const C1: F = 0.01 * 0.01;
const C2: F = 0.03 * 0.03;

fn window() -> [F; WIN] {
    let mut g = [0.0; WIN];
    let mut s = 0.0;
    for (k, x) in g.iter_mut().enumerate() {
        let d = k as F - 5.0;
        *x = (-(d * d) / (2.0 * 1.5 * 1.5)).exp();
        s += *x;
    }
    for x in g.iter_mut() {
        *x /= s;
    }
    g
}

/// SSIM with its gradient, buffers kept between calls.
pub struct Ssim {
    w: usize,
    h: usize,
    g: [F; WIN],
    // horizontal pass: h x (w - 10); maps: valid (h - 10) x (w - 10)
    tmp: Vec<Vec<F>>,
    maps: Vec<Vec<F>>,
    back: Vec<Vec<F>>,
    full: Vec<Vec<F>>,
    xc: Vec<F>,
}

impl Ssim {
    pub fn new(w: usize, h: usize) -> Self {
        assert!(w > WIN && h > WIN);
        let (vw, vh) = (w - WIN + 1, h - WIN + 1);
        Ssim {
            w,
            h,
            g: window(),
            tmp: vec![vec![0.0; h * vw]; 5],
            maps: vec![vec![0.0; vh * vw]; 5],
            back: vec![vec![0.0; h * vw]; 3],
            full: vec![vec![0.0; w * h]; 3],
            xc: vec![0.0; w * h],
        }
    }

    /// Mean SSIM of x against y over the three channels; if grad is given, adds scale * d(mean SSIM)/dx to it.
    /// x is held to 0..1 first (no gradient outside).
    pub fn run(&mut self, x: &[F], y: &[F], mut grad: Option<(&mut [F], F)>) -> F {
        let (w, h) = (self.w, self.h);
        let (vw, vh) = (w - WIN + 1, h - WIN + 1);
        let np = w * h;
        let nv = (vw * vh) as F;
        let g = self.g;
        let mut total = 0.0;
        for ch in 0..3 {
            let xs = &x[ch * np..(ch + 1) * np];
            let ys = &y[ch * np..(ch + 1) * np];
            for (d, s) in self.xc.iter_mut().zip(xs) {
                *d = s.clamp(0.0, 1.0);
            }
            let xs = &self.xc;
            // horizontal pass of x, y, xx, yy, xy
            for r in 0..h {
                let row = r * w;
                for c in 0..vw {
                    let (mut a, mut b, mut aa, mut bb, mut ab) = (0.0, 0.0, 0.0, 0.0, 0.0);
                    for k in 0..WIN {
                        let (xv, yv) = (xs[row + c + k], ys[row + c + k]);
                        let gk = g[k];
                        a += gk * xv;
                        b += gk * yv;
                        aa += gk * xv * xv;
                        bb += gk * yv * yv;
                        ab += gk * xv * yv;
                    }
                    let o = r * vw + c;
                    self.tmp[0][o] = a;
                    self.tmp[1][o] = b;
                    self.tmp[2][o] = aa;
                    self.tmp[3][o] = bb;
                    self.tmp[4][o] = ab;
                }
            }
            // vertical pass
            for m in 0..5 {
                let (src, dst) = (&self.tmp[m], &mut self.maps[m]);
                for r in 0..vh {
                    for c in 0..vw {
                        let mut s = 0.0;
                        for k in 0..WIN {
                            s += g[k] * src[(r + k) * vw + c];
                        }
                        dst[r * vw + c] = s;
                    }
                }
            }
            // the SSIM map and its partial derivatives (with respect to mu_x, E[xx], E[xy])
            let want = grad.is_some();
            let scale = grad.as_ref().map(|g| g.1).unwrap_or(0.0) / (3.0 * nv);
            for o in 0..vw * vh {
                let (mx, my) = (self.maps[0][o], self.maps[1][o]);
                let sxx = self.maps[2][o] - mx * mx;
                let syy = self.maps[3][o] - my * my;
                let sxy = self.maps[4][o] - mx * my;
                let a1 = 2.0 * mx * my + C1;
                let a2 = 2.0 * sxy + C2;
                let b1 = mx * mx + my * my + C1;
                let b2 = sxx + syy + C2;
                let s = a1 * a2 / (b1 * b2);
                total += s;
                if want {
                    let ib = 1.0 / (b1 * b2);
                    let d_mx = 2.0 * my * a2 * ib - 2.0 * my * a1 * ib - 2.0 * mx * s / b1 + 2.0 * mx * s / b2;
                    let d_exx = -s / b2;
                    let d_exy = 2.0 * a1 * ib;
                    self.maps[0][o] = d_mx * scale;
                    self.maps[2][o] = d_exx * scale;
                    self.maps[4][o] = d_exy * scale;
                }
            }
            if let Some((gr, _)) = grad.as_mut() {
                // back through the vertical pass, then the horizontal one (the window is symmetric)
                for (bi, m) in [0usize, 2, 4].iter().enumerate() {
                    let (src, dst) = (&self.maps[*m], &mut self.back[bi]);
                    dst.iter_mut().for_each(|v| *v = 0.0);
                    for r in 0..vh {
                        for k in 0..WIN {
                            let gk = g[k];
                            let drow = (r + k) * vw;
                            let srow = r * vw;
                            for c in 0..vw {
                                dst[drow + c] += gk * src[srow + c];
                            }
                        }
                    }
                    let (src, dst) = (&self.back[bi], &mut self.full[bi]);
                    dst.iter_mut().for_each(|v| *v = 0.0);
                    for r in 0..h {
                        let srow = r * vw;
                        let drow = r * w;
                        for c in 0..vw {
                            let v = src[srow + c];
                            for k in 0..WIN {
                                dst[drow + c + k] += g[k] * v;
                            }
                        }
                    }
                }
                let gch = &mut gr[ch * np..(ch + 1) * np];
                for i in 0..np {
                    let xv = x[ch * np + i];
                    if !(0.0..=1.0).contains(&xv) {
                        continue;
                    }
                    gch[i] += self.full[0][i] + 2.0 * xs[i] * self.full[1][i] + ys[i] * self.full[2][i];
                }
            }
        }
        total / (3.0 * nv)
    }
}

#[cfg(all(test, feature = "f64"))]
mod tests {
    use super::*;
    use crate::num::Rng;

    #[test]
    fn ssim_gradient_matches_finite_differences() {
        let (w, h) = (17, 14);
        let mut rng = Rng::new(3);
        let y: Vec<F> = (0..3 * w * h).map(|_| rng.uniform()).collect();
        let x: Vec<F> = y.iter().map(|v| (v * 0.7 + 0.15 + 0.1 * rng.normal()).clamp(0.01, 0.99)).collect();
        let mut s = Ssim::new(w, h);
        let mut g = vec![0.0; x.len()];
        s.run(&x, &y, Some((&mut g, 1.0)));
        let eps = 1e-6;
        let mut worst: F = 0.0;
        let scale = g.iter().fold(0.0 as F, |a, v| a.max(v.abs()));
        for i in (0..x.len()).step_by(7) {
            let mut xp = x.clone();
            xp[i] += eps;
            let mut xm = x.clone();
            xm[i] -= eps;
            let fd = (s.run(&xp, &y, None) - s.run(&xm, &y, None)) / (2.0 * eps);
            worst = worst.max((fd - g[i]).abs() / (fd.abs().max(g[i].abs()) + 1e-3 * scale));
        }
        eprintln!("SSIM: worst relative error {worst:.2e}");
        assert!(worst < 1e-4, "relative error {worst}");
    }
}
