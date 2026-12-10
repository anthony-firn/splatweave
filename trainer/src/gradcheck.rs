//! Every gradient of the training loss against central finite differences, in double precision.
//! The loss is the one training uses (view_loss + penalties), on a small random scene that includes a
//! Gaussian beyond the edge of the picture (the projection's clamp) and one with a colour below zero (its clamp).

use crate::geom::*;
use crate::num::*;
use crate::splat::*;
use crate::train::*;

struct Case {
    g: Gaussians,
    cam: Camera,
    fg: Vec<F>,
    mask: Vec<F>,
    bg: [F; 3],
    gain: F,
    ws: F,
    rates: Rates,
}

fn case(seed: u64, sh_deg: usize) -> Case {
    let (w, h) = (24, 20);
    let cam = Camera::look_at(v3(0.3, 0.8, -3.0), v3(0.0, 0.2, 0.0), 40.0, w, h);
    let mut rng = Rng::new(seed);
    let n = 14;
    let mut g = Gaussians::new(n, sh_deg);
    for i in 0..n {
        g.means[3 * i] = rng.range(-0.6, 0.6);
        g.means[3 * i + 1] = rng.range(-0.3, 0.7);
        g.means[3 * i + 2] = rng.range(-0.4, 0.4);
        for k in 0..3 {
            g.log_scales[3 * i + k] = rng.range(-1.8, -0.9);
            g.sh0[3 * i + k] = 0.8 * rng.normal();
        }
        for k in 0..4 {
            g.quats[4 * i + k] = rng.normal();
        }
        for k in 0..9 {
            g.sh1[9 * i + k] = 0.3 * rng.normal();
        }
        g.opac[i] = rng.range(-1.0, 1.2);
    }
    // Gaussian 0 beyond the right edge (x/z past 1.3 times the half field of view), large enough to reach in
    let pc = v3(1.9, 0.2, 3.0);
    let pw = mtv(&cam.r, pc - cam.t);
    g.means[0] = pw.x;
    g.means[1] = pw.y;
    g.means[2] = pw.z;
    g.log_scales[0] = -0.45;
    g.log_scales[1] = -0.55;
    g.log_scales[2] = -0.65;
    // Gaussian 1 with no red at all (its colour is held at zero)
    g.sh0[3] = -3.0;
    let np = w * h;
    let mut fg = vec![0.0; 3 * np];
    let mut mask = vec![0.0; np];
    for i in 0..np {
        mask[i] = rng.uniform();
        for c in 0..3 {
            fg[c * np + i] = mask[i] * rng.uniform();
        }
    }
    let rates = Rates { flat_penalty: 3.0, wide_penalty: 0.5, opacity_penalty: 0.2, ..Rates::default() };
    Case { g, cam, fg, mask, bg: [0.3, 0.6, 0.2], gain: 1.13, ws: 0.2, rates }
}

fn total(c: &Case, g: &Gaussians, cam: &Camera, gain: F) -> F {
    let mut work = Work::new(cam.w, cam.h);
    view_loss(&mut work, g, cam, gain, c.bg, &c.fg, &c.mask, c.ws, None).0 + penalties(g, &c.rates, None)
}

fn analytic(c: &Case) -> (Grads, F) {
    let mut work = Work::new(c.cam.w, c.cam.h);
    let mut gr = Grads::new(c.g.n);
    let (_, dgain) = view_loss(&mut work, &c.g, &c.cam, c.gain, c.bg, &c.fg, &c.mask, c.ws, Some(&mut gr));
    penalties(&c.g, &c.rates, Some(&mut gr));
    (gr, dgain)
}

/// Compares an analytic gradient with central differences of f(index, step); returns the worst relative error.
fn check(name: &str, an: &[F], mut f: impl FnMut(usize, F) -> F) -> F {
    let eps = 1e-6;
    let mut worst: F = 0.0;
    let mut at = 0;
    let mut nonzero = 0;
    let scale = an.iter().fold(0.0 as F, |a, x| a.max(x.abs()));
    for i in 0..an.len() {
        let fd = (f(i, eps) - f(i, -eps)) / (2.0 * eps);
        let err = (fd - an[i]).abs() / (fd.abs().max(an[i].abs()) + 1e-3 * scale + 1e-12);
        if an[i].abs() > 1e-6 * scale {
            nonzero += 1;
        }
        if err > worst {
            worst = err;
            at = i;
        }
        if err > 1e-4 {
            eprintln!("  {name}[{i}]: analytic {:.6e}, finite differences {fd:.6e}", an[i]);
        }
    }
    eprintln!("{name}: {} values, {nonzero} non-zero, worst relative error {worst:.2e} (at {at})", an.len());
    assert!(nonzero * 3 >= an.len(), "{name}: too few non-zero gradients ({nonzero} of {})", an.len());
    assert!(worst < 1e-4, "{name}: worst relative error {worst} at {at}");
    worst
}

fn group(c: &Case, an: &[F], name: &str, pick: fn(&mut Gaussians) -> &mut Vec<F>) {
    check(name, an, |i, e| {
        let mut g = c.g.clone();
        pick(&mut g)[i] += e;
        total(c, &g, &c.cam, c.gain)
    });
}

#[test]
fn gradient_means() {
    for seed in [1, 2] {
        let c = case(seed, 1);
        let (gr, _) = analytic(&c);
        group(&c, &gr.means, "means", |g| &mut g.means);
    }
}

#[test]
fn gradient_log_scales() {
    for seed in [1, 2] {
        let c = case(seed, 1);
        let (gr, _) = analytic(&c);
        group(&c, &gr.log_scales, "log_scales", |g| &mut g.log_scales);
    }
}

#[test]
fn gradient_quaternions() {
    for seed in [1, 2] {
        let c = case(seed, 1);
        let (gr, _) = analytic(&c);
        group(&c, &gr.quats, "quaternions", |g| &mut g.quats);
    }
}

#[test]
fn gradient_opacity() {
    for seed in [1, 2] {
        let c = case(seed, 1);
        let (gr, _) = analytic(&c);
        group(&c, &gr.opac, "opacity", |g| &mut g.opac);
    }
}

#[test]
fn gradient_colour_sh0_and_sh1() {
    for seed in [1, 2] {
        let c = case(seed, 1);
        let (gr, _) = analytic(&c);
        group(&c, &gr.sh0, "colour (SH degree 0)", |g| &mut g.sh0);
        group(&c, &gr.sh1, "colour (SH degree 1)", |g| &mut g.sh1);
        // the clamped red of Gaussian 1 passes no gradient
        assert_eq!(gr.sh0[3], 0.0);
    }
    let c = case(3, 0);
    let (gr, _) = analytic(&c);
    group(&c, &gr.sh0, "colour (SH degree 0 only)", |g| &mut g.sh0);
}

#[test]
fn gradient_camera() {
    for seed in [1, 2] {
        let c = case(seed, 1);
        let (gr, _) = analytic(&c);
        let an = [gr.cam_w.x, gr.cam_w.y, gr.cam_w.z, gr.cam_v.x, gr.cam_v.y, gr.cam_v.z];
        check("camera (turn, shift)", &an, |i, e| {
            let mut w = V3::default();
            let mut v = V3::default();
            if i < 3 {
                w = [v3(e, 0.0, 0.0), v3(0.0, e, 0.0), v3(0.0, 0.0, e)][i];
            } else {
                v = [v3(e, 0.0, 0.0), v3(0.0, e, 0.0), v3(0.0, 0.0, e)][i - 3];
            }
            total(&c, &c.g, &c.cam.moved(w, v), c.gain)
        });
    }
}

#[test]
fn gradient_exposure_gain() {
    let c = case(1, 1);
    let (_, dgain) = analytic(&c);
    check("exposure gain", &[dgain], |_, e| total(&c, &c.g, &c.cam, c.gain + e));
}

#[test]
fn clamped_projection_is_exercised() {
    // Gaussian 0 lies beyond the clamp and still reaches the picture: its gradient is not zero
    let c = case(1, 1);
    let (gr, _) = analytic(&c);
    assert!(gr.means[0..3].iter().any(|x| x.abs() > 1e-8));
}
