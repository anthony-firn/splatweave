//! The WebAssembly interface: plain exported functions (no JavaScript glue), called by the page's worker.
//! Pictures come back as RGBA bytes and numbers as f32 arrays in the module's memory; the worker copies them out.

use crate::geom::*;
use crate::input::{self, Frame, Picture};
use crate::num::F;
use crate::scene::*;
use crate::train::*;
use std::cell::RefCell;

#[derive(Default)]
struct App {
    scene: Option<Scene>,
    trainer: Option<Trainer>,
    rgba: Vec<u8>,
    out: Vec<f32>,
    extra: Vec<F>,
    /// The last fit drawn and which (run, view, step) it shows, so the difference picture need not draw it again.
    fit: Vec<F>,
    fit_key: Option<(u32, usize, usize)>,
    run: u32,
    file: Vec<u8>,
    /// Given pictures waiting for a fit, the frame of a fit of given pictures, and the buffers the caller
    /// writes a picture (bytes) and its camera (numbers) into.
    input: Vec<Picture>,
    frame: Option<Frame>,
    buf: Vec<u8>,
    floats: Vec<f32>,
}

thread_local! {
    static APP: RefCell<App> = RefCell::new(App::default());
}

fn with<R>(f: impl FnOnce(&mut App) -> R) -> R {
    APP.with(|a| f(&mut a.borrow_mut()))
}

/// Plan a new set of views of object number `object` (see `OBJECTS`; nothing drawn yet). Returns the number
/// of views.
#[no_mangle]
pub extern "C" fn sw_scene(seed: u32, res: u32, object: u32) -> u32 {
    with(|a| {
        a.trainer = None;
        a.frame = None;
        a.scene = Some(Scene::new(seed as u64, res as usize, Object::from_index(object)));
        a.extra.clear();
        VIEWS as u32
    })
}

/// Draw the next view. Returns how many are drawn so far.
#[no_mangle]
pub extern "C" fn sw_scene_step() -> u32 {
    with(|a| {
        let Some(s) = a.scene.as_mut() else { return 0 };
        s.render_next();
        if s.ready() && a.extra.is_empty() {
            a.extra = s.shadow_extra();
        }
        s.images.len() as u32
    })
}

/// How many views are drawn.
#[no_mangle]
pub extern "C" fn sw_scene_drawn() -> u32 {
    with(|a| a.scene.as_ref().map(|s| s.images.len() as u32).unwrap_or(0))
}

/// Start a fit on the drawn views. flags: 1 exposure differs, 2 cameras in error, 4 shadow in the mask,
/// 8 exposure correction, 16 camera line-up. Returns the number of Gaussians (0 if the views are not drawn).
#[no_mangle]
pub extern "C" fn sw_start(seed: u32, count: u32, sh: u32, flags: u32, steps: u32, ssim: f32) -> u32 {
    with(|a| {
        let Some(s) = a.scene.as_ref() else { return 0 };
        if !s.ready() {
            return 0;
        }
        let set = Settings {
            count: count.clamp(100, 50_000) as usize,
            sh_deg: sh.min(1) as usize,
            exposure_differs: flags & 1 != 0,
            camera_error: flags & 2 != 0,
            shadow_in_mask: flags & 4 != 0,
            fix_exposure: flags & 8 != 0,
            lineup: flags & 16 != 0,
            ssim: ssim as F,
            steps: steps.max(100) as usize,
            seed: seed as u64,
        };
        let t = Trainer::new(s, set, Rates::default());
        let n = t.g.n as u32;
        a.trainer = Some(t);
        a.frame = None;
        a.run += 1;
        a.fit_key = None;
        n
    })
}

/// Train n steps. Returns the last step's loss.
#[no_mangle]
pub extern "C" fn sw_train(n: u32) -> f32 {
    with(|a| {
        let Some(t) = a.trainer.as_mut() else { return -1.0 };
        for _ in 0..n {
            t.step();
        }
        t.last_loss as f32
    })
}

/// The held-out score: mean difference of the held-out views, drawn from their true cameras.
#[no_mangle]
pub extern "C" fn sw_held_out() -> f32 {
    with(|a| {
        match (a.trainer.as_mut(), a.scene.as_ref(), a.frame) {
            (Some(t), _, Some(_)) => t.given_held_out() as f32,
            (Some(t), Some(s), None) => t.held_out(s) as f32,
            _ => -1.0,
        }
    })
}

/// Numbers about the fit: [step, loss, Gaussians alive, relocated so far, camera error given (degrees, px),
/// camera error now (degrees, px), exposure error given, now, shadow extra mean, max, Gaussians, blends in
/// the last step / 1000]. Returns a pointer to 14 f32.
#[no_mangle]
pub extern "C" fn sw_stats() -> *const f32 {
    with(|a| {
        a.out.clear();
        let mean = if a.extra.is_empty() { 0.0 } else { a.extra.iter().sum::<F>() / a.extra.len() as F };
        let max = a.extra.iter().cloned().fold(0.0, F::max);
        if let (Some(t), Some(s)) = (a.trainer.as_ref(), a.scene.as_ref()) {
            let (dg, pg) = t.camera_error(s, true);
            let (dn, pn) = t.camera_error(s, false);
            a.out.extend([
                t.step as f32,
                t.last_loss as f32,
                t.alive() as f32,
                t.relocated as f32,
                dg as f32,
                pg as f32,
                dn as f32,
                pn as f32,
                t.exposure_error(s, true) as f32,
                t.exposure_error(s, false) as f32,
                mean as f32,
                max as f32,
                t.g.n as f32,
                (t.blends() as f32) / 1000.0,
            ]);
        } else if let Some(t) = a.trainer.as_ref() {
            a.out.extend([t.step as f32, t.last_loss as f32, t.alive() as f32, t.relocated as f32]);
            a.out.extend([0.0; 8]);
            a.out.extend([t.g.n as f32, (t.blends() as f32) / 1000.0]);
        } else {
            a.out.extend([0.0; 10]);
            a.out.extend([mean as f32, max as f32, 0.0, 0.0]);
        }
        a.out.as_ptr()
    })
}

/// One view's numbers: [held out, true gain, fitted gain, camera error given (px), now (px), shadow extra,
/// camera elevation, azimuth (degrees)]. Returns a pointer to 8 f32.
#[no_mangle]
pub extern "C" fn sw_view_info(k: u32) -> *const f32 {
    with(|a| {
        a.out.clear();
        let Some(s) = a.scene.as_ref() else { return a.out.as_ptr() };
        let k = (k as usize).min(s.plans.len() - 1);
        let p = &s.plans[k];
        let c = p.truth.center() - s.centre;
        let az = c.z.atan2(c.x).to_degrees();
        let el = (c.y / c.len()).asin().to_degrees();
        let mut v = [if p.held { 1.0 } else { 0.0 }, p.gain as f32, 1.0, 0.0, 0.0, a.extra.get(k).cloned().unwrap_or(0.0) as f32, el as f32, az as f32];
        if let Some(t) = a.trainer.as_ref() {
            if !t.set.exposure_differs {
                v[1] = 1.0;
            }
            v[2] = t.gain_of(k) as f32;
            let corners = s.corners();
            let px = |c: &Camera| {
                let mut e = 0.0;
                for q in corners {
                    let (u1, v1, _) = c.project(q);
                    let (u2, v2, _) = p.truth.project(q);
                    e += ((u1 - u2) * (u1 - u2) + (v1 - v2) * (v1 - v2)).sqrt();
                }
                (e / 8.0) as f32
            };
            v[3] = px(&t.views[k].given_cam);
            v[4] = px(&t.views[k].cam);
        }
        a.out.extend(v);
        a.out.as_ptr()
    })
}

fn to_rgba(rgba: &mut Vec<u8>, pix: &[F], np: usize) {
    rgba.clear();
    for i in 0..np {
        for c in 0..3 {
            rgba.push((pix[c * np + i].clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
        }
        rgba.push(255);
    }
}

/// A picture of view k, RGBA (res x res): kind 0 the fit (from the camera the fit holds for the view, at its
/// gain; held-out views from their true camera), 1 what the trainer is given (the view's object cut out by its
/// mask; for held-out views the truth), 2 the truth (true object, middle exposure), 3 the difference between
/// 0 and 1 (times four), 4 the view as drawn (floor and shadow included).
#[no_mangle]
pub extern "C" fn sw_draw(k: u32, kind: u32) -> *const u8 {
    with(|a| {
        let App { scene, trainer, rgba, fit, fit_key, run, .. } = a;
        let Some(s) = scene.as_ref() else { return rgba.as_ptr() };
        let k = k as usize;
        if k >= s.images.len() {
            rgba.clear();
            return rgba.as_ptr();
        }
        let res = s.res;
        let np = res * res;
        let im = &s.images[k];
        let held = s.plans[k].held;
        let truth = |c: usize, i: usize| im.obj[c * np + i] + BACKDROP.get(c) * (1.0 - im.cov[i]);
        let mut pix = vec![0.0 as F; 3 * np];
        match kind {
            0 | 3 => {
                let Some(t) = trainer.as_mut() else {
                    rgba.clear();
                    return rgba.as_ptr();
                };
                let key = Some((*run, k, t.step));
                if *fit_key != key {
                    let cam = if held { s.plans[k].truth } else { t.views[k].cam };
                    let gain = if held { 1.0 } else { t.gain_of(k) };
                    let mut al = vec![0.0; np];
                    fit.resize(3 * np, 0.0);
                    t.render(&cam, gain, BACKDROP, fit, &mut al);
                    *fit_key = key;
                }
                pix.copy_from_slice(fit);
                if kind == 3 {
                    let v = &t.views[k];
                    for i in 0..np {
                        let mut d = 0.0;
                        for c in 0..3 {
                            let given = if held { truth(c, i) } else { v.fg[c * np + i] + BACKDROP.get(c) * (1.0 - v.mask[i]) };
                            d += (pix[c * np + i] - given).abs();
                        }
                        let d = (d / 3.0 * 4.0).min(1.0);
                        // dark to orange to pale yellow
                        pix[i] = 0.05 + 0.95 * d.min(0.6) / 0.6;
                        pix[np + i] = 0.06 + 0.55 * d + 0.3 * (d - 0.6).max(0.0);
                        pix[2 * np + i] = 0.08 + 0.1 * d + 0.6 * (d - 0.6).max(0.0) / 0.4;
                    }
                }
            }
            1 if !held => {
                if let Some(t) = trainer.as_ref() {
                    let v = &t.views[k];
                    for i in 0..np {
                        for c in 0..3 {
                            pix[c * np + i] = v.fg[c * np + i] + BACKDROP.get(c) * (1.0 - v.mask[i]);
                        }
                    }
                } else {
                    for i in 0..np {
                        for c in 0..3 {
                            pix[c * np + i] = truth(c, i);
                        }
                    }
                }
            }
            4 => {
                let g = s.plans[k].gain;
                for i in 0..np {
                    for c in 0..3 {
                        pix[c * np + i] = (g * im.obj[c * np + i]).min(im.cov[i]) + im.ground[c * np + i];
                    }
                }
            }
            _ => {
                for i in 0..np {
                    for c in 0..3 {
                        pix[c * np + i] = truth(c, i);
                    }
                }
            }
        }
        to_rgba(rgba, &pix, np);
        rgba.as_ptr()
    })
}

/// The fit from any direction (azimuth and elevation in degrees, on the cameras' sphere), RGBA res x res.
#[no_mangle]
pub extern "C" fn sw_orbit(az: f32, el: f32) -> *const u8 {
    with(|a| {
        let App { scene, trainer, rgba, .. } = a;
        let (Some(s), Some(t)) = (scene.as_ref(), trainer.as_mut()) else {
            rgba.clear();
            return rgba.as_ptr();
        };
        let res = s.res;
        let np = res * res;
        let (az, el) = ((az as F).to_radians(), (el as F).to_radians());
        let eye = s.centre + v3(el.cos() * az.cos(), el.sin(), el.cos() * az.sin()) * RADIUS;
        let cam = Camera::look_at(eye, s.centre, FOV, res, res);
        let mut pix = vec![0.0 as F; 3 * np];
        let mut al = vec![0.0; np];
        t.render(&cam, 1.0, BACKDROP, &mut pix, &mut al);
        to_rgba(rgba, &pix, np);
        rgba.as_ptr()
    })
}

/// The Gaussians as a 3D Gaussian splatting .ply file. Returns a pointer to the bytes; sw_file_len gives
/// their number.
#[no_mangle]
pub extern "C" fn sw_export() -> *const u8 {
    with(|a| {
        let App { scene, trainer, file, frame, .. } = a;
        file.clear();
        if let (Some(f), Some(t)) = (frame.as_ref(), trainer.as_ref()) {
            let comment = format!("Splatweave in-browser trainer: given pictures, {} px, fit seed {}, step {} of {}\nin the frame of the given cameras; f_rest holds SH degree 1 when present", t.views[0].cam.w, t.set.seed, t.step, t.set.steps);
            *file = input::ply(t, f, &comment);
        } else if let (Some(s), Some(t)) = (scene.as_ref(), trainer.as_ref()) {
            let comment = format!(
                "Splatweave in-browser trainer: {} (scene seed {}, {} px), fit seed {}, step {} of {}\ny is up; f_rest holds SH degree 1 when present",
                s.obj.name(), s.seed, s.res, t.set.seed, t.step, t.set.steps
            );
            *file = crate::export::ply(&t.g, &comment);
        }
        file.as_ptr()
    })
}

#[no_mangle]
pub extern "C" fn sw_file_len() -> u32 {
    with(|a| a.file.len() as u32)
}

/// Room for n bytes the caller writes a given picture into (RGBA, straight alpha). Returns where.
#[no_mangle]
pub extern "C" fn sw_buffer(n: u32) -> *mut u8 {
    with(|a| {
        a.buf.clear();
        a.buf.resize(n as usize, 0);
        a.buf.as_mut_ptr()
    })
}

/// Room for 20 numbers the caller writes a camera into: camera to world (row-major 4 x 4, OpenCV axes: x right,
/// y down, z forward), then fx, fy, cx, cy in pixels of the given picture. Returns where.
#[no_mangle]
pub extern "C" fn sw_floats() -> *mut f32 {
    with(|a| {
        a.floats.resize(20, 0.0);
        a.floats.as_mut_ptr()
    })
}

/// Forget the given pictures.
#[no_mangle]
pub extern "C" fn sw_input_clear() {
    with(|a| a.input.clear())
}

/// Add a given picture (w x h, from sw_buffer) with its camera (from sw_floats); held = 1 keeps it out of
/// training, to be scored. Returns the number of pictures, or 0 if the buffer is not w x h RGBA or the camera
/// is not usable.
#[no_mangle]
pub extern "C" fn sw_input_add(w: u32, h: u32, held: u32) -> u32 {
    with(|a| {
        let (w, h) = (w as usize, h as usize);
        let f: Vec<F> = a.floats.iter().map(|&x| x as F).collect();
        if w == 0 || h == 0 || a.buf.len() != 4 * w * h || f.len() < 20 || f.iter().any(|x| !x.is_finite()) || f[16] <= 0.0 || f[17] <= 0.0 {
            return 0;
        }
        let to_world: [F; 16] = std::array::from_fn(|i| f[i]);
        a.input.push(Picture { w, h, rgba: std::mem::take(&mut a.buf), to_world, fx: f[16], fy: f[17], cx: f[18], cy: f[19], held: held != 0 });
        a.input.len() as u32
    })
}

/// Start a fit of the given pictures at res x res. flags: 8 exposure correction, 16 camera line-up. Returns
/// the number of Gaussians (0 if fewer than two pictures are given or none is trained on).
#[no_mangle]
pub extern "C" fn sw_input_start(res: u32, seed: u32, count: u32, sh: u32, flags: u32, steps: u32, ssim: f32) -> u32 {
    with(|a| {
        if a.input.len() < 2 || a.input.iter().all(|p| p.held) {
            return 0;
        }
        let set = Settings {
            count: count.clamp(100, 50_000) as usize,
            sh_deg: sh.min(1) as usize,
            exposure_differs: false,
            camera_error: false,
            shadow_in_mask: false,
            fix_exposure: flags & 8 != 0,
            lineup: flags & 16 != 0,
            ssim: ssim as F,
            steps: steps.max(100) as usize,
            seed: seed as u64,
        };
        let (t, f) = input::start(&a.input, (res as usize).clamp(16, 512), set, Rates::default());
        let n = t.g.n as u32;
        a.input.clear();
        a.scene = None;
        a.extra.clear();
        a.trainer = Some(t);
        a.frame = Some(f);
        a.run += 1;
        a.fit_key = None;
        n
    })
}

/// A fit of given pictures drawn from view k's camera (as lined up) at its gain: RGBA res x res, straight alpha.
#[no_mangle]
pub extern "C" fn sw_input_view(k: u32) -> *const u8 {
    with(|a| {
        let App { trainer, rgba, frame, .. } = a;
        rgba.clear();
        let (Some(t), Some(_)) = (trainer.as_mut(), frame.as_ref()) else { return rgba.as_ptr() };
        let k = (k as usize).min(t.views.len() - 1);
        let (cam, gain) = (t.views[k].cam, t.gain_of(k));
        let np = cam.w * cam.h;
        let mut pix = vec![0.0 as F; 3 * np];
        let mut al = vec![0.0 as F; np];
        t.render(&cam, gain, v3(0.0, 0.0, 0.0), &mut pix, &mut al);
        for i in 0..np {
            let s = if al[i] > 1e-4 { 1.0 / al[i] } else { 0.0 };
            for c in 0..3 {
                rgba.push(((pix[c * np + i] * s).clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
            }
            rgba.push((al[i].clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
        }
        rgba.as_ptr()
    })
}

/// View k's camera as the fit of given pictures holds it now (lined up): 16 numbers, camera to world in the
/// caller's frame, as given.
#[no_mangle]
pub extern "C" fn sw_input_camera(k: u32) -> *const f32 {
    with(|a| {
        a.out.clear();
        if let (Some(t), Some(f)) = (a.trainer.as_ref(), a.frame.as_ref()) {
            let k = (k as usize).min(t.views.len() - 1);
            a.out.extend(f.camera_out(&t.views[k].cam).iter().map(|&x| x as f32));
        }
        a.out.as_ptr()
    })
}

/// A built-in scene's view k as a given picture would come (RGBA res x res, straight alpha = the object's
/// mask), so the built-in objects can go through the same door. flags: 1 exposure differs (trained views),
/// 4 the shadow in the mask (trained views).
#[no_mangle]
pub extern "C" fn sw_example(k: u32, flags: u32) -> *const u8 {
    with(|a| {
        let App { scene, rgba, .. } = a;
        rgba.clear();
        let Some(s) = scene.as_ref() else { return rgba.as_ptr() };
        let k = k as usize;
        if k >= s.images.len() {
            return rgba.as_ptr();
        }
        let (im, plan, np) = (&s.images[k], &s.plans[k], s.res * s.res);
        let gain = if flags & 1 != 0 && !plan.held { plan.gain } else { 1.0 };
        let shadow = flags & 4 != 0 && !plan.held;
        for i in 0..np {
            let m = if shadow { im.naive[i] } else { im.cov[i] };
            let extra = (m - im.cov[i]).max(0.0);
            let rest = (1.0 - im.cov[i]).max(1e-6);
            for c in 0..3 {
                let fg = (gain * im.obj[c * np + i]).min(im.cov[i]) + extra * im.ground[c * np + i] / rest;
                rgba.push(if m > 1e-6 { ((fg / m).clamp(0.0, 1.0) * 255.0 + 0.5) as u8 } else { 0 });
            }
            rgba.push((m.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
        }
        rgba.as_ptr()
    })
}

/// A built-in scene's view k camera, as sw_floats takes it: camera to world (16), fx, fy, cx, cy. rough = 1
/// gives the camera the view was planned from, which is 0.5 to 2 degrees off where it was drawn from
/// (held-out views always give the true one).
#[no_mangle]
pub extern "C" fn sw_example_camera(k: u32, rough: u32) -> *const f32 {
    with(|a| {
        a.out.clear();
        let Some(s) = a.scene.as_ref() else { return a.out.as_ptr() };
        let Some(p) = s.plans.get(k as usize) else { return a.out.as_ptr() };
        let cam = if rough != 0 && !p.held { p.planned } else { p.truth };
        let id = Frame { origin: v3(0.0, 0.0, 0.0), scale: 1.0 };
        a.out.extend(id.camera_out(&cam).iter().map(|&x| x as f32));
        a.out.extend([cam.fx as f32, cam.fy as f32, cam.cx as f32, cam.cy as f32]);
        a.out.as_ptr()
    })
}

/// The module's version of the method, for the page to show.
#[no_mangle]
pub extern "C" fn sw_version() -> u32 {
    3
}
