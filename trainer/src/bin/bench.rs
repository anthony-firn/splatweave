//! Native runs of the trainer: speed and held-out scores, and a sheet of pictures to look at.
//!
//!   cargo run --release --bin bench -- [--object robot] [--res 96] [--count 4000] [--steps 3000] [--run 3000] [--scene 1]
//!       [--seed 1] [--sh 1] [--no-exposure] [--no-camera-error] [--shadow] [--no-fix-exposure] [--no-lineup]
//!       [--ssim 0.2] [--every 250] [--sheet out.ppm] [--rate name=value ...]
//!
//! Prints one JSON line per report (step, seconds, steps per second, held-out difference, ...).

use splatweave_trainer::geom::v3;
use splatweave_trainer::num::F;
use splatweave_trainer::scene::{BACKDROP, OBJECTS};
use splatweave_trainer::train::*;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| args.iter().position(|a| a == k).map(|i| args[i + 1].clone());
    let has = |k: &str| args.iter().any(|a| a == k);
    let res: usize = get("--res").map(|s| s.parse().unwrap()).unwrap_or(96);
    let scene_seed: u64 = get("--scene").map(|s| s.parse().unwrap()).unwrap_or(1);
    let mut set = Settings {
        count: get("--count").map(|s| s.parse().unwrap()).unwrap_or(4000),
        sh_deg: get("--sh").map(|s| s.parse().unwrap()).unwrap_or(1),
        steps: get("--steps").map(|s| s.parse().unwrap()).unwrap_or(3000),
        seed: get("--seed").map(|s| s.parse().unwrap()).unwrap_or(1),
        ..Settings::default()
    };
    set.exposure_differs = !has("--no-exposure");
    set.camera_error = !has("--no-camera-error");
    set.shadow_in_mask = has("--shadow");
    set.fix_exposure = !has("--no-fix-exposure");
    set.lineup = !has("--no-lineup");
    if let Some(s) = get("--ssim") {
        set.ssim = s.parse().unwrap();
    }
    let mut rates = Rates::default();
    for (i, a) in args.iter().enumerate() {
        if a == "--rate" {
            let (k, v) = args[i + 1].split_once('=').unwrap();
            let v: F = v.parse().unwrap();
            match k {
                "means" => rates.means = v,
                "log_scales" => rates.log_scales = v,
                "quats" => rates.quats = v,
                "opac" => rates.opac = v,
                "sh0" => rates.sh0 = v,
                "sh1" => rates.sh1 = v,
                "tone" => rates.tone = v,
                "cam_w" => rates.cam_w = v,
                "cam_v" => rates.cam_v = v,
                "cam_from" => rates.cam_from = v,
                "cam_end" => rates.cam_end = v,
                "tone_end" => rates.tone_end = v,
                "flat" => rates.flat_penalty = v,
                "wide" => rates.wide_penalty = v,
                "opreg" => rates.opacity_penalty = v,
                "top" => rates.top = v,
                "reloc" => rates.reloc_every = v as usize,
                "opac0" => rates.opac0 = v,
                "reloc_error" => rates.reloc_error = v,
                "hull_miss" => rates.hull_miss = v,
                "means_end" => rates.means_end = v,
                "rest_end" => rates.rest_end = v,
                _ => panic!("unknown rate {k}"),
            }
        }
    }
    let run: usize = get("--run").map(|s| s.parse().unwrap()).unwrap_or(set.steps);
    let every: usize = get("--every").map(|s| s.parse().unwrap()).unwrap_or(250);
    let t0 = Instant::now();
    let obj = get("--object").map(|name| *OBJECTS.iter().find(|o| o.name() == name).expect("unknown object")).unwrap_or(OBJECTS[0]);
    let scene = Scene::render_all(scene_seed, res, obj);
    let t_scene = t0.elapsed().as_secs_f64();
    let extra = scene.shadow_extra();
    let mean_extra = extra.iter().sum::<F>() / extra.len() as F;
    let max_extra = extra.iter().cloned().fold(0.0, F::max);
    if let Some(path) = get("--views") {
        // every view: the picture as drawn | the true mask | the naive mask (shadow counted)
        let np = res * res;
        let width = 3 * res;
        let mut img = vec![0u8; 3 * width * res * scene.plans.len()];
        for (r, im) in scene.images.iter().enumerate() {
            let g = scene.plans[r].gain;
            for i in 0..np {
                let (x, y) = (i % res, i / res);
                for c in 0..3 {
                    let pic = (g * im.obj[c * np + i]).min(im.cov[i]) + im.ground[c * np + i];
                    for (col, val) in [(0, pic), (1, im.cov[i]), (2, im.naive[i])] {
                        img[((r * res + y) * width + col * res + x) * 3 + c] = (val.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    }
                }
            }
        }
        let mut out = format!("P6\n{} {}\n255\n", width, res * scene.plans.len()).into_bytes();
        out.extend_from_slice(&img);
        std::fs::write(&path, out).unwrap();
        for (k, e) in extra.iter().enumerate() {
            eprintln!("view {k}: eye height {:.2}, naive mask adds {:.3}", scene.plans[k].truth.center().y, e);
        }
    }
    let t1 = Instant::now();
    let mut tr = Trainer::new(&scene, set.clone(), rates.clone());
    let t_init = t1.elapsed().as_secs_f64();
    let (cd0, cp0) = tr.camera_error(&scene, true);
    let score0 = tr.held_out(&scene);
    println!(
        "{{\"res\": {res}, \"views_s\": {t_scene:.2}, \"init_s\": {t_init:.3}, \"shadow_extra_mean\": {mean_extra:.4}, \"shadow_extra_max\": {max_extra:.4}, \"camera_deg_given\": {cd0:.3}, \"camera_px_given\": {cp0:.3}, \"exposure_err_given\": {:.4}, \"held0\": {score0:.4}, \"settings\": \"{set:?}\"}}",
        tr.exposure_error(&scene, true)
    );
    let mut train_s = 0.0;
    let mut blends = 0u64;
    let mut done = 0;
    while done < run {
        let n = every.min(run - done);
        let t = Instant::now();
        for _ in 0..n {
            tr.step();
            blends += tr.blends();
        }
        train_s += t.elapsed().as_secs_f64();
        done += n;
        let held = tr.held_out(&scene);
        let (cd, cp) = tr.camera_error(&scene, false);
        println!(
            "{{\"step\": {done}, \"train_s\": {train_s:.2}, \"steps_per_s\": {:.1}, \"held\": {held:.4}, \"loss\": {:.4}, \"alive\": {}, \"relocated\": {}, \"camera_deg\": {cd:.3}, \"camera_px\": {cp:.3}, \"exposure_err\": {:.4}, \"blends_per_step\": {}}}",
            done as f64 / train_s,
            tr.last_loss,
            tr.alive(),
            tr.relocated,
            tr.exposure_error(&scene, false),
            blends / done as u64
        );
    }
    if has("--gains") {
        for &k in &tr.trained {
            eprintln!("view {k:2}: true gain {:.3}, fitted {:.3}, eye height {:.2}", scene.plans[k].gain, tr.gain_of(k), scene.plans[k].truth.center().y);
        }
    }
    if has("--profile") {
        // where a step's time goes: drawing, drawing + loss (with and without SSIM), and the whole step
        let k = tr.trained[0];
        let cam = tr.views[k].cam;
        let (fg, mask) = (tr.views[k].fg.clone(), tr.views[k].mask.clone());
        let mut work = Work::new(res, res);
        let mut grads = splatweave_trainer::splat::Grads::new(tr.g.n);
        let reps = 200;
        let t = Instant::now();
        for _ in 0..reps {
            work.raster.forward(&tr.g, &cam);
        }
        let fwd = t.elapsed().as_secs_f64() / reps as f64 * 1e3;
        let t = Instant::now();
        for _ in 0..reps {
            view_loss(&mut work, &tr.g, &cam, 1.0, [0.3, 0.5, 0.7], &fg, &mask, 0.0, None);
        }
        let fwd_l1 = t.elapsed().as_secs_f64() / reps as f64 * 1e3;
        let t = Instant::now();
        for _ in 0..reps {
            view_loss(&mut work, &tr.g, &cam, 1.0, [0.3, 0.5, 0.7], &fg, &mask, 0.2, None);
        }
        let fwd_ssim = t.elapsed().as_secs_f64() / reps as f64 * 1e3;
        let t = Instant::now();
        for _ in 0..reps {
            grads.zero();
            view_loss(&mut work, &tr.g, &cam, 1.0, [0.3, 0.5, 0.7], &fg, &mask, 0.0, Some(&mut grads));
        }
        let back_l1 = t.elapsed().as_secs_f64() / reps as f64 * 1e3;
        let t = Instant::now();
        for _ in 0..reps {
            grads.zero();
            view_loss(&mut work, &tr.g, &cam, 1.0, [0.3, 0.5, 0.7], &fg, &mask, 0.2, Some(&mut grads));
        }
        let back_ssim = t.elapsed().as_secs_f64() / reps as f64 * 1e3;
        let t = Instant::now();
        for _ in 0..reps {
            tr.step();
        }
        let step = t.elapsed().as_secs_f64() / reps as f64 * 1e3;
        println!("{{\"ms_forward\": {fwd:.2}, \"ms_forward_l1\": {fwd_l1:.2}, \"ms_forward_ssim\": {fwd_ssim:.2}, \"ms_with_backward_l1\": {back_l1:.2}, \"ms_with_backward_ssim\": {back_ssim:.2}, \"ms_step\": {step:.2}}}");
    }
    if let Some(path) = get("--sheet") {
        // held-out views: truth | fit | difference x4, one row each; then trained views 1, 2, 3 the same way
        let np = res * res;
        let rows: Vec<usize> = tr.held.iter().cloned().chain([1usize, 2, 3]).collect();
        let mut img = vec![0u8; 3 * res * 3 * res * rows.len()];
        let width = 3 * res;
        for (r, &k) in rows.iter().enumerate() {
            let im = &scene.images[k];
            let held = tr.views[k].held;
            let cam = if held { scene.plans[k].truth } else { tr.views[k].cam };
            let gain = if held { 1.0 } else { tr.gain_of(k) };
            let mut pix = vec![0.0; 3 * np];
            let mut al = vec![0.0; np];
            tr.render(&cam, gain, BACKDROP, &mut pix, &mut al);
            for i in 0..np {
                let (x, y) = (i % res, i / res);
                for c in 0..3 {
                    let given = if held { im.obj[c * np + i] + BACKDROP.get(c) * (1.0 - im.cov[i]) } else { tr.views[k].fg[c * np + i] + BACKDROP.get(c) * (1.0 - tr.views[k].mask[i]) };
                    let fit = pix[c * np + i];
                    let d = ((fit - given).abs() * 4.0).min(1.0);
                    for (col, val) in [(0, given), (1, fit), (2, d)] {
                        let o = ((r * res + y) * width + col * res + x) * 3 + c;
                        img[o] = (val.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    }
                }
            }
        }
        let mut out = format!("P6\n{} {}\n255\n", width, res * rows.len()).into_bytes();
        out.extend_from_slice(&img);
        std::fs::write(&path, out).unwrap();
        let _ = v3(0.0, 0.0, 0.0);
    }
    if let Some(path) = get("--ply") {
        std::fs::write(&path, splatweave_trainer::export::ply(&tr.g, "made by bench")).unwrap();
    }
}
