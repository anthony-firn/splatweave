//! The from-scratch check (plan 3.5: every 8 clips), COLMAP's incremental mapping in small: a first pair from the
//! essential matrix (at least 50 inliers and 4 degrees between them, c5's init options), then frames registered one
//! by one by PnP (most points first, at least 15 inliers), their points triangulated (tri.rs), the model adjusted as a whole
//! each time it has grown by a fifth (the lens held at f0, as c5 maps with the shared focal held). When no more frames
//! can be placed, the next model starts from the frames left (c5: multiple_models), and the largest is kept.


use crate::geom::{self, Cam};
use crate::tri::{Graph, Tri};
use crate::math::{self, V3};
use crate::pipeline::{clips, PairMatches, SolveOptions, Solver};
use crate::pnp;
use crate::sift::Features;
use crate::twoview;

#[derive(Clone, Debug)]
pub struct ModelStats {
    pub frames: usize,
    pub points: usize,
    pub reproj_px: f64,
    pub first_pair: (String, String),
}

crate::serialize_fields!(ModelStats { frames, points, reproj_px, first_pair });

const INIT_MIN_INLIERS: usize = 50;
const INIT_MIN_DEG: f64 = 4.0;
const MAX_MODELS: usize = 8;

fn uvs(feats: &[Features], f: usize, k: u32) -> [f64; 2] {
    let p = feats[f].kp[k as usize];
    [p.x as f64, p.y as f64]
}

/// relative pose of b against a from their matches (a at the origin): (cam a, cam b, median angle deg, points in front)
fn first_pair(feats: &[Features], a: usize, b: usize, m: &[(u32, u32)], f0: f64) -> Option<(Cam, Cam, f64, usize)> {
    let x1: Vec<[f64; 2]> = m.iter().map(|&(i, _)| uvs(feats, a, i)).collect();
    let x2: Vec<[f64; 2]> = m.iter().map(|&(_, j)| uvs(feats, b, j)).collect();
    let f = twoview::eight_point(&x1, &x2)?;
    let k = [[f0, 0.0, 640.0], [0.0, f0, 360.0], [0.0, 0.0, 1.0]];
    let e = math::mm(&math::tr(&k), &math::mm(&f, &k));
    let ca = Cam { r: math::eye(), c: [0.0; 3], f: f0, pp: [640.0, 360.0] };
    let mut best: Option<(Cam, Cam, f64, usize)> = None;
    for (r, t) in twoview::decompose_essential(&e) {
        let cb = Cam { r, c: math::scale(math::mtv(&r, t), -1.0), f: f0, pp: [640.0, 360.0] };
        let mut angles = Vec::new();
        for (p, q) in x1.iter().zip(&x2) {
            if let Some(x) = geom::triangulate(&[ca, cb], &[*p, *q]) {
                let ok = ca.to_cam(x)[2] > 0.0 && cb.to_cam(x)[2] > 0.0;
                let ea = ca.project(x).map_or(f64::INFINITY, |u| ((u[0] - p[0]) * (u[0] - p[0]) + (u[1] - p[1]) * (u[1] - p[1])).sqrt());
                let eb = cb.project(x).map_or(f64::INFINITY, |u| ((u[0] - q[0]) * (u[0] - q[0]) + (u[1] - q[1]) * (u[1] - q[1])).sqrt());
                if ok && ea < 4.0 && eb < 4.0 {
                    angles.push(geom::tri_angle(ca.c, cb.c, x));
                }
            }
        }
        let cnt = angles.len();
        if best.as_ref().map_or(true, |b| cnt > b.3) {
            let med = if angles.is_empty() { 0.0 } else { math::median(&mut angles) };
            best = Some((ca, cb, med, cnt));
        }
    }
    best
}

/// -> each model's stats, and the cameras of the largest (None for frames it does not hold)
pub fn map(names: &[String], feats: &[Features], matches: &[PairMatches], f0: f64, opt: &SolveOptions) -> (Vec<ModelStats>, Option<Vec<Option<Cam>>>) {
    let n = names.len();
    let n_kp: Vec<usize> = feats.iter().map(|f| f.len()).collect();
    let graph = Graph::new(&n_kp, matches);
    let (clip, clip_names) = clips(names);
    let mut free = vec![true; n];
    let mut models: Vec<ModelStats> = Vec::new();
    let mut best: Option<Vec<Option<Cam>>> = None;
    let mut best_size = 0;
    let mut tried_pairs = std::collections::BTreeSet::new();
    while models.len() < MAX_MODELS {
        // first pair: the most inliers among free frames, with enough angle
        let mut cand: Vec<&PairMatches> = matches.iter().filter(|((a, b), m)| free[*a] && free[*b] && m.len() >= INIT_MIN_INLIERS && !tried_pairs.contains(&(*a, *b))).collect();
        cand.sort_by(|x, y| y.1.len().cmp(&x.1.len()).then(x.0.cmp(&y.0)));
        let mut start = None;
        // in order of inliers until one has the angle (the strongest pairs are often the nearest frames)
        for ((a, b), m) in cand.iter() {
            tried_pairs.insert((*a, *b));
            if let Some((ca, cb, deg, cnt)) = first_pair(feats, *a, *b, m, f0) {
                if deg >= INIT_MIN_DEG && cnt >= INIT_MIN_INLIERS {
                    start = Some((*a, *b, ca, cb));
                    break;
                }
            }
        }
        let Some((a, b, ca, cb)) = start else { break };
        let mut cams: Vec<Option<Cam>> = vec![None; n];
        cams[a] = Some(ca);
        cams[b] = Some(cb);
        let mut tri = Tri::new(&graph, feats, opt.tri.clone());
        tri.create(&cams, a);
        let mut failed = vec![0usize; n];
        let mut last_ba = 2usize;
        // the whole model adjusted (lens held); its points are then drawn again from the adjusted cameras
        let adjust_all = |cams: &[Option<Cam>], pts: &[Option<(V3, Vec<(u32, u32)>)>], iters: usize| -> (f64, Vec<Option<Cam>>) {
            let keep = vec![None; n];
            let o = SolveOptions { iters, ..opt.clone() };
            let mut s = Solver::new(names, feats, cams, pts, &clip, clip_names.len(), &keep, &o);
            let held: Vec<bool> = vec![false; n];
            let fix_focal = vec![true; n];
            s.hold(&held, &fix_focal);
            s.run(&o);
            s.filter(o.filter_px, o.min_obs);
            let rep = s.run(&o);
            (rep.reproj_px, s.result().0)
        };
        let redraw = |cams: &[Option<Cam>]| -> Tri {
            let mut t = Tri::new(&graph, feats, opt.tri.clone());
            for f in 0..n {
                t.create(cams, f);
            }
            t
        };
        loop {
            let mut next: Option<(usize, usize)> = None;
            for i in 0..n {
                if !free[i] || cams[i].is_some() || failed[i] >= 3 {
                    continue;
                }
                let c = tri.correspondences(i).len();
                if c >= opt.pnp.min_inliers && next.map_or(true, |x| c > x.1) {
                    next = Some((i, c));
                }
            }
            let Some((i, _)) = next else { break };
            let corr = tri.correspondences(i);
            let xs: Vec<V3> = corr.iter().map(|&(_, p)| tri.xyz[p]).collect();
            let uv: Vec<[f64; 2]> = corr.iter().map(|&(k, _)| uvs(feats, i, k)).collect();
            match pnp::pnp_ransac(&xs, &uv, f0, [640.0, 360.0], &opt.pnp, 9000 + i as u64) {
                Some((cam, _)) => {
                    cams[i] = Some(cam);
                    tri.extend(&cams, i);
                    tri.create(&cams, i);
                    let size = cams.iter().filter(|c| c.is_some()).count();
                    if size >= last_ba + 3 && size as f64 >= 1.3 * last_ba as f64 {
                        cams = adjust_all(&cams, &tri.export(), 40).1;
                        tri = redraw(&cams);
                        last_ba = cams.iter().filter(|c| c.is_some()).count().max(2);
                    }
                }
                None => failed[i] += 1,
            }
        }
        let (reproj, c2) = adjust_all(&cams, &tri.export(), opt.iters);
        cams = c2;
        tri = redraw(&cams);
        let size = cams.iter().filter(|c| c.is_some()).count();
        for i in 0..n {
            if cams[i].is_some() {
                free[i] = false;
            }
        }
        // the two first frames are used even if the adjustment dropped them
        free[a] = false;
        free[b] = false;
        models.push(ModelStats { frames: size, points: tri.count().0, reproj_px: reproj, first_pair: (names[a].clone(), names[b].clone()) });
        if size > best_size {
            best_size = size;
            best = Some(cams);
        }
        if free.iter().filter(|&&f| f).count() < 2 {
            break;
        }
    }
    (models, best)
}
