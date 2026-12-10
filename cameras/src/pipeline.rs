//! The flows on frames already turned into features: matching over pairs, the joint re-solve that starts from the
//! current cameras, the similarity onto the world and the moves c5 decides a write by.


use crate::ba::{self, BaOptions, Obs, Tie};
use crate::geom::{Cam, TriOptions};
use crate::tri::{Graph, Tri};
use crate::math::{self, V3};
use crate::matching::{self, clip_of, Desc16, MatchOptions};
use crate::par;
use crate::pnp::{self, PnpOptions};
use crate::sift::Features;
use crate::twoview::{self, TwoViewOptions};

pub type PairMatches = ((usize, usize), Vec<(u32, u32)>);

fn pair_seed(a: usize, b: usize) -> u64 {
    (a as u64) << 32 ^ (b as u64) ^ 0x5bd1e995
}

/// Match and verify the given pairs. -> the pairs that hold, with their inlier matches (in the order of `pairs`).
pub fn match_pairs(feats: &[Features], pairs: &[(usize, usize)], mo: &MatchOptions, tv: &TwoViewOptions) -> Vec<PairMatches> {
    let d16: Vec<Desc16> = par::map(feats, Desc16::new);
    let out = par::map(pairs, |&(a, b)| {
        let m = matching::match_pair(&d16[a], &d16[b], mo);
        if m.len() < tv.min_inliers {
            return None;
        }
        let x1: Vec<[f64; 2]> = m.iter().map(|&(i, _)| [feats[a].kp[i as usize].x as f64, feats[a].kp[i as usize].y as f64]).collect();
        let x2: Vec<[f64; 2]> = m.iter().map(|&(_, j)| [feats[b].kp[j as usize].x as f64, feats[b].kp[j as usize].y as f64]).collect();
        let (_, inl) = twoview::verify(&x1, &x2, tv, pair_seed(a, b))?;
        Some(((a, b), m.iter().zip(&inl).filter(|(_, &k)| k).map(|(p, _)| *p).collect::<Vec<_>>()))
    });
    out.into_iter().flatten().collect()
}

#[derive(Clone, Debug)]
pub struct SolveOptions {
    pub target: V3,
    /// log focal: a frame from its clip's, a clip from the shared one (c5 WEAVE_RESOLVE_PRIOR)
    pub prior: f64,
    /// log focal: the shared focal from the held value (c5 WEAVE_RESOLVE_HOLD)
    pub hold: f64,
    /// px: the shared focal held near this (the last solve's), None at the first solve
    pub held: Option<f64>,
    /// log focal: frames a solve before placed, from that solve's (c5 WEAVE_RESOLVE_KEEP)
    pub keep: f64,
    /// the views' cameras must move more than this (90th percentile, or any by 3x) for a write (c5 WEAVE_RESOLVE_MOVE)
    pub move_frac: f64,
    /// share of the frames that must register, else the world is kept
    pub min_registered: f64,
    pub tri: TriOptions,
    pub pnp: PnpOptions,
    /// observations past this (px) are dropped after the first adjustment (COLMAP's filter)
    pub filter_px: f64,
    /// a frame registers with at least this many observations
    pub min_obs: usize,
    pub iters: usize,
}

impl Default for SolveOptions {
    fn default() -> Self {
        SolveOptions {
            target: [0.0, 0.6, 0.0],
            prior: 0.02,
            hold: 0.0005,
            held: None,
            keep: 0.005,
            move_frac: 0.03,
            min_registered: 0.95,
            tri: TriOptions::default(),
            pnp: PnpOptions::default(),
            filter_px: 4.0,
            min_obs: 15,
            iters: 150,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SolveStats {
    pub frames: usize,
    pub registered: usize,
    pub points: usize,
    pub observations: usize,
    pub reproj_px: f64,
    pub iterations: Vec<usize>,
    pub shared_f: Option<f64>,
    pub focal: [f64; 3],
    pub held_at: Option<f64>,
    pub kept_focal: usize,
    pub replaced: Vec<String>,
    pub unregistered: Vec<String>,
    /// points created (some later removed)
    pub tracks: usize,
    pub pairs: usize,
    pub factor_values: usize,
    /// unknowns in the second adjustment's dense tail
    pub dense_m: usize,
    /// time (ms) of the points from the match graph and the frames placed again
    pub tri_ms: f64,
    /// time (ms) of the two adjustments: linearise, reduce, factor (sparse), factor (dense tail), solve, step
    pub ba_ms: [f64; 6],
}

crate::serialize_fields!(SolveStats { frames, registered, points, observations, reproj_px, iterations, shared_f, focal, held_at, kept_focal, replaced, unregistered, tracks, pairs, factor_values, dense_m, tri_ms, ba_ms });

pub struct Solve {
    pub cams: Vec<Option<Cam>>,
    pub points: Vec<V3>,
    pub point_err: Vec<f64>,
    pub track_len: Vec<usize>,
    pub clip_f: Vec<(String, f64)>,
    pub stats: SolveStats,
}

/// clip index of each frame (CLIP_fNN; any other name a clip of its own), and the clip names
pub fn clips(names: &[String]) -> (Vec<usize>, Vec<String>) {
    let mut cn: Vec<String> = names.iter().map(|n| clip_of(n).0.to_string()).collect();
    cn.sort();
    cn.dedup();
    let idx = names.iter().map(|n| cn.binary_search(&clip_of(n).0.to_string()).unwrap()).collect();
    (idx, cn)
}

/// The joint re-solve from the current cameras (plan 3.5): points from the match graph and the cameras (tri.rs), frames
/// without a camera (or with too few points on theirs) placed by PnP, then every frame's pose and focal and the points
/// in one adjustment under c5's focal priors, the far observations dropped and adjusted once more.
/// `world`: the current cameras (None: not placed yet). `keep`: per frame, the focal of the solve that placed it.
pub fn solve_warm(names: &[String], feats: &[Features], world: &[Option<Cam>], matches: &[PairMatches], keep: &[Option<f64>], opt: &SolveOptions) -> Solve {
    let n = names.len();
    let n_kp: Vec<usize> = feats.iter().map(|f| f.len()).collect();
    let graph = Graph::new(&n_kp, matches);
    let (clip, clip_names) = clips(names);
    let mut cams: Vec<Option<Cam>> = world.to_vec();
    let t_tri = crate::clock::now_ms();
    let mut tri = Tri::new(&graph, feats, opt.tri.clone());
    for f in 0..n {
        tri.create(&cams, f);
    }
    // frames with too few points seen from their camera: placed again by PnP on the points their matches hold
    let seen = tri.per_frame(n);
    let mut replaced = Vec::new();
    let lens_of = |i: usize, cams: &[Option<Cam>]| -> f64 {
        if let Some(c) = world[i] {
            return c.f;
        }
        let mut fs: Vec<f64> = (0..n).filter(|&k| clip[k] == clip[i]).filter_map(|k| cams[k].map(|c| c.f)).collect();
        if fs.is_empty() {
            fs = cams.iter().flatten().map(|c| c.f).collect();
        }
        math::median(&mut fs)
    };
    for i in 0..n {
        if cams[i].is_some() && seen[i] >= opt.min_obs {
            continue;
        }
        let corr = tri.correspondences(i);
        let xs: Vec<V3> = corr.iter().map(|&(_, p)| tri.xyz[p]).collect();
        let uv: Vec<[f64; 2]> = corr.iter().map(|&(k, _)| [feats[i].kp[k as usize].x as f64, feats[i].kp[k as usize].y as f64]).collect();
        let pp = world[i].map_or([640.0, 360.0], |c| c.pp);
        if let Some((cam, _)) = pnp::pnp_ransac(&xs, &uv, lens_of(i, &cams), pp, &opt.pnp, 1000 + i as u64) {
            cams[i] = Some(cam);
            replaced.push(names[i].clone());
            tri.extend(&cams, i);
            tri.create(&cams, i);
        } else {
            cams[i] = None;
        }
    }
    let tri = tri.export();
    let tri_ms = crate::clock::now_ms() - t_tri;
    // the adjustment's unknowns: the frames with cameras, the points that hold
    let mut s = Solver::new(names, feats, &cams, &tri, &clip, clip_names.len(), keep, opt);
    let r1 = s.run(opt);
    s.filter(opt.filter_px, opt.min_obs);
    let r2 = s.run(opt);
    let (out_cams, points, point_err, track_len) = s.result();
    let reg: Vec<usize> = (0..n).filter(|&i| out_cams[i].is_some()).collect();
    let mut fs: Vec<f64> = reg.iter().map(|&i| out_cams[i].unwrap().f).collect();
    let focal = if fs.is_empty() { [f64::NAN; 3] } else { [math::percentile(&mut fs, 0.0), math::percentile(&mut fs, 50.0), math::percentile(&mut fs, 100.0)] };
    let clip_f = clip_names.iter().cloned().zip(r2.clip_f.iter().cloned()).collect();
    Solve {
        stats: SolveStats {
            frames: n,
            registered: reg.len(),
            points: points.len(),
            observations: r2.observations,
            reproj_px: r2.reproj_px,
            iterations: vec![r1.iterations, r2.iterations],
            shared_f: r2.shared_f,
            focal,
            held_at: opt.held,
            kept_focal: keep.iter().filter(|k| k.is_some()).count(),
            replaced,
            unregistered: (0..n).filter(|&i| out_cams[i].is_none()).map(|i| names[i].clone()).collect(),
            tracks: tri.len(),
            pairs: matches.len(),
            factor_values: r2.factor_values,
            dense_m: r2.dense_m,
            tri_ms,
            ba_ms: std::array::from_fn(|k| r1.ms[k] + r2.ms[k]),
        },
        cams: out_cams,
        points,
        point_err,
        track_len,
        clip_f,
    }
}

/// The adjustment's state: the registered frames, the points and their observations.
pub struct Solver<'a> {
    feats: &'a [Features],
    /// global frame index of each adjusted frame
    frames: Vec<usize>,
    cams: Vec<Cam>,
    points: Vec<V3>,
    /// (frame index into `frames`, point, keypoint)
    obs: Vec<(u32, u32, u32)>,
    clip: Vec<usize>,
    n_clips: usize,
    keep: Vec<Option<f64>>,
    fixed: Vec<bool>,
    fix_focal: Vec<bool>,
    tie: bool,
    pub last: Option<ba::BaReport>,
    n_all: usize,
}

impl<'a> Solver<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        names: &[String],
        feats: &'a [Features],
        cams: &[Option<Cam>],
        tri: &[Option<(V3, Vec<(u32, u32)>)>],
        clip: &[usize],
        n_clips: usize,
        keep: &[Option<f64>],
        _opt: &SolveOptions,
    ) -> Self {
        let n = names.len();
        let frames: Vec<usize> = (0..n).filter(|&i| cams[i].is_some()).collect();
        let mut local = vec![u32::MAX; n];
        for (k, &i) in frames.iter().enumerate() {
            local[i] = k as u32;
        }
        let mut points = Vec::new();
        let mut obs = Vec::new();
        for t in tri.iter().flatten() {
            let pid = points.len() as u32;
            let mut cnt = 0;
            for &(f, _) in &t.1 {
                if local[f as usize] != u32::MAX {
                    cnt += 1;
                }
            }
            if cnt < 2 {
                continue;
            }
            points.push(t.0);
            for &(f, k) in &t.1 {
                if local[f as usize] != u32::MAX {
                    obs.push((local[f as usize], pid, k));
                }
            }
        }
        Solver {
            feats,
            cams: frames.iter().map(|&i| cams[i].unwrap()).collect(),
            clip: frames.iter().map(|&i| clip[i]).collect(),
            keep: frames.iter().map(|&i| keep[i]).collect(),
            fixed: vec![false; frames.len()],
            fix_focal: vec![false; frames.len()],
            frames,
            points,
            obs,
            n_clips,
            tie: true,
            last: None,
            n_all: n,
        }
    }

    /// hold some frames (pose and focal) and the focal of others; no focal tie (placement onto known frames)
    pub fn hold(&mut self, fixed: &[bool], fix_focal: &[bool]) {
        self.fixed = self.frames.iter().map(|&i| fixed[i]).collect();
        self.fix_focal = self.frames.iter().map(|&i| fix_focal[i]).collect();
        self.tie = false;
    }

    fn ba_obs(&self) -> Vec<Obs> {
        self.obs
            .iter()
            .map(|&(f, p, k)| {
                let kp = self.feats[self.frames[f as usize]].kp[k as usize];
                Obs { frame: f, point: p, uv: [kp.x as f64, kp.y as f64] }
            })
            .collect()
    }

    pub fn run(&mut self, opt: &SolveOptions) -> ba::BaReport {
        let obs = self.ba_obs();
        let mut bo = BaOptions::new(self.cams.len());
        bo.iters = opt.iters;
        bo.keep = self.keep.clone();
        bo.keep_sigma = opt.keep;
        bo.fixed = self.fixed.clone();
        bo.fix_focal = self.fix_focal.clone();
        if self.tie {
            bo.tie = Some(Tie {
                clip: self.clip.clone(),
                n_clips: self.n_clips,
                s_frame: opt.prior,
                s_clip: opt.prior,
                held: opt.held.map(|f| (f, opt.hold)),
            });
        }
        let rep = ba::adjust(&mut self.cams, &mut self.points, &obs, &bo);
        self.last = Some(rep.clone());
        rep
    }

    /// drop observations past `px`, points left with fewer than 2, frames left with fewer than `min_obs`
    pub fn filter(&mut self, px: f64, min_obs: usize) {
        let rep = match &self.last {
            Some(r) => r,
            None => return,
        };
        let keep_obs: Vec<bool> = rep.obs_err.iter().map(|e| e.is_finite() && *e <= px).collect();
        loop {
            let mut per_frame = vec![0usize; self.cams.len()];
            let mut per_point = vec![0usize; self.points.len()];
            for (k, &(f, p, _)) in self.obs.iter().enumerate() {
                if keep_obs[k] {
                    per_point[p as usize] += 1;
                }
                let _ = f;
            }
            for (k, &(f, p, _)) in self.obs.iter().enumerate() {
                if keep_obs[k] && per_point[p as usize] >= 2 {
                    per_frame[f as usize] += 1;
                }
            }
            let drop_frames: Vec<bool> = per_frame.iter().enumerate().map(|(i, &c)| c < min_obs && !self.fixed[i]).collect();
            // rebuild
            let mut fmap = vec![u32::MAX; self.cams.len()];
            let mut frames = Vec::new();
            let mut cams = Vec::new();
            let mut clip = Vec::new();
            let mut keepf = Vec::new();
            let mut fixed = Vec::new();
            let mut fixf = Vec::new();
            for i in 0..self.cams.len() {
                if !drop_frames[i] {
                    fmap[i] = frames.len() as u32;
                    frames.push(self.frames[i]);
                    cams.push(self.cams[i]);
                    clip.push(self.clip[i]);
                    keepf.push(self.keep[i]);
                    fixed.push(self.fixed[i]);
                    fixf.push(self.fix_focal[i]);
                }
            }
            let mut cnt = vec![0usize; self.points.len()];
            for (k, &(f, p, _)) in self.obs.iter().enumerate() {
                if keep_obs[k] && fmap[f as usize] != u32::MAX {
                    cnt[p as usize] += 1;
                }
            }
            let mut pmap = vec![u32::MAX; self.points.len()];
            let mut points = Vec::new();
            for (p, &c) in cnt.iter().enumerate() {
                if c >= 2 {
                    pmap[p] = points.len() as u32;
                    points.push(self.points[p]);
                }
            }
            let mut obs = Vec::new();
            let mut kept = Vec::new();
            for (k, &(f, p, kp)) in self.obs.iter().enumerate() {
                if keep_obs[k] && fmap[f as usize] != u32::MAX && pmap[p as usize] != u32::MAX {
                    obs.push((fmap[f as usize], pmap[p as usize], kp));
                    kept.push(true);
                }
            }
            let any_drop = drop_frames.iter().any(|&d| d);
            self.frames = frames;
            self.cams = cams;
            self.clip = clip;
            self.keep = keepf;
            self.fixed = fixed;
            self.fix_focal = fixf;
            self.points = points;
            self.obs = obs;
            if !any_drop {
                break;
            }
            // (a frame dropped may leave points with one observation: once more)
            return self.filter_again(min_obs);
        }
    }

    fn filter_again(&mut self, min_obs: usize) {
        self.last = Some(ba::BaReport { obs_err: vec![0.0; self.obs.len()], ..Default::default() });
        self.filter(f64::INFINITY, min_obs);
    }

    /// -> per global frame its camera (None: not registered), the points, their mean error, their track lengths
    pub fn result(&self) -> (Vec<Option<Cam>>, Vec<V3>, Vec<f64>, Vec<usize>) {
        let mut out = vec![None; self.n_all];
        for (k, &i) in self.frames.iter().enumerate() {
            out[i] = Some(self.cams[k]);
        }
        let mut tl = vec![0usize; self.points.len()];
        for &(_, p, _) in &self.obs {
            tl[p as usize] += 1;
        }
        let pe = self.last.as_ref().map(|r| r.point_err.clone()).unwrap_or_default();
        (out, self.points.clone(), pe, tl)
    }
}

#[derive(Clone, Debug)]
pub struct Moves {
    pub median: f64,
    pub p90: f64,
    pub max: f64,
    pub count: usize,
    pub rot_deg_median: f64,
    pub centre_pct_median: f64,
    pub focal_pct_median: f64,
}

crate::serialize_fields!(Moves { median, p90, max, count, rot_deg_median, centre_pct_median, focal_pct_median });

#[derive(Clone, Debug)]
pub struct Laid {
    pub scale: f64,
    pub miss_m_median: f64,
    pub miss_m_max: f64,
    /// the views' cameras (c5's measure: max of centre move over distance and |log focal ratio|), percent
    pub views_moved_pct: Option<Moves>,
    /// every frame's, percent
    pub frames_moved_pct: Moves,
    pub due: bool,
}

crate::serialize_fields!(Laid { scale, miss_m_median, miss_m_max, views_moved_pct, frames_moved_pct, due });

/// The similarity over every frame both have (rotation mean, then scale and shift; the worst tenth left out once), as
/// c5 lays a solve onto the world. -> the cameras in the world's frame.
pub fn lay_onto(cams: &[Option<Cam>], world: &[Option<Cam>]) -> Option<(Vec<Option<Cam>>, f64, f64, f64)> {
    let common: Vec<usize> = (0..cams.len()).filter(|&i| cams[i].is_some() && world[i].is_some()).collect();
    if common.len() < 3 {
        return None;
    }
    let a: Vec<V3> = common.iter().map(|&i| cams[i].unwrap().c).collect();
    let b: Vec<V3> = common.iter().map(|&i| world[i].unwrap().c).collect();
    let mut used = vec![true; common.len()];
    let (mut r, mut s, mut t) = (math::eye(), 1.0, [0.0; 3]);
    let mut miss = vec![0.0; common.len()];
    for _ in 0..2 {
        let mut m = [[0.0; 3]; 3];
        for (k, &i) in common.iter().enumerate() {
            if !used[k] {
                continue;
            }
            // world c2w @ solve c2w^T = rw^T rs
            let q = math::mm(&math::tr(&world[i].unwrap().r), &cams[i].unwrap().r);
            for x in 0..3 {
                for y in 0..3 {
                    m[x][y] += q[x][y];
                }
            }
        }
        r = math::nearest_rotation(&m);
        let ar: Vec<V3> = a.iter().map(|x| math::mv(&r, *x)).collect();
        let nu = used.iter().filter(|&&u| u).count() as f64;
        let (mut ma, mut mb) = ([0.0; 3], [0.0; 3]);
        for k in 0..common.len() {
            if used[k] {
                ma = math::add(ma, ar[k]);
                mb = math::add(mb, b[k]);
            }
        }
        ma = math::scale(ma, 1.0 / nu);
        mb = math::scale(mb, 1.0 / nu);
        let (mut num, mut den) = (0.0, 0.0);
        for k in 0..common.len() {
            if used[k] {
                let da = math::sub(ar[k], ma);
                num += math::dot(da, math::sub(b[k], mb));
                den += math::dot(da, da);
            }
        }
        s = num / den;
        t = math::sub(mb, math::scale(ma, s));
        for k in 0..common.len() {
            miss[k] = math::norm(math::sub(math::add(math::scale(ar[k], s), t), b[k]));
        }
        let mut mm = miss.clone();
        let p90 = math::percentile(&mut mm, 90.0);
        for k in 0..common.len() {
            used[k] = miss[k] <= p90;
        }
    }
    let out = cams
        .iter()
        .map(|c| {
            c.map(|c| Cam {
                r: math::mm(&c.r, &math::tr(&r)),
                c: math::add(math::scale(math::mv(&r, c.c), s), t),
                f: c.f,
                pp: c.pp,
            })
        })
        .collect();
    let mut mm = miss.clone();
    let med = math::median(&mut mm);
    let mx = miss.iter().cloned().fold(0.0, f64::max);
    Some((out, s, med, mx))
}

/// c5's move of one camera against the world's: (max of centre move / distance and |log focal|, centre, focal, rot deg)
pub fn camera_move(new: &Cam, old: &Cam, target: V3) -> (f64, f64, f64, f64) {
    let d0 = math::norm(math::sub(old.c, target));
    let c = math::norm(math::sub(new.c, old.c)) / d0;
    let fo = math::ln(new.f / old.f);
    let rot = math::angle_deg(&old.r, &new.r);
    (c.max(fo.abs()), c, fo, rot)
}

fn moves_of(rows: &[(f64, f64, f64, f64)]) -> Moves {
    let mut mv: Vec<f64> = rows.iter().map(|r| r.0).collect();
    let mut rot: Vec<f64> = rows.iter().map(|r| r.3).collect();
    let mut cen: Vec<f64> = rows.iter().map(|r| r.1).collect();
    let mut foc: Vec<f64> = rows.iter().map(|r| r.2.abs()).collect();
    let r2 = |x: f64| (x * 1e4).round() / 1e4;
    Moves {
        median: r2(100.0 * math::median(&mut mv.clone())),
        p90: r2(100.0 * math::percentile(&mut mv, 90.0)),
        max: r2(100.0 * mv.iter().cloned().fold(0.0, f64::max)),
        count: rows.len(),
        rot_deg_median: r2(math::median(&mut rot)),
        centre_pct_median: r2(100.0 * math::median(&mut cen)),
        focal_pct_median: r2(100.0 * math::median(&mut foc)),
    }
}

/// Lay a solve onto the world and measure the moves. `views`: the frames the fit trains on (c5's fitted views).
pub fn laid(cams: &[Option<Cam>], world: &[Option<Cam>], views: &[usize], opt: &SolveOptions) -> Option<(Vec<Option<Cam>>, Laid)> {
    let (out, s, med, mx) = lay_onto(cams, world)?;
    let rows_of = |idx: &mut dyn Iterator<Item = usize>| -> Vec<(f64, f64, f64, f64)> {
        idx.filter_map(|i| match (out[i], world[i]) {
            (Some(a), Some(b)) => Some(camera_move(&a, &b, opt.target)),
            _ => None,
        })
        .collect()
    };
    let vrows = rows_of(&mut views.iter().copied());
    let frows = rows_of(&mut (0..cams.len()));
    let vm = if vrows.is_empty() { None } else { Some(moves_of(&vrows)) };
    let due = vm.as_ref().map_or(false, |m| m.p90 > 100.0 * opt.move_frac || m.max > 300.0 * opt.move_frac);
    Some((
        out,
        Laid {
            scale: (s * 1e4).round() / 1e4,
            miss_m_median: (med * 1e3).round() / 1e3,
            miss_m_max: (mx * 1e3).round() / 1e3,
            views_moved_pct: vm,
            frames_moved_pct: moves_of(&frows),
            due,
        },
    ))
}
