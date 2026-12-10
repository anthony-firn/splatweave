//! Placement of new frames onto known ones (c5's WEAVE_PLACE=onto): the points are drawn from the known frames'
//! cameras first, then the new frames are placed on them one by one (most points first) by PnP with RANSAC, each with
//! its clip's lens; each placement lets more points be drawn. Then the new frames' poses and the points are adjusted
//! with the known frames held. A frame further round the object from both frames beside it in its clip than JUMP times
//! the clip's middle step is left out. Without a full result and with the hero among the known frames, it is tried
//! once more without the hero (c5's WEAVE_PLACE_RETRY), and the better kept.


use crate::geom::Cam;
use crate::tri::{Graph, Tri};
use crate::math::{self, V3};
use crate::matching::clip_of;
use crate::pipeline::{clips, PairMatches, SolveOptions, Solver};
use crate::pnp;
use crate::sift::Features;

pub const JUMP: f64 = 3.0;

#[derive(Clone, Debug)]
pub struct PlaceStats {
    pub new: usize,
    pub placed: usize,
    pub known: usize,
    pub points: usize,
    pub reproj_px: f64,
    pub jumped: Vec<String>,
    pub unplaced: Vec<String>,
    pub without_hero: bool,
}

crate::serialize_fields!(PlaceStats { new, placed, known, points, reproj_px, jumped, unplaced, without_hero });

/// `known[i]`: the frame's camera if it is known (held); `lens[i]`: the lens of each new frame (others ignored);
/// `new`: the frames to place. -> cameras of the placed new frames (by global index) and the stats.
pub fn place(names: &[String], feats: &[Features], known: &[Option<Cam>], new: &[usize], lens: &[f64], matches: &[PairMatches], opt: &SolveOptions) -> (Vec<Option<Cam>>, PlaceStats) {
    let first = place_once(names, feats, known, new, lens, matches, opt, None);
    let hero = names.iter().position(|n| n == "hero");
    if let Some(h) = hero {
        if first.1.placed < new.len() && known[h].is_some() && known.iter().filter(|c| c.is_some()).count() > 3 {
            let again = place_once(names, feats, known, new, lens, matches, opt, Some(h));
            if again.1.placed > first.1.placed {
                return again;
            }
        }
    }
    first
}

#[allow(clippy::too_many_arguments)]
fn place_once(names: &[String], feats: &[Features], known: &[Option<Cam>], new: &[usize], lens: &[f64], matches: &[PairMatches], opt: &SolveOptions, without: Option<usize>) -> (Vec<Option<Cam>>, PlaceStats) {
    let n = names.len();
    let mut cams: Vec<Option<Cam>> = known.to_vec();
    if let Some(h) = without {
        cams[h] = None;
    }
    let is_new: Vec<bool> = (0..n).map(|i| new.contains(&i)).collect();
    for &i in new {
        cams[i] = None;
    }
    let ms: Vec<PairMatches> = match without {
        Some(h) => matches.iter().filter(|((a, b), _)| *a != h && *b != h).cloned().collect(),
        None => matches.to_vec(),
    };
    let n_kp: Vec<usize> = feats.iter().map(|f| f.len()).collect();
    let graph = Graph::new(&n_kp, &ms);
    let mut tri = Tri::new(&graph, feats, opt.tri.clone());
    // points from the known frames first
    for f in 0..n {
        if cams[f].is_some() {
            tri.create(&cams, f);
        }
    }
    let mut failed = vec![false; n];
    loop {
        // the unplaced new frame with the most points
        let mut best: Option<(usize, Vec<(u32, usize)>)> = None;
        for &i in new {
            if cams[i].is_some() || failed[i] {
                continue;
            }
            let c = tri.correspondences(i);
            if c.len() >= opt.pnp.min_inliers && best.as_ref().map_or(true, |b| c.len() > b.1.len()) {
                best = Some((i, c));
            }
        }
        let Some((i, corr)) = best else { break };
        let xs: Vec<V3> = corr.iter().map(|&(_, p)| tri.xyz[p]).collect();
        let uv: Vec<[f64; 2]> = corr.iter().map(|&(k, _)| [feats[i].kp[k as usize].x as f64, feats[i].kp[k as usize].y as f64]).collect();
        match pnp::pnp_ransac(&xs, &uv, lens[i], [640.0, 360.0], &opt.pnp, 7000 + i as u64) {
            Some((cam, _)) => {
                cams[i] = Some(cam);
                tri.extend(&cams, i);
                tri.create(&cams, i);
            }
            None => failed[i] = true,
        }
    }
    let pts = tri.export();
    let placed_now: Vec<usize> = new.iter().copied().filter(|&i| cams[i].is_some()).collect();
    let mut stats = PlaceStats { new: new.len(), placed: 0, known: known.iter().filter(|c| c.is_some()).count() - without.map_or(0, |_| 1), points: 0, reproj_px: f64::NAN, jumped: vec![], unplaced: vec![], without_hero: without.is_some() };
    if placed_now.is_empty() {
        stats.unplaced = new.iter().map(|&i| names[i].clone()).collect();
        return (vec![None; n], stats);
    }
    // adjust: the new frames' poses and the points they see; known frames held, every focal held
    let (clip, nc) = {
        let (c, cn) = clips(names);
        (c, cn.len())
    };
    let keep = vec![None; n];
    // only the points a placed new frame sees
    let seen_tri: Vec<Option<(V3, Vec<(u32, u32)>)>> = pts
        .iter()
        .map(|p| p.as_ref().filter(|(_, ob)| ob.iter().any(|(f, _)| is_new[*f as usize])).cloned())
        .collect();
    // frames in the adjustment: the placed new ones and the known ones that see those points
    let mut involved = vec![false; n];
    for p in seen_tri.iter().flatten() {
        for (f, _) in &p.1 {
            involved[*f as usize] = true;
        }
    }
    let sub: Vec<Option<Cam>> = (0..n).map(|i| if involved[i] { cams[i] } else { None }).collect();
    let mut s = Solver::new(names, feats, &sub, &seen_tri, &clip, nc, &keep, opt);
    let fixed: Vec<bool> = (0..n).map(|i| !is_new[i]).collect();
    let fix_focal = vec![true; n];
    s.hold(&fixed, &fix_focal);
    s.run(opt);
    s.filter(opt.filter_px, opt.min_obs);
    let rep = s.run(opt);
    let (out, points, _, _) = s.result();
    let mut placed: Vec<Option<Cam>> = vec![None; n];
    for &i in new {
        placed[i] = out[i];
    }
    // the jump check, within each clip, on the known and placed frames
    let jumped = jumps(names, &(0..n).map(|i| if is_new[i] { placed[i] } else { known[i] }).collect::<Vec<_>>(), opt.target);
    for &i in &jumped {
        if is_new[i] {
            placed[i] = None;
        }
    }
    stats.placed = new.iter().filter(|&&i| placed[i].is_some()).count();
    stats.points = points.len();
    stats.reproj_px = rep.reproj_px;
    stats.jumped = jumped.iter().filter(|&&i| is_new[i]).map(|&i| names[i].clone()).collect();
    stats.unplaced = new.iter().filter(|&&i| placed[i].is_none()).map(|&i| names[i].clone()).collect();
    (placed, stats)
}

/// c5's jump check: the frames further round the object from both frames beside them in their clip than JUMP times
/// the clip's middle step.
pub fn jumps(names: &[String], cams: &[Option<Cam>], target: V3) -> Vec<usize> {
    let mut by_clip: std::collections::BTreeMap<String, Vec<usize>> = Default::default();
    let mut order: Vec<usize> = (0..names.len()).filter(|&i| cams[i].is_some()).collect();
    order.sort_by(|&a, &b| names[a].cmp(&names[b]));
    for i in order {
        by_clip.entry(names[i].rsplit_once('_').map_or(names[i].clone(), |x| x.0.to_string())).or_default().push(i);
    }
    let mut out = Vec::new();
    for ns in by_clip.values() {
        let d: Vec<V3> = ns.iter().map(|&i| math::unit(math::sub(cams[i].unwrap().c, target))).collect();
        let st: Vec<f64> = d.windows(2).map(|w| math::acos(math::dot(w[0], w[1])).to_degrees()).collect();
        if st.len() < 2 {
            continue;
        }
        let med = math::median(&mut st.clone());
        for (k, &i) in ns.iter().enumerate() {
            let lo = k.saturating_sub(1);
            let hi = k.min(st.len() - 1);
            let m = st[lo..=hi].iter().cloned().fold(f64::INFINITY, f64::min);
            if m > JUMP * med {
                out.push(i);
            }
        }
    }
    out.sort();
    out
}

/// c5's lens for a frame placed now: the median focal of its clip's known frames, else `fallback`.
pub fn clip_lens(names: &[String], known: &[Option<Cam>], i: usize, fallback: f64) -> f64 {
    let c = clip_of(&names[i]).0;
    let mut fs: Vec<f64> = (0..names.len()).filter(|&k| k != i && clip_of(&names[k]).0 == c).filter_map(|k| known[k].map(|x| x.f)).collect();
    if fs.is_empty() {
        fallback
    } else {
        math::median(&mut fs)
    }
}
