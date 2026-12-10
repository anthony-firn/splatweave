//! Where the weave refines (car_refine): the fit as a measuring instrument. Views whose picture disagrees with its
//! neighbours (cross-check), views short of detail (sharpen), and nodes nobody made inside what exists (cover) become
//! clips; the held-out map's own actions (refine-held.json) come first while they stand.

use super::choose::{Ctx, Kind, Pick};
use super::orbit::Mark;
use super::{deg, np_mean, np_median, pyround, Net};
use crate::json::Json;
use std::collections::{BTreeMap, BTreeSet};

/// The fit's marks that still hold: views that exist whose picture is older than the fit.
pub fn load(net: &Net) -> BTreeMap<String, Mark> {
    let Some(m) = &net.o.marks else { return BTreeMap::new() };
    m.marks
        .iter()
        .filter(|(n, _)| net.idx(n).is_some_and(|i| net.here(i) && net.o.pool[i].unwrap().t <= m.t))
        .map(|(n, k)| (n.clone(), k.clone()))
        .collect()
}

/// Per view: the two scores and what they are made of (rounded as car_refine rounds them).
#[derive(Clone, Debug, Default)]
pub struct Meas {
    pub dis: f64,
    pub det: f64,
    pub fit_soft: f64,
    pub view_soft: f64,
}

fn med(xs: &[f64], d: f64) -> f64 {
    if xs.is_empty() {
        d
    } else {
        np_median(xs)
    }
}

/// numpy's polyfit of degree 1 with weights on the residuals: [slope, intercept].
fn polyfit1(x: &[f64], y: &[f64], w: Option<&[f64]>) -> [f64; 2] {
    let n = x.len();
    let wt = |i: usize| w.map_or(1.0, |w| w[i]);
    let a: Vec<[f64; 2]> = (0..n).map(|i| [x[i] * wt(i), wt(i)]).collect();
    let b: Vec<f64> = (0..n).map(|i| y[i] * wt(i)).collect();
    let scale = [a.iter().map(|r| r[0] * r[0]).sum::<f64>().sqrt(), a.iter().map(|r| r[1] * r[1]).sum::<f64>().sqrt()];
    // least squares on the scaled columns by Householder QR (as accurate as numpy's SVD here)
    let mut m: Vec<[f64; 3]> = (0..n).map(|i| [a[i][0] / scale[0], a[i][1] / scale[1], b[i]]).collect();
    for c in 0..2 {
        let norm = (c..n).map(|i| m[i][c] * m[i][c]).sum::<f64>().sqrt();
        if norm == 0.0 {
            continue;
        }
        let alpha = if m[c][c] > 0.0 { -norm } else { norm };
        let mut v: Vec<f64> = (c..n).map(|i| m[i][c]).collect();
        v[0] -= alpha;
        let vv: f64 = v.iter().map(|x| x * x).sum();
        if vv == 0.0 {
            continue;
        }
        for k in c..3 {
            let d: f64 = (c..n).map(|i| v[i - c] * m[i][k]).sum::<f64>();
            let f = 2.0 * d / vv;
            for i in c..n {
                m[i][k] -= f * v[i - c];
            }
        }
    }
    let c1 = m[1][2] / m[1][1];
    let c0 = (m[0][2] - m[0][1] * c1) / m[0][0];
    [c0 / scale[0], c1 / scale[1]]
}

fn polyval(p: [f64; 2], x: f64) -> f64 {
    (0.0 * x + p[0]) * x + p[1]
}

/// car_refine `measure`: per view the disagreement (dis) and missing detail (det).
pub fn measure(net: &Net, marks: &BTreeMap<String, Mark>) -> BTreeMap<String, Meas> {
    let r = &net.cfg.refine;
    let names: Vec<&String> = marks.keys().collect();
    let p = |n: &str| net.p[net.idx(n).unwrap()];
    let near: BTreeMap<&str, Vec<&str>> = names.iter().map(|n| (n.as_str(), names.iter().filter(|m| *m != n && deg(p(n), p(m)) < r.near).map(|m| m.as_str()).collect())).collect();
    let mut raw: Vec<((String, String), Vec<f64>)> = Vec::new();
    for n in &names {
        for (m, (c, s)) in &marks[*n].cross {
            if marks.contains_key(m) && *s >= r.share {
                let k = if *n <= m { ((*n).clone(), m.clone()) } else { (m.clone(), (*n).clone()) };
                match raw.iter_mut().find(|e| e.0 == k) {
                    Some(e) => e.1.push(*c),
                    None => raw.push((k, vec![*c])),
                }
            }
        }
    }
    let pairs: Vec<((String, String), f64)> = raw.into_iter().map(|(k, v)| (k, np_mean(&v))).collect();
    let mut rel: Vec<((String, String), f64)> = Vec::new();
    if pairs.len() >= 12 {
        let th: Vec<f64> = pairs.iter().map(|((a, b), _)| deg(p(a), p(b))).collect();
        let cv: Vec<f64> = pairs.iter().map(|e| e.1).collect();
        let mut f = polyfit1(&th, &cv, None);
        for _ in 0..3 {
            let res: Vec<f64> = (0..cv.len()).map(|i| cv[i] - polyval(f, th[i])).collect();
            let s = 1.4826 * np_median(&res.iter().map(|x| x.abs()).collect::<Vec<_>>()) + 1e-9;
            let w: Vec<f64> = res.iter().map(|x| 1.0 / 1f64.max(x.abs() / (2.0 * s))).collect();
            f = polyfit1(&th, &cv, Some(&w));
        }
        rel = pairs.iter().zip(&th).map(|((k, c), &t)| (k.clone(), c / polyval(f, t).max(0.01))).collect();
    }
    let mine: BTreeMap<&str, Vec<(&str, f64)>> = names
        .iter()
        .map(|n| (n.as_str(), rel.iter().filter(|((a, b), _)| a == *n || b == *n).map(|((a, b), r)| (if a == *n { b.as_str() } else { a.as_str() }, *r)).collect()))
        .collect();
    let d_all = med(&names.iter().map(|n| marks[*n].difference).collect::<Vec<_>>(), f64::NAN);
    let s_all = med(&names.iter().filter_map(|n| marks[*n].sharp).collect::<Vec<_>>(), 1.0);
    let soft_all = med(&names.iter().filter_map(|n| marks[*n].soft).collect::<Vec<_>>(), f64::NAN);
    let mut out = BTreeMap::new();
    for n in &names {
        let m = &marks[*n];
        let d_loc = med(&near[n.as_str()].iter().map(|k| marks[*k].difference).collect::<Vec<_>>(), d_all);
        let (fit_local, fit_all) = (m.difference / d_loc, m.difference / d_all);
        let mn = &mine[n.as_str()];
        let (mut pairs_v, mut pairs_local) = (1.0, 1.0);
        if mn.len() >= 2 || (!mn.is_empty() && near[n.as_str()].len() <= 2) {
            pairs_v = med(&mn.iter().map(|e| e.1).collect::<Vec<_>>(), f64::NAN);
            let others: Vec<f64> = mn.iter().filter(|(x, _)| mine[x].len() > 1).map(|(x, _)| med(&mine[x].iter().filter(|(k, _)| k != n).map(|e| e.1).collect::<Vec<_>>(), f64::NAN)).collect();
            pairs_local = pairs_v / med(&others.into_iter().filter(|o| o == o).collect::<Vec<_>>(), 1.0);
        }
        let dis = 0f64.max(fit_local - 1.0) + 0f64.max(fit_all - 1.0) + 2.0 * 0f64.max(pairs_v - 1.0) + 2.0 * 0f64.max(pairs_local - 1.0);
        let sharp = m.sharp.unwrap_or(s_all);
        let fit_soft = match m.soft {
            Some(soft) if soft_all == soft_all => 0f64.max(soft / soft_all.max(1e-3) - 1.0),
            _ => 0f64.max(1.0 - sharp / s_all) / 0.1,
        };
        let mut view_soft = 0f64.max(sharp / s_all - 1.0) / 0.1;
        if let Some(edges) = m.edges {
            let e_loc = med(&near[n.as_str()].iter().filter_map(|k| marks[*k].edges).collect::<Vec<_>>(), edges);
            view_soft = 0.5 * view_soft + 0.5 * 0f64.max(1.0 - edges / e_loc) / 0.15;
        }
        let det = (fit_soft / (1.0 + dis)).max(view_soft);
        out.insert((*n).clone(), Meas { dis: pyround(dis, 3), det: pyround(det, 3), fit_soft: pyround(fit_soft, 3), view_soft: pyround(view_soft, 3) });
    }
    out
}

/// An action: its kind, score and clip.
#[derive(Clone, Debug)]
pub struct Action {
    pub kind: &'static str,
    pub score: f64,
    pub frames: Option<Vec<(usize, bool)>>,
    pub blocked: bool,
}

/// Smooth clips that redo x (car_refine `lines`): (path, given, penalty).
fn lines(cx: &Ctx, x: usize, holders: &BTreeSet<usize>, two: &BTreeSet<usize>) -> Vec<(Vec<usize>, Vec<bool>, f64)> {
    let net = cx.net;
    let tm = net.cfg.shell.turn_max;
    let ok = |p: &[usize]| (0..p.len() - 2).all(|i| net.turn(p[i], p[i + 1], p[i + 2]) <= tm);
    let horizon = net.cfg.shell.horizon.to_radians().sin();
    let free = |t: usize| !net.made(t) && (net.cfg.shell.allow_below || net.o.views[t].dir.y >= horizon);
    let (t_, f_) = (true, false);
    let mut out: Vec<(Vec<usize>, Vec<bool>, f64)> = Vec::new();
    for &a in &net.nb[x] {
        if !holders.contains(&a) {
            continue;
        }
        for &b in &net.nb[x] {
            if b == a {
                continue;
            }
            if holders.contains(&b) && net.name(a) < net.name(b) && ok(&[a, x, b]) {
                out.push((vec![a, x, b], vec![t_, f_, t_], 0.0));
                for (s, t) in [(a, b), (b, a)] {
                    for &y in &net.nb[t] {
                        if !two.contains(&y) || y == s || y == x {
                            continue;
                        }
                        for &c in &net.nb[y] {
                            if holders.contains(&c) && c != s && c != x && c != t && ok(&[s, x, t, y, c]) {
                                out.push((vec![s, x, t, y, c], vec![t_, f_, t_, f_, t_], 0.0));
                            }
                        }
                    }
                }
            }
            if free(b) && ok(&[a, x, b]) {
                for &c in &net.nb[b] {
                    if holders.contains(&c) && c != a && c != x && ok(&[a, x, b, c]) {
                        out.push((vec![a, x, b, c], vec![t_, f_, f_, t_], -0.15));
                    }
                }
                out.push((vec![a, x, b], vec![t_, f_, f_], -0.5));
            }
        }
    }
    out.retain(|(p, _, _)| p.windows(2).map(|e| cx_walked(cx, e[0], e[1])).min().unwrap() < 3 && net.squarely(p, &cx.h).is_some());
    out
}

fn cx_walked(cx: &Ctx, a: usize, b: usize) -> u8 {
    cx.h.walked_of(cx.net.name(a), cx.net.name(b))
}

/// car_refine `actions`: ranked, best first.
pub fn actions(cx: &Ctx, marks: &BTreeMap<String, Mark>) -> Vec<Action> {
    let net = cx.net;
    let r = &net.cfg.refine;
    let tm = net.cfg.shell.turn_max;
    let meas = measure(net, marks);
    let score: BTreeMap<usize, f64> = meas.iter().map(|(n, e)| (net.idx(n).unwrap(), e.dis.max(e.det))).collect();
    let kind: BTreeMap<usize, &str> = meas.iter().map(|(n, e)| (net.idx(n).unwrap(), if e.dis >= e.det { "cross-check" } else { "sharpen" })).collect();
    let vsoft: BTreeMap<usize, f64> = meas.iter().map(|(n, e)| (net.idx(n).unwrap(), e.view_soft)).collect();
    let made = net.made_sorted();
    let holders: BTreeSet<usize> = made.iter().copied().filter(|&n| !net.doubt[n] && score.get(&n).copied().unwrap_or(0.0) < r.min).collect();
    let quality = |n: usize| -score.get(&n).copied().unwrap_or(0.5) - 0.5 * vsoft.get(&n).copied().unwrap_or(0.0);
    let blocked = |n: usize| net.doubt[n] || cx.h.redone_of(net.name(n)) >= net.cfg.choose.redo || (cx.h.depth_or(net.name(n), 9) <= 1 && score[&n] < r.root);
    // (meas in sorted names; a stable sort by score)
    let mut targets: Vec<usize> = meas.keys().map(|n| net.idx(n).unwrap()).filter(|n| score[n] > 0.0).collect();
    targets.sort_by(|a, b| (-score[a]).total_cmp(&-score[b]));
    let mut taken: BTreeSet<usize> = BTreeSet::new();
    let mut acts: Vec<Action> = Vec::new();
    for &x in &targets {
        if taken.contains(&x) {
            continue;
        }
        let others: BTreeSet<usize> = targets.iter().copied().filter(|&y| !taken.contains(&y) && y != x && kind[&y] == kind[&x] && score[&y] >= 0.5 * score[&x] && !blocked(y)).collect();
        let mut h2 = holders.clone();
        h2.remove(&x);
        let mut best: Option<(f64, Vec<usize>, Vec<bool>)> = None;
        for (p, given, pen) in lines(cx, x, &h2, &others) {
            let held: Vec<f64> = p.iter().zip(&given).filter(|e| *e.1).map(|e| quality(*e.0)).collect();
            let s3: f64 = p.iter().skip(3).step_by(2).filter(|y| others.contains(y)).fold(0.0, |s, y| s + score[y]);
            let sharp = (0..p.len() - 2).map(|i| net.turn(p[i], p[i + 1], p[i + 2])).fold(f64::MIN, f64::max);
            let s = score[&x] + 0.5 * s3 + pen + 0.2 * np_mean(&held) - 0.3 * sharp / tm + net.squarely(&p, &cx.h).unwrap();
            if best.as_ref().is_none_or(|b| s > b.0) {
                best = Some((s, p, given));
            }
        }
        let mut a = Action { kind: kind[&x], score: pyround(match &best { None => score[&x] - 0.5, Some(b) => b.0 }, 3), frames: None, blocked: false };
        let targets_a: Vec<usize> = match &best {
            Some((_, p, g)) => {
                a.frames = Some(p.iter().copied().zip(g.iter().copied()).collect());
                p.iter().zip(g).filter(|e| !*e.1 && net.made(*e.0)).map(|e| *e.0).collect()
            }
            None => vec![x],
        };
        a.blocked = targets_a.iter().any(|&n| blocked(n));
        taken.extend(targets_a);
        acts.push(a);
    }
    let horizon = net.cfg.shell.horizon.to_radians().sin();
    for &t in &net.names {
        if net.made(t) || (!net.cfg.shell.allow_below && net.o.views[t].dir.y < horizon) {
            continue;
        }
        let nb = &net.o.views[t].nb;
        let have: Vec<usize> = nb.iter().copied().filter(|&m| net.made(m)).collect();
        if have.len() < 2 {
            continue;
        }
        let mut best: Option<(f64, [usize; 3])> = None;
        for &a in &have {
            for &b in &have {
                if net.name(a) < net.name(b) && holders.contains(&a) && holders.contains(&b) && net.turn(a, t, b) <= tm {
                    let q = np_mean(&[quality(a), quality(b)]) - 0.3 * net.turn(a, t, b) / tm;
                    if best.as_ref().is_none_or(|x| q > x.0) {
                        best = Some((q, [a, t, b]));
                    }
                }
            }
        }
        let gap = made.iter().map(|&m| deg(net.p[t], net.p[m])).fold(None, |g: Option<f64>, x| Some(g.map_or(x, |g| g.min(x)))).unwrap_or(99.0);
        let Some(best) = best else { continue };
        if gap < r.gap {
            continue;
        }
        let around: Vec<f64> = have.iter().filter_map(|m| meas.get(net.name(*m)).map(|e| e.fit_soft)).collect();
        let s = r.cover * have.len() as f64 / nb.len() as f64 * (1.0 + if around.is_empty() { 0.0 } else { np_mean(&around) });
        acts.push(Action { kind: "cover", score: pyround(s + 0.2 * best.0, 3), frames: Some(best.1.iter().enumerate().map(|(i, &n)| (n, i % 2 == 0)).collect()), blocked: false });
    }
    acts.sort_by(|a, b| (-a.score).total_cmp(&-b.score));
    acts
}

/// Whether this clip may be a refinement (car_refine `turn`).
pub fn turn(net: &Net) -> bool {
    let r = &net.cfg.refine;
    let mut done: Vec<&super::orbit::ClipRec> = net.o.clips.iter().filter(|c| c.done.is_some() && !c.trial()).collect();
    done.sort_by(|a, b| a.done.unwrap().total_cmp(&b.done.unwrap()));
    if done.iter().filter(|c| c.name.starts_with("grow")).count() < r.after {
        return false;
    }
    let horizon = net.cfg.shell.horizon.to_radians().sin();
    let can_grow = net.names.iter().any(|&n| !net.made(n) && (net.cfg.shell.allow_below || net.o.views[n].dir.y >= horizon) && net.o.views[n].nb.iter().any(|&m| net.made(m)));
    if !can_grow {
        return true;
    }
    let since = done.iter().rev().take_while(|c| !c.cross()).count();
    since + 1 >= r.every
}

/// The held-out map's actions that still stand, best first (car_refine `held_actions`).
pub fn held_actions(cx: &Ctx) -> Vec<Action> {
    let net = cx.net;
    let r = &net.cfg.refine;
    let Some(h) = &net.o.held else { return Vec::new() };
    let pics: BTreeMap<&str, i64> = h.pictures.iter().map(|(k, v)| (k.as_str(), *v)).collect();
    let mut out = Vec::new();
    for a in &h.actions {
        let kind = a.get("kind").and_then(|k| k.str()).unwrap_or("");
        if !(kind == "redo-through" || kind == "cross-check") || !a.get("frames").is_some_and(|f| f.truthy()) || a.get("blocked").is_some_and(|b| b.truthy()) {
            continue;
        }
        let frames: Vec<(String, bool)> = a.get("frames").unwrap().arr().iter().map(|f| (f.arr()[0].str().unwrap_or("").to_string(), f.arr()[1].truthy())).collect();
        let stands = frames.iter().all(|(n, _)| net.idx(n).is_some_and(|i| net.made(i) && pics.get(n.as_str()).is_some_and(|&p| Some(p) == net.o.pool[i].map(|q| q.ns))));
        if !stands {
            continue;
        }
        let f = |k: &str| a.get(k).and_then(|x| x.f64()).unwrap_or(0.0);
        let glass = a.get("region").and_then(|x| x.str()).is_some_and(|g| h.cabin.iter().any(|c| c == g));
        let s = f("score") - if glass { f("need") * (1.0 - r.held_glass) } else { 0.0 };
        let redo: Vec<usize> = frames.iter().filter(|e| !e.1).map(|e| net.idx(&e.0).unwrap()).collect();
        if redo.iter().any(|&n| net.doubt[n] || cx.h.redone_of(net.name(n)) >= net.cfg.choose.redo || (cx.h.depth_or(net.name(n), 9) <= 1 && s < r.root)) {
            continue;
        }
        out.push(Action { kind: if kind == "cross-check" { "cross-check" } else { "redo-through" }, score: pyround(s, 3), frames: Some(frames.iter().map(|(n, g)| (net.idx(n).unwrap(), *g)).collect()), blocked: false });
    }
    out.sort_by(|a, b| (-a.score).total_cmp(&-b.score));
    out
}

/// The weave's hook (car_refine `next_clip`).
pub fn next_clip(cx: &Ctx) -> Option<Pick> {
    let net = cx.net;
    let marks = load(net);
    if marks.is_empty() || !turn(net) {
        return None;
    }
    let r = &net.cfg.refine;
    let acts = actions(cx, &marks);
    let mut pick = acts.into_iter().find(|a| a.frames.is_some() && a.score >= r.min && !a.blocked);
    if r.held {
        if let Some(h) = held_actions(cx).into_iter().find(|a| a.score >= r.min) {
            pick = Some(h);
        }
    }
    let a = pick?;
    Some(Pick { kind: if a.kind == "cover" { Kind::Grow } else { Kind::Cross }, frames: a.frames.unwrap(), by: "refine" })
}

/// The refinement record as JSON (for the page and the run's notes).
pub fn describe(net: &Net, acts: &[Action]) -> Json {
    Json::Arr(
        acts.iter()
            .map(|a| {
                Json::Obj(vec![
                    ("kind".into(), Json::Str(a.kind.into())),
                    ("score".into(), Json::Float(a.score)),
                    ("frames".into(), Json::Arr(a.frames.iter().flatten().map(|(n, g)| Json::Arr(vec![Json::Str(net.name(*n).into()), Json::Bool(*g)])).collect())),
                    ("blocked".into(), Json::Bool(a.blocked)),
                ])
            })
            .collect(),
    )
}
