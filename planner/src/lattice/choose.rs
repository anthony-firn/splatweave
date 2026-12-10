//! The next clip (car_weave `next_clip` and what it calls): repairs first, then refinement's turn, then the arms,
//! rows and ring in turn, then refinement, cross-linking and growing by the usual order.

use super::{deg, np_mean, pymod, pyround, History, Net, V3};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Grow,
    Cross,
}

impl Kind {
    pub fn as_str(self) -> &'static str {
        match self {
            Kind::Grow => "grow",
            Kind::Cross => "cross",
        }
    }
}

/// A clip to make: its kind and its frames (node, given).
#[derive(Clone, Debug, PartialEq)]
pub struct Pick {
    pub kind: Kind,
    pub frames: Vec<(usize, bool)>,
    /// Which chooser made it (repair, refine, arm, row, ring, cross, grow, last).
    pub by: &'static str,
}

/// One verdict of the judge: (time, view, keep | doubt | retire).
pub type Verdict = (String, String, String);

/// What the run knows about which views get kept: the seam for an adaptive layer (per-view risk and confidence,
/// confirmation that scales with risk, calibration from the run's own records). The planner asks it only through
/// these two questions; `Logistic` is c5's rule with the coefficients of `Config::yld`.
pub trait Evidence {
    /// The views not to ask for again until something near them is kept.
    fn parked(&self, net: &Net, recs: &[Verdict]) -> BTreeSet<String>;
    /// How likely the judge keeps view `v` made in a clip that holds `held`.
    fn p_keep(&self, net: &Net, v: usize, held: &[usize], recs: &[Verdict]) -> f64;
}

/// c5's yield rule (car_weave `parked`, `p_keep`).
pub struct Logistic;

fn near(net: &Net, a: &str, b: &str, d: f64) -> bool {
    match (net.idx(a), net.idx(b)) {
        (Some(i), Some(j)) => net.p[i].dot(net.p[j]) >= d.to_radians().cos(),
        _ => false,
    }
}

impl Evidence for Logistic {
    fn parked(&self, net: &Net, recs: &[Verdict]) -> BTreeSet<String> {
        let y = &net.cfg.yld;
        let fails: BTreeSet<&str> = recs.iter().filter(|r| r.2 != "keep").map(|r| r.1.as_str()).collect();
        let mut out = BTreeSet::new();
        for v in fails {
            let tk = recs.iter().filter(|r| r.2 == "keep" && r.1 != v && near(net, &r.1, v, y.park_deg)).map(|r| r.0.as_str()).max().unwrap_or("");
            if recs.iter().filter(|r| r.1 == v && r.2 != "keep" && r.0.as_str() > tk).count() >= y.park {
                out.insert(v.to_string());
            }
        }
        out
    }

    fn p_keep(&self, net: &Net, v: usize, held: &[usize], recs: &[Verdict]) -> f64 {
        let y = &net.cfg.yld;
        let d = held.iter().map(|&u| deg(net.p[v], net.p[u])).fold(None, |m: Option<f64>, x| Some(m.map_or(x, |m| m.min(x)))).unwrap_or(180.0);
        let vn = net.name(v);
        let mut fails = 0u32;
        for (_, u, vd) in recs.iter().rev() {
            if !near(net, u, vn, y.park_deg) {
                continue;
            }
            if vd == "keep" && u != vn {
                break;
            }
            fails += (vd != "keep") as u32;
        }
        let (a, b, c) = y.coef;
        1.0 / (1.0 + (-(a + b * d.min(y.deg_cap) / 10.0 + c * (fails as f64).min(y.fails_cap) / 2.0)).exp())
    }
}

/// The judge's verdicts in order (car_weave `judged`).
pub fn judged(net: &Net) -> Vec<Verdict> {
    let mut r: Vec<Verdict> = net
        .o
        .judge
        .iter()
        .flat_map(|j| j.views.iter().filter_map(move |(v, vd)| vd.as_deref().filter(|x| ["keep", "doubt", "retire"].contains(x)).map(|x| (j.at.clone(), v.clone(), x.to_string()))))
        .collect();
    r.sort();
    r
}

/// The planner's working state for one choice.
pub struct Ctx<'a> {
    pub net: &'a Net,
    pub h: History,
    /// The clips made twice (WEAVE_ONCE), as ((view, given), ...).
    pub twice: BTreeSet<Vec<(String, bool)>>,
    pub ev: &'a dyn Evidence,
}

/// The judge's last word on each view, which views hold, and how often each was asked for (car_weave `tried`).
pub struct Tried {
    pub verdict: BTreeMap<String, Option<String>>,
    pub tries: BTreeMap<String, u32>,
}

impl<'a> Ctx<'a> {
    pub fn new(net: &'a Net, ev: &'a dyn Evidence) -> Ctx<'a> {
        let h = net.history();
        let mut twice = BTreeSet::new();
        if net.cfg.choose.once {
            let mut seen: BTreeMap<Vec<(String, bool)>, u32> = BTreeMap::new();
            for c in &net.o.clips {
                if !c.trial() && c.done.is_some() {
                    let k: Vec<(String, bool)> = c.frames.iter().map(|(v, g)| (v.trim_start_matches('~').to_string(), *g)).collect();
                    *seen.entry(k).or_insert(0) += 1;
                }
            }
            twice = seen.into_iter().filter(|(_, n)| *n >= 2).map(|(k, _)| k).collect();
        }
        Ctx { net, h, twice, ev }
    }

    fn depth(&self, i: usize) -> u32 {
        self.h.depth_or(self.net.name(i), 9)
    }

    fn depth_or(&self, i: usize, d: u32) -> u32 {
        self.h.depth_or(self.net.name(i), d)
    }

    fn walked(&self, a: usize, b: usize) -> u8 {
        self.h.walked_of(self.net.name(a), self.net.name(b))
    }

    /// WEAVE_ONCE: this clip has been made twice.
    pub fn spent(&self, frames: &[(usize, bool)]) -> bool {
        self.net.cfg.choose.once && self.twice.contains(&frames.iter().map(|&(v, g)| (self.net.name(v).to_string(), g)).collect::<Vec<_>>())
    }

    fn alt(path: &[usize]) -> Vec<(usize, bool)> {
        path.iter().enumerate().map(|(i, &n)| (n, i % 2 == 0)).collect()
    }

    fn giv(&self, path: &[usize]) -> Vec<(usize, bool)> {
        path.iter().map(|&n| (n, self.net.given(n))).collect()
    }

    /// A clip has 4n + 1 frames, `between` of them from each view to the next.
    pub fn trim(&self, mut p: Vec<usize>) -> Vec<usize> {
        let b = self.net.cfg.frame.between;
        while p.len() > 2 && ((p.len() - 1) * (b + 1)) % 4 != 0 {
            p.pop();
        }
        p
    }

    pub fn tried(&self) -> Tried {
        let mut verdict = BTreeMap::new();
        for j in &self.net.o.judge {
            for (v, vd) in &j.views {
                verdict.insert(v.clone(), vd.clone());
            }
        }
        let mut tries = BTreeMap::new();
        for c in &self.net.o.clips {
            if c.done.is_some() && !c.trial() {
                for (v, g) in &c.frames {
                    if !g {
                        *tries.entry(v.trim_start_matches('~').to_string()).or_insert(0) += 1;
                    }
                }
            }
        }
        if self.net.cfg.yld.on && !verdict.is_empty() {
            tries = self.ev.parked(self.net, &judged(self.net)).into_iter().map(|n| (n, 2)).collect();
        }
        Tried { verdict, tries }
    }

    fn holds(&self, t: &Tried, n: usize) -> bool {
        n == self.net.hero || (self.net.made(n) && !self.net.doubt[n] && t.verdict.get(self.net.name(n)).is_none_or(|v| v.as_deref() != Some("retire")))
    }

    fn tries(&self, t: &Tried, n: usize) -> u32 {
        t.tries.get(self.net.name(n)).copied().unwrap_or(0)
    }

    /// The views to redo first, each with how much, and the side the fit's mark points to (car_weave `wanted`).
    pub fn wanted(&self) -> (BTreeMap<usize, f64>, BTreeMap<usize, usize>) {
        let net = self.net;
        let mut want: BTreeMap<usize, f64> = BTreeMap::new();
        for i in 0..net.o.views.len() {
            if net.doubt[i] && net.made(i) {
                want.insert(i, 2.0);
            }
        }
        let mut side = BTreeMap::new();
        if !net.cfg.refine.on {
            if let Some(m) = &net.o.marks {
                for (n, mk) in &m.marks {
                    let Some(i) = net.idx(n) else { continue };
                    if !net.made(i) || net.o.pool[i].unwrap().t > m.t {
                        continue;
                    }
                    if mk.rank.unwrap_or(0.0) >= net.cfg.choose.mark && (want.contains_key(&i) || self.depth(i) > 1) {
                        *want.entry(i).or_insert(0.0) += 1.0 + mk.rank.unwrap_or(0.0);
                    }
                    if want.contains_key(&i) {
                        if let Some(t) = mk.toward.as_deref().and_then(|t| net.idx(t)) {
                            side.insert(i, t);
                        }
                    }
                }
            }
        }
        let want: BTreeMap<usize, f64> = want.into_iter().filter(|&(n, _)| self.h.redone_of(net.name(n)) < net.cfg.choose.redo).collect();
        let side = side.into_iter().filter(|(n, _)| want.contains_key(n)).collect();
        (want, side)
    }

    /// The clip that redoes the most wanted view, straight through it between two made neighbours (car_weave `repair`).
    pub fn repair(&self, want: &BTreeMap<usize, f64>, side: &BTreeMap<usize, usize>) -> Option<Vec<usize>> {
        let net = self.net;
        let tm = net.cfg.shell.turn_max;
        let w = &net.cfg.choose.w.repair;
        let hold = |n: usize| net.made(n);
        let mut xs: Vec<usize> = want.keys().copied().collect();
        xs.sort_by(|&a, &b| net.name(a).cmp(net.name(b)));
        let mut best: Option<(f64, Vec<usize>)> = None;
        for x in xs {
            for &a in &net.nb[x] {
                for &b in &net.nb[x] {
                    if a == b || !hold(a) || !hold(b) || net.turn(a, x, b) > tm {
                        continue;
                    }
                    let mut paths: Vec<Vec<usize>> = Vec::new();
                    if net.name(a) < net.name(b) {
                        paths.push(vec![a, x, b]);
                    }
                    for &y in &net.nb[b] {
                        if !want.contains_key(&y) || y == a || y == x || net.turn(x, b, y) > tm {
                            continue;
                        }
                        for &c in &net.nb[y] {
                            if hold(c) && c != a && c != x && c != b && net.turn(b, y, c) <= tm {
                                paths.push(vec![a, x, b, y, c]);
                            }
                        }
                    }
                    for path in paths {
                        let sq = net.squarely(&path, &self.h);
                        if !net.level_ok(&path) || sq.is_none() || self.spent(&Self::alt(&path)) {
                            continue;
                        }
                        let links: Vec<u8> = path.windows(2).map(|e| self.walked(e[0], e[1])).collect();
                        if *links.iter().min().unwrap() >= 3 {
                            continue;
                        }
                        let again: Vec<usize> = path.iter().copied().skip(1).step_by(2).collect();
                        if (0..again.len()).any(|i| net.doubt[path[2 * i]] && net.doubt[path[2 * i + 2]]) {
                            continue;
                        }
                        let held: Vec<usize> = path.iter().copied().step_by(2).collect();
                        let top = again.iter().map(|n| want[n]).fold(f64::MIN, f64::max);
                        let sum = again.iter().fold(0.0, |s, n| s + want[n]);
                        let sided = again.iter().enumerate().filter(|&(i, n)| side.get(n).is_some_and(|&t| t == path[2 * i] || t == path[2 * i + 2])).count() as f64;
                        let fresh = links.iter().filter(|&&k| k == 0).count() as f64;
                        let sharp = (0..path.len() - 2).map(|i| net.turn(path[i], path[i + 1], path[i + 2])).fold(f64::MIN, f64::max);
                        let held_wanted = held.iter().filter(|n| want.contains_key(n)).count() as f64;
                        let near = again.iter().map(|&n| self.depth(n)).min().unwrap() as f64;
                        let doubted = held.iter().filter(|&&n| net.doubt[n]).count() as f64;
                        let score = w[0] * doubted + w[1] * top + w[2] * sum + w[3] * sided + w[4] * fresh / links.len() as f64 + w[5] * sharp / tm + w[6] * held_wanted + w[7] * near + sq.unwrap();
                        if best.as_ref().is_none_or(|b| score > b.0) {
                            best = Some((score, path));
                        }
                    }
                }
            }
        }
        best.map(|b| b.1)
    }

    /// The band of heights the ring goes round in: WEAVE_LEVEL's at the root's height, else WEAVE_RING's.
    pub fn ring_band(&self) -> (f64, f64) {
        let c = &self.net.cfg.choose;
        match (c.level, c.ring) {
            (Some((e, _)), _) => {
                let h = self.net.up(self.net.hero);
                (h - e, h + e)
            }
            (None, Some(b)) => b,
            _ => (0.0, 0.0),
        }
    }

    /// WEAVE_RING / WEAVE_LEVEL: the growing clip that reaches farthest into the widest stretch round the object where
    /// no view stands (car_weave `ring_clip`).
    pub fn ring_clip(&self) -> Option<Vec<(usize, bool)>> {
        let net = self.net;
        let cfg = &net.cfg;
        let t = self.tried();
        let (low, high) = self.ring_band();
        let link = cfg.shell.link;
        let tm = cfg.shell.turn_max;
        let az = |n: usize| pymod(net.az(n), 360.0);
        let up = |n: usize| net.up(n);
        let band = |n: usize| low <= up(n) && up(n) <= high;
        let made = net.made_sorted();
        let mut have: Vec<f64> = std::iter::once(net.hero).chain(made.iter().copied().filter(|&n| band(n))).map(az).collect();
        have.sort_by(|a, b| a.total_cmp(b));
        let mut gaps: Vec<(f64, f64)> = Vec::new();
        for i in 0..have.len() {
            let (a, b) = (have[i], have[(i + 1) % have.len()]);
            let g = pymod(b - a, 360.0);
            gaps.push((if g == 0.0 { 360.0 } else { g }, a));
        }
        let (gap, a0) = gaps.iter().copied().fold((f64::MIN, f64::MIN), |m, x| if x.0 > m.0 || (x.0 == m.0 && x.1 > m.1) { x } else { m });
        if gap < link {
            return None;
        }
        let into = |n: usize| -> Option<f64> {
            let d = pymod(az(n) - a0, 360.0);
            (0.0 < d && d < gap).then(|| d.min(pymod(a0 + gap - az(n), 360.0)))
        };
        let given = |n: usize| net.given(n);
        let level = cfg.choose.level.is_some();
        let free = |c: usize| !net.made(c) && c != net.hero && band(c) && (!level || net.o.views[c].ring);
        let away = |n: usize, e: f64| (pymod(az(n) - e + 180.0, 360.0) - 180.0).abs();
        let side = |n: usize| away(n, a0 + gap) < away(n, a0);
        let reach = |n: usize| into(n).unwrap_or_else(|| -away(n, a0).min(away(n, a0 + gap)));
        let near_hero = cfg.choose.hero_reach.to_radians().cos();
        let mut heads: Vec<Vec<usize>> = net.names.iter().copied().filter(|&s| (net.made(s) || free(s)) && net.p[s].dot(net.p[net.hero]) > near_hero).map(|s| vec![net.hero, s]).collect();
        for &u in &made {
            for &v in &net.nb[u] {
                if net.made(v) {
                    heads.push(vec![v, u]);
                }
            }
        }
        let views = cfg.frame.views();
        fn walks(net: &Net, path: &mut Vec<usize>, views: usize, free: &dyn Fn(usize) -> bool, out: &mut Vec<Vec<usize>>) {
            let k = path.len();
            let given = |n: usize| net.given(n);
            if k == views || (given(path[k - 1]) && !given(path[k - 2])) {
                out.push(path.clone());
                return;
            }
            let last = path[k - 1];
            let on: Vec<usize> = net.nb[last]
                .iter()
                .copied()
                .filter(|&c| {
                    if path.contains(&c) || !(free(c) || (net.made(c) && !given(last))) || net.turn(path[k - 2], last, c) > net.cfg.shell.turn_max {
                        return false;
                    }
                    path.push(c);
                    let ok = net.level_ok(path);
                    path.pop();
                    ok
                })
                .collect();
            if on.is_empty() && !given(last) {
                out.push(path.clone());
            }
            for c in on {
                path.push(c);
                walks(net, path, views, free, out);
                path.pop();
            }
        }
        let w = &cfg.choose.w.ring;
        let retry = cfg.choose.ring_retry;
        let limit = cfg.choose.retry_limit;
        let mut best: Vec<(bool, (f64, Vec<usize>, u32))> = Vec::new();
        for head in heads {
            if head.iter().any(|&x| x != net.hero && net.doubt[x]) || !net.level_ok(&head) {
                continue;
            }
            let hd = head.iter().filter(|&&x| given(x)).map(|&x| self.depth(x)).max().unwrap();
            let mut all = Vec::new();
            walks(net, &mut head.clone(), views, &free, &mut all);
            for path in all {
                let path = self.trim(path);
                let new: Vec<usize> = path.iter().copied().filter(|&n| !given(n)).collect();
                let end = *path.last().unwrap();
                if (given(end) && net.doubt[end]) || self.spent(&self.giv(&path)) {
                    continue;
                }
                if retry && (new.iter().any(|&n| self.tries(&t, n) >= limit) || !path.iter().filter(|&&n| given(n)).all(|&n| self.holds(&t, n))) {
                    continue;
                }
                let last = *new.last().unwrap();
                let k = path.len();
                let on = given(end) || net.nb[last].iter().any(|&c| free(c) && into(c).is_some() && !path.contains(&c) && net.turn(path[k - 2], last, c) <= tm);
                let first = path.iter().position(|&n| n == new[0]).unwrap();
                let meet = given(end) && side(end) != side(path[first - 1]);
                let score = reach(last) + w[3] * (up(last) - (low + high) / 2.0).abs() + w[0] * hd as f64 + if meet { w[1] * link } else { 0.0 } + if on { 0.0 } else { w[2] * link };
                let s = side(last);
                match best.iter_mut().find(|b| b.0 == s) {
                    Some(b) => {
                        if score > b.1 .0 {
                            b.1 = (score, path, hd);
                        }
                    }
                    None => best.push((s, (score, path, hd))),
                }
            }
        }
        let mut pick: Option<&(f64, Vec<usize>, u32)> = None;
        for (_, b) in &best {
            if pick.is_none_or(|p| (b.2, -b.0) < (p.2, -p.0)) {
                pick = Some(b);
            }
        }
        pick.map(|b| self.giv(&b.1))
    }

    /// WEAVE_ARMS: the next growing clip of the arms, the rows and the ring (`ring`) in turn (car_weave `arm_clip`).
    pub fn arm_clip(&self, ring: Option<Vec<(usize, bool)>>) -> Option<(Vec<(usize, bool)>, &'static str)> {
        let net = self.net;
        let cfg = &net.cfg;
        let Some((_, _, new_max)) = cfg.choose.arms else { return ring.map(|r| (r, "ring")) };
        let mut grid: BTreeMap<(i32, i32), usize> = BTreeMap::new();
        for (i, v) in net.o.views.iter().enumerate() {
            if let Some(g) = v.grid {
                grid.insert(g, i);
            }
        }
        if grid.is_empty() {
            return ring.map(|r| (r, "ring"));
        }
        grid.insert((0, 0), net.hero);
        let cols = 1 + grid.keys().map(|k| k.1).max().unwrap();
        let given = |n: usize| net.given(n);
        let t = self.tried();
        let views = cfg.frame.views();
        let limit = cfg.choose.retry_limit;
        let spent_ = |p: &[usize]| p.iter().any(|&n| !given(n) && self.tries(&t, n) >= limit) || self.spent(&self.giv(p));
        let ok = |p: &[usize]| p.windows(2).all(|e| net.nb[e[0]].contains(&e[1]) || e[0] == net.hero || e[1] == net.hero) && net.level_ok(p);
        let mut cands: Vec<(&'static str, f64, Vec<usize>)> = Vec::new();
        let mut found: Vec<(&'static str, (f64, Vec<usize>))> = Vec::new();
        let put = |found: &mut Vec<(&'static str, (f64, Vec<usize>))>, k: &'static str, score: f64, path: Vec<usize>| match found.iter_mut().find(|f| f.0 == k) {
            Some(f) => {
                if score > f.1 .0 {
                    f.1 = (score, path);
                }
            }
            None => found.push((k, (score, path))),
        };
        let wa = &cfg.choose.w.arm;
        let mut i = 0;
        while i < cols - cols % 2 {
            let mut ks: Vec<i32> = grid.keys().filter(|k| k.1 == i).map(|k| k.0).collect();
            ks.sort();
            let seq: Vec<usize> = ks.iter().map(|&k| grid[&(k, i)]).collect();
            let Some(&root) = grid.get(&(0, i)) else {
                i += 2;
                continue;
            };
            for way in [1, -1] {
                let s: Vec<usize> = if way == 1 { seq.clone() } else { seq.iter().rev().copied().collect() };
                let z = s.iter().position(|&n| n == root).unwrap();
                let j = (z + 1..s.len()).find(|&j| !given(s[j]));
                let Some(j) = j else { continue };
                if !given(s[z]) || (way < 0 && !(z > 0 && given(s[z - 1]))) {
                    continue;
                }
                let lo = j.saturating_sub(2);
                let mut path: Vec<usize> = if s[lo..j].iter().all(|&n| given(n)) { s[lo..j].to_vec() } else { s[j - 1..j].to_vec() };
                for &n in &s[j..] {
                    path.push(n);
                    if path.len() == views || given(n) || path.iter().filter(|&&x| !given(x)).count() == new_max {
                        break;
                    }
                }
                if !ok(&path) || !path.iter().filter(|&&n| given(n)).all(|&n| self.holds(&t, n)) || spent_(&path) {
                    continue;
                }
                let off = if net.o.fitted_of(root).is_some() && root != net.hero { net.off(root) } else { 0.0 };
                let doubt = t.verdict.get(net.name(root)).is_some_and(|v| v.as_deref() == Some("doubt"));
                let score = (if way < 0 { wa[0] } else { 0.0 }) + wa[1] * self.depth(root) as f64 + wa[2] * (doubt as u8 as f64) + wa[3] * off;
                cands.push(("arm", score, path.clone()));
                put(&mut found, "arm", score, path);
            }
            i += 2;
        }
        let span = |k: i32, i: i32| -> Option<Vec<usize>> {
            let mut out = Vec::new();
            for d in 1..4 {
                let n = *grid.get(&(k, (i + d).rem_euclid(cols)))?;
                out.push(n);
                if given(n) {
                    return (out.len() > 1 && self.holds(&t, n)).then_some(out);
                }
            }
            None
        };
        let mut rows: Vec<i32> = grid.keys().map(|k| k.0).filter(|&k| k != 0).collect::<BTreeSet<_>>().into_iter().collect();
        rows.sort_by_key(|&k| (k.abs(), k < 0));
        let wr = &cfg.choose.w.row;
        for k in rows {
            for i in 0..cols {
                let Some(&a) = grid.get(&(k, i)) else { continue };
                if !(given(a) && self.holds(&t, a)) {
                    continue;
                }
                let Some(one) = span(k, i) else { continue };
                let mut path = vec![a];
                path.extend(&one);
                if let Some(two) = span(k, (i + one.len() as i32).rem_euclid(cols)) {
                    let mut both = path.clone();
                    both.extend(&two);
                    if path.len() + two.len() <= views && ok(&both) && !spent_(&both) {
                        path = both;
                    }
                }
                if !ok(&path) || spent_(&path) {
                    continue;
                }
                let hd = path.iter().filter(|&&n| given(n)).map(|&n| self.depth(n)).max().unwrap();
                let held = path.iter().filter(|&&n| given(n)).count();
                let score = wr[0] * k.abs() as f64 + wr[1] * ((k < 0) as u8 as f64) + wr[2] * hd as f64 + wr[3] * held as f64;
                cands.push(("row", score, path.clone()));
                put(&mut found, "row", score, path);
            }
            if found.iter().any(|f| f.0 == "row") && !cfg.yld.on {
                break;
            }
        }
        if let Some(r) = &ring {
            let p: Vec<usize> = r.iter().map(|f| f.0).collect();
            put(&mut found, "ring", 0.0, p.clone());
            cands.push(("ring", 0.0, p));
        }
        let kind = |ids: &[String]| -> Option<&'static str> {
            let g: Vec<Option<(i32, i32)>> = ids.iter().map(|v| net.idx(v.trim_start_matches('~')).and_then(|i| net.o.views[i].grid)).collect();
            if g.is_empty() || g.iter().any(|x| x.is_none()) {
                return None;
            }
            let g: Vec<(i32, i32)> = g.into_iter().flatten().collect();
            let cols_: BTreeSet<i32> = g.iter().map(|x| x.1).collect();
            let rows_: BTreeSet<i32> = g.iter().map(|x| x.0).collect();
            if cols_.len() == 1 && g.len() > 1 {
                Some("arm")
            } else if rows_.len() == 1 {
                Some(if g[0].0 == 0 { "ring" } else { "row" })
            } else {
                None
            }
        };
        let mut last: Vec<(Option<&'static str>, i64)> = Vec::new();
        for (t_, (name, ids)) in self.h.done.iter().enumerate() {
            if name.starts_with("grow") {
                let k = kind(ids);
                match last.iter_mut().find(|e| e.0 == k) {
                    Some(e) => e.1 = t_ as i64,
                    None => last.push((k, t_ as i64)),
                }
            }
        }
        let last_of = |k: &str| last.iter().find(|e| e.0 == Some(k)).map(|e| e.1).unwrap_or(-1);
        if cfg.yld.on && !cands.is_empty() {
            let recs = judged(net);
            let gain = |p: &[usize]| {
                let held: Vec<usize> = p.iter().copied().filter(|&x| given(x)).collect();
                p.iter().filter(|&&n| !given(n)).fold(0.0, |s, &n| s + self.ev.p_keep(net, n, &held, &recs))
            };
            let mut best: Option<((f64, i64, f64), usize)> = None;
            for (ci, c) in cands.iter().enumerate() {
                let key = (pyround(gain(&c.2), 2), -last_of(c.0), c.1);
                if best.as_ref().is_none_or(|b| key.0 > b.0 .0 || (key.0 == b.0 .0 && (key.1 > b.0 .1 || (key.1 == b.0 .1 && key.2 > b.0 .2)))) {
                    best = Some((key, ci));
                }
            }
            let c = &cands[best.unwrap().1];
            return Some((self.giv(&c.2), c.0));
        }
        let order = ["arm", "row", "ring"];
        let mut pick: Option<(&'static str, (i64, usize))> = None;
        for f in &found {
            let key = (last_of(f.0), order.iter().position(|o| *o == f.0).unwrap());
            if pick.is_none_or(|p| key < p.1) {
                pick = Some((f.0, key));
            }
        }
        let k = pick?.0;
        let path = &found.iter().find(|f| f.0 == k).unwrap().1 .1;
        Some((self.giv(path), k))
    }

    /// The next clip.
    pub fn next_clip(&self) -> Option<Pick> {
        let net = self.net;
        let cfg = &net.cfg;
        let grow = |frames: Vec<(usize, bool)>, by| Some(Pick { kind: Kind::Grow, frames, by });
        let (want, side) = self.wanted();
        if let Some(fix) = self.repair(&want, &side) {
            return Some(Pick { kind: Kind::Cross, frames: Self::alt(&fix), by: "repair" });
        }
        let refine = || if cfg.refine.on { super::refine::next_clip(self) } else { None };
        if cfg.choose.arms.is_some() && cfg.refine.on {
            if let Some(r) = refine() {
                if !self.spent(&r.frames) {
                    return Some(r);
                }
            }
        }
        let mut ring = if cfg.choose.ring.is_some() || cfg.choose.level.is_some() { self.ring_clip().map(|r| (r, "ring")) } else { None };
        if cfg.choose.arms.is_some() {
            ring = self.arm_clip(ring.map(|r| r.0));
        }
        if let Some((r, by)) = ring {
            return grow(r, by);
        }
        if let Some(r) = refine() {
            if !self.spent(&r.frames) {
                return Some(r);
            }
        }
        let made = net.made_sorted();
        let is_made = |n: usize| net.made(n);
        // cross-linking: a smooth walk through made views along links no clip has walked
        let among = |cur: usize, c: usize| -> Option<f64> {
            if !is_made(c) || net.squarely(&[cur, c], &self.h).is_none() {
                None
            } else if self.walked(cur, c) == 0 {
                Some(-1.0)
            } else {
                Some(0.3)
            }
        };
        let views = cfg.frame.views();
        let wc = &cfg.choose.w.cross;
        let mut best: Option<(f64, Vec<usize>)> = None;
        for &u in &made {
            for &v in &net.nb[u] {
                if !is_made(v) || self.walked(u, v) != 0 || net.squarely(&[u, v], &self.h).is_none() {
                    continue;
                }
                let mut first = net.walk(vec![u, v], 3, &among);
                first.reverse();
                let mut path = net.walk(first, views, &among);
                path.truncate(path.len() - (path.len() + 1) % 2);
                let sq = net.squarely(&path, &self.h);
                if path.len() < 3 || !net.level_ok(&path) || sq.is_none() {
                    continue;
                }
                let again: Vec<usize> = path.iter().copied().skip(1).step_by(2).collect();
                if path.iter().step_by(2).any(|&x| net.doubt[x]) {
                    continue;
                }
                if again.iter().any(|&x| !net.doubt[x] && (self.h.redone_of(net.name(x)) >= 1 || self.depth(x) <= 1)) {
                    continue;
                }
                if self.spent(&Self::alt(&path)) {
                    continue;
                }
                let new = path.windows(2).filter(|e| self.walked(e[0], e[1]) == 0).count();
                if new + 2 < path.len() {
                    continue;
                }
                let dd = again.iter().filter(|&&x| net.doubt[x]).count() as f64;
                let score = new as f64 + wc[0] * dd + wc[1] * path.iter().map(|&x| self.depth(x)).min().unwrap() as f64 + sq.unwrap();
                if best.as_ref().is_none_or(|b| score > b.0) {
                    best = Some((score, path));
                }
            }
        }
        let cross = best.map(|b| Pick { kind: Kind::Cross, frames: Self::alt(&b.1), by: "cross" });
        // growing, root first
        let fresh = |_: usize, c: usize| Some(if is_made(c) { 0.2 } else { -1.0 });
        let given = |n: usize| net.given(n);
        let near_hero = cfg.choose.hero_reach.to_radians().cos();
        let mut heads: Vec<Vec<usize>> = net.names.iter().copied().filter(|&s| net.p[s].dot(net.p[net.hero]) > near_hero).map(|s| vec![net.hero, s]).collect();
        let head_len = cfg.choose.head_len;
        for &u in &made {
            for &v in &net.nb[u] {
                if is_made(v) {
                    let mut h = net.walk(vec![v, u], head_len, &|_, c| is_made(c).then_some(0.0));
                    h.reverse();
                    heads.push(h);
                }
            }
        }
        let horizon = cfg.shell.horizon.to_radians().sin();
        let below_ok = cfg.shell.allow_below;
        let ask: BTreeSet<usize> = side.values().copied().filter(|&t| !is_made(t) && t != net.hero && (below_ok || net.o.views[t].dir.y >= horizon)).collect();
        let wg = &cfg.choose.w.grow;
        let mut best: Option<(f64, Vec<usize>, u32)> = None;
        let least0 = 3.min(views - head_len);
        'outer: for strict in [true, false] {
            for least in [least0, 2, 1] {
                for head in &heads {
                    let path = self.trim(net.walk(head.clone(), views, &fresh));
                    let new: Vec<usize> = path.iter().copied().filter(|&n| !given(n)).collect();
                    if new.len() < least || !net.level_ok(&path) || self.spent(&self.giv(&path)) {
                        continue;
                    }
                    let i0 = path.iter().position(|&n| n == new[0]).unwrap();
                    if strict && path.iter().any(|&x| given(x) && net.doubt[x]) {
                        continue;
                    }
                    let hd = path[..i0].iter().map(|&x| self.depth(x)).max().unwrap();
                    let below = new.iter().map(|&n| net.o.views[n].dir.y).fold(f64::MAX, f64::min) < horizon;
                    let score = wg[0] * (below as u8 as f64) + wg[1] * hd as f64 + wg[2] * new.len() as f64 + wg[3] * (path.len() - new.len()) as f64 + if given(*path.last().unwrap()) { wg[4] } else { 0.0 } + wg[5] * new.iter().filter(|n| ask.contains(n)).count() as f64;
                    if best.as_ref().is_none_or(|b| score > b.0) {
                        best = Some((score, path, hd));
                    }
                }
                if best.as_ref().is_some_and(|b| b.0 > wg[0] / 2.0 || below_ok) {
                    break 'outer;
                }
            }
        }
        let farthest = made.iter().map(|&n| self.depth_or(n, 0)).max().unwrap_or(0);
        if best.as_ref().is_some_and(|b| b.0 < wg[0] / 2.0) && !below_ok {
            best = None;
        }
        if let Some(b) = &best {
            if cross.is_none() || b.2 < farthest {
                return grow(self.giv(&b.1), "grow");
            }
        }
        if cross.is_some() {
            return cross;
        }
        let above = |cur: usize, c: usize| if !below_ok && !is_made(c) && net.o.views[c].dir.y < horizon { None } else { fresh(cur, c) };
        for &n in &net.names {
            if is_made(n) || !(below_ok || net.o.views[n].dir.y >= horizon) {
                continue;
            }
            if let Some(&m) = net.nb[n].iter().find(|&&m| is_made(m)) {
                let path = self.trim(net.walk(vec![m, n], views, &above));
                return Some(Pick { kind: Kind::Grow, frames: path.iter().map(|&x| (x, is_made(x))).collect(), by: "last" });
            }
        }
        None
    }
}

/// The next clip for a run (c5's yield rule where the yield planner is on).
pub fn next_clip(net: &Net) -> Option<Pick> {
    Ctx::new(net, &Logistic).next_clip()
}

/// The same with another source of evidence about which views get kept.
pub fn next_clip_with(net: &Net, ev: &dyn Evidence) -> Option<Pick> {
    Ctx::new(net, ev).next_clip()
}

/// The ring's direction of travel as a vector (for tests and the page): unused by the choosers.
pub fn heading(net: &Net, path: &[usize]) -> Vec<V3> {
    net.tangents(path)
}

#[allow(dead_code)]
fn mean_of(a: &[f64]) -> f64 {
    np_mean(a)
}
