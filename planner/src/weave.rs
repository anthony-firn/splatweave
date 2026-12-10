//! Clips over the network, from one root picture until every view exists and is cross-linked, with a toy generator
//! standing in for the video model.
//!
//! A clip is a smooth walk of `views_per_clip` views (17 frames: each view, then three in-between frames that are
//! thrown away because nothing else ever checks them). Some of its views are given (they exist and are held); the
//! others are drawn by the generator.
//!
//! THE TOY GENERATOR. Every view carries a small vector of "details" (how small details came out); the root
//! picture's are zero. A clip draws its new views as one random walk of details along the clip, pinned to its given
//! views: the farther a new view is from a given one, the more its details wander, and every view of the clip shares
//! the same walk, so a clip agrees with itself. Two clips that never shared a view do not agree. Where a view is made
//! again, it may start from nothing, from the view as it is, or from a render of the shared object (the mean of the
//! view and its finished neighbours); a remake that starts from something keeps (1 - strength) of it. The drawn view
//! also lands a little off its node (a shared offset per clip plus a little per view), as the real model does not
//! follow its guide exactly. It is a model to compare schedules with, not a model of any real generator.

use crate::geom::{angle, Grid, Rng, V3};
use crate::net::{Net, GAP_MARGIN};
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// Dimensions of a view's details in the toy.
pub const K: usize = 3;
/// The fit's mark (0 like most views, 1 twice the usual difference) from which a view is redone first.
pub const MARK: f64 = 0.4;
/// So often at most is a view redone by a repairing clip.
pub const REDO: u32 = 2;
/// A view more than this many degrees from the root's direction is on the far side.
pub const FAR_DEG: f64 = 120.0;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Order {
    /// As in the reference run: the growing clip whose start is fewest clips from the root goes first, and what exists is
    /// cross-linked before the next ring grows.
    RootFirst,
    /// This lab's own simple version: the growing clip that reaches most uncovered sphere goes first; growing and
    /// cross-referencing clips take turns.
    CoverageFirst,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Start {
    Noise,
    Existing,
    Render,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Grow,
    Cross,
    Repair,
}

#[derive(Clone, Debug)]
pub struct Settings {
    pub order: Order,
    /// Cross-linking clips (off: growing clips only).
    pub cross: bool,
    /// Repairing clips for the worst-marked views (with cross-linking only).
    pub repair: bool,
    pub start: Start,
    pub seed: u64,
    /// Degrees: the spread of where a drawn view lands from its node.
    pub place_deg: f64,
    /// Toy: the spread of a clip's walk of details over one usual step between views.
    pub drift: f64,
    /// Toy: each drawn view's own small difference.
    pub noise: f64,
    /// Toy: how much of a remade view is drawn new when it starts from something (0.72 in the trials).
    pub strength: f64,
    pub views_per_clip: usize,
    pub max_clips: usize,
    /// Keep a snapshot after every clip for the page.
    pub record: bool,
    /// Direction of the root picture.
    pub root_az: f64,
    pub root_el: f64,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings {
            order: Order::RootFirst,
            cross: true,
            repair: true,
            start: Start::Existing,
            seed: 1,
            place_deg: 1.5,
            drift: 1.0,
            noise: 0.15,
            strength: 0.72,
            views_per_clip: 5,
            max_clips: 0,
            record: false,
            root_az: 35.0,
            root_el: 12.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Clip {
    pub kind: Kind,
    pub frames: Vec<(usize, bool)>,
}

/// After each clip: shares of views made (all, far side), and the toy's mean disagreement between linked made views
/// and mean difference from the root's look.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub made: f64,
    pub far: f64,
    pub disagree: f64,
    pub drift: f64,
}

/// Snapshots for the page, one per clip (index 0: before the first clip).
#[derive(Default)]
pub struct History {
    pub pos: Vec<Vec<f32>>,
    pub flags: Vec<Vec<u8>>,
    pub depth: Vec<Vec<u8>>,
    pub mark: Vec<Vec<f32>>,
    pub edge_ids: HashMap<(usize, usize), usize, Fx>,
    pub edges: Vec<(usize, usize)>,
    pub edge_state: Vec<Vec<u8>>,
    /// The clip that led to each snapshot, named as the views stood then (a later snap renames clip records).
    pub clip: Vec<Option<(Kind, Vec<(usize, bool)>)>>,
}

pub const FLAG_MADE: u8 = 1;
pub const FLAG_ROOT: u8 = 2;
pub const FLAG_ADDED: u8 = 4;
pub const FLAG_GIVEN: u8 = 8;
pub const FLAG_NEW: u8 = 16;
pub const FLAG_FAR: u8 = 32;
pub const FLAG_EXISTS: u8 = 64;

/// A small deterministic hasher for the link maps (the default one needs randomness the browser build lacks).
#[derive(Default, Clone, Copy)]
pub struct FxHasher(u64);
impl Hasher for FxHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ b as u64).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
        }
    }
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
}
pub type Fx = BuildHasherDefault<FxHasher>;

fn key(a: usize, b: usize) -> (usize, usize) {
    if a < b {
        (a, b)
    } else {
        (b, a)
    }
}

fn size(v: &[f64; K]) -> f64 {
    (v.iter().map(|x| x * x).sum::<f64>() / K as f64).sqrt()
}

fn diff(a: &[f64; K], b: &[f64; K]) -> f64 {
    let mut d = [0.0; K];
    for i in 0..K {
        d[i] = a[i] - b[i];
    }
    size(&d)
}

pub struct Weave {
    pub net: Net,
    pub s: Settings,
    pub root: usize,
    pub made: Vec<bool>,
    pub depth: Vec<u32>,
    pub redone: Vec<u32>,
    pub e: Vec<[f64; K]>,
    pub drawn: Vec<V3>,
    pub asked: Vec<V3>,
    pub far: Vec<bool>,
    pub walked: HashMap<(usize, usize), u8, Fx>,
    pub clips: Vec<Clip>,
    pub stats: Vec<Stats>,
    pub history: History,
    pub snapped: usize,
    pub filled: usize,
    pub crossed: usize,
    pub refused: usize,
    rng: Rng,
    samples: Vec<V3>,
    sample_grid: Grid,
    candidates: Vec<(usize, usize, usize, usize)>,
    checked: usize,
}

pub const NONE: u32 = u32::MAX;

impl Weave {
    pub fn new(net: Net, s: Settings) -> Weave {
        let n = net.len();
        let want = crate::geom::from_az_el(s.root_az, s.root_el);
        let root = (0..n).max_by(|&a, &b| net.p[a].dot(want).total_cmp(&net.p[b].dot(want))).unwrap_or(0);
        let samples = crate::geom::fibonacci(12 * n.max(40));
        let sample_grid = Grid::new(&samples, net.link * 2.0);
        let far = (0..n).map(|i| angle(net.p0[i], net.p0[root]).to_degrees() > FAR_DEG).collect();
        let candidates = net.crossing_candidates();
        let mut w = Weave {
            made: vec![false; n],
            depth: vec![NONE; n],
            redone: vec![0; n],
            e: vec![[0.0; K]; n],
            drawn: net.p.clone(),
            asked: net.p.clone(),
            far,
            walked: HashMap::default(),
            clips: Vec::new(),
            stats: Vec::new(),
            history: History::default(),
            snapped: 0,
            filled: 0,
            crossed: 0,
            refused: 0,
            rng: Rng::new(s.seed),
            samples,
            sample_grid,
            candidates,
            checked: 0,
            root,
            net,
            s,
        };
        w.made[root] = true;
        w.depth[root] = 0;
        w.stats.push(w.measure());
        if w.s.record {
            w.snapshot(None);
        }
        w
    }

    /// Weave until nothing is left to do (or the clip limit).
    pub fn run(&mut self) {
        let limit = if self.s.max_clips > 0 { self.s.max_clips } else { 8 * self.net.n_plan + 50 };
        while self.clips.len() < limit {
            let Some((kind, frames)) = self.next_clip() else { break };
            self.make(kind, frames);
        }
    }

    fn walked_at(&self, a: usize, b: usize) -> u8 {
        self.walked.get(&key(a, b)).copied().unwrap_or(0)
    }

    fn grow_nodes(&mut self, n: usize) {
        let m = self.net.len();
        if m <= n {
            return;
        }
        let extra = m - n;
        self.made.extend(std::iter::repeat_n(false, extra));
        self.depth.extend(std::iter::repeat_n(NONE, extra));
        self.redone.extend(std::iter::repeat_n(0, extra));
        self.e.extend(std::iter::repeat_n([0.0; K], extra));
        for k in n..m {
            self.drawn.push(self.net.p[k]);
            self.asked.push(self.net.p[k]);
            self.far.push(angle(self.net.p[k], self.net.p0[self.root]).to_degrees() > FAR_DEG);
        }
    }

    /// Hops (along walkable links) from every node to the nearest node that is not made; `cap` when farther.
    fn hops_to_unmade(&self, cap: u32) -> Vec<u32> {
        self.bfs(|i| !self.made[i], cap)
    }

    fn hops_to_made(&self, cap: u32) -> Vec<u32> {
        self.bfs(|i| self.made[i], cap)
    }

    fn bfs(&self, source: impl Fn(usize) -> bool, cap: u32) -> Vec<u32> {
        let n = self.net.len();
        let mut h = vec![cap; n];
        let mut q = std::collections::VecDeque::new();
        for i in 0..n {
            if source(i) {
                h[i] = 0;
                q.push_back(i);
            }
        }
        while let Some(i) = q.pop_front() {
            if h[i] + 1 >= cap {
                continue;
            }
            for &j in &self.net.wnb[i] {
                if h[j] > h[i] + 1 {
                    h[j] = h[i] + 1;
                    q.push_back(j);
                }
            }
        }
        h
    }

    /// The next clip: (kind, [(view, given)]), or None when every reachable view exists and nothing is left to link.
    pub fn next_clip(&self) -> Option<(Kind, Vec<(usize, bool)>)> {
        let alt = |p: Vec<usize>| p.into_iter().enumerate().map(|(i, n)| (n, i % 2 == 0)).collect::<Vec<_>>();
        let given = |p: Vec<usize>| p.into_iter().map(|n| (n, self.made[n])).collect::<Vec<_>>();
        match self.s.order {
            Order::RootFirst => {
                if self.s.cross && self.s.repair {
                    if let Some(p) = self.repair() {
                        return Some((Kind::Repair, alt(p)));
                    }
                }
                let grow = self.grow_root_first();
                let farthest = (0..self.net.len()).filter(|&i| self.made[i]).map(|i| self.depth[i]).max().unwrap_or(0);
                if let Some((_, hd)) = &grow {
                    if !self.s.cross || *hd < farthest {
                        return grow.map(|(p, _)| (Kind::Grow, given(p)));
                    }
                }
                if self.s.cross {
                    if let Some(p) = self.cross_clip() {
                        return Some((Kind::Cross, alt(p)));
                    }
                }
                if let Some((p, _)) = grow {
                    return Some((Kind::Grow, given(p)));
                }
            }
            Order::CoverageFirst => {
                let after_grow = self.clips.last().is_some_and(|c| c.kind == Kind::Grow);
                if self.s.cross && after_grow {
                    if let Some(p) = self.s.repair.then(|| self.repair()).flatten() {
                        return Some((Kind::Repair, alt(p)));
                    }
                    if let Some(p) = self.cross_clip() {
                        return Some((Kind::Cross, alt(p)));
                    }
                }
                if let Some(p) = self.grow_coverage() {
                    return Some((Kind::Grow, given(p)));
                }
                if self.s.cross {
                    if let Some(p) = self.s.repair.then(|| self.repair()).flatten() {
                        return Some((Kind::Repair, alt(p)));
                    }
                    if let Some(p) = self.cross_clip() {
                        return Some((Kind::Cross, alt(p)));
                    }
                }
            }
        }
        // last resort: from any made view into a neighbour that is not
        let fresh = |_: usize, c: usize| Some(if self.made[c] { 0.2 } else { -1.0 });
        for n in 0..self.net.len() {
            if self.made[n] {
                continue;
            }
            if let Some(&m) = self.net.wnb[n].iter().find(|&&m| self.made[m]) {
                let p = self.trim(self.net.walk(vec![m, n], self.s.views_per_clip, &fresh));
                return Some((Kind::Grow, given(p)));
            }
        }
        None
    }

    /// A clip has 4n + 1 frames: drop views from the end until (views - 1) steps of four frames fit.
    fn trim(&self, mut p: Vec<usize>) -> Vec<usize> {
        let between = 16 / (self.s.views_per_clip.max(2) - 1) - 1;
        while p.len() > 2 && ((p.len() - 1) * (between + 1)) % 4 != 0 {
            p.pop();
        }
        p
    }

    /// The heads a growing clip may start from: the root and each neighbour, and every pair of linked made views
    /// within reach of a view that does not exist yet.
    fn heads(&self) -> Vec<Vec<usize>> {
        let reach = self.s.views_per_clip as u32;
        let hops = self.hops_to_unmade(reach);
        let mut heads: Vec<Vec<usize>> = self.net.wnb[self.root].iter().map(|&s| vec![self.root, s]).collect();
        for u in 0..self.net.len() {
            if !self.made[u] {
                continue;
            }
            for &v in &self.net.wnb[u] {
                if self.made[v] && hops[v] + 2 <= reach {
                    heads.push(vec![u, v]);
                }
            }
        }
        heads
    }

    /// Growing, root first (the reference run's rule): of all clips that walk on from views that exist into views that do
    /// not, the one whose start is fewest clips from the root; then the most new views, ending on a view that exists.
    /// Returns the path and how many clips its start is from the root.
    fn grow_root_first(&self) -> Option<(Vec<usize>, u32)> {
        let v = self.s.views_per_clip;
        let fresh = |_: usize, c: usize| Some(if self.made[c] { 0.2 } else { -1.0 });
        let walks: Vec<(usize, f64, Vec<usize>, u32)> = self
            .heads()
            .into_iter()
            .filter_map(|head| {
                let path = self.trim(self.net.walk(head, v, &fresh));
                let new = path.iter().filter(|&&n| !self.made[n]).count();
                let first = path.iter().position(|&n| !self.made[n])?;
                let hd = path[..first].iter().map(|&n| self.depth[n]).max().unwrap_or(0);
                let score = -100.0 * hd as f64 + new as f64 + 0.25 * (path.len() - new) as f64 + if self.made[*path.last().unwrap()] { 0.8 } else { 0.0 };
                Some((new, score, path, hd))
            })
            .collect();
        for least in [3.min(v - 2), 2, 1] {
            let mut best: Option<&(usize, f64, Vec<usize>, u32)> = None;
            for w in walks.iter().filter(|w| w.0 >= least) {
                if best.is_none_or(|b| w.1 > b.1) {
                    best = Some(w);
                }
            }
            if let Some(b) = best {
                return Some((b.2.clone(), b.3));
            }
        }
        None
    }

    /// Growing, coverage first (this lab's own simple version): the clip whose new views lie farthest from every view
    /// that exists (in hops, up to three each), so growth reaches into open sphere; then views that exist at its
    /// start and end, as above.
    fn grow_coverage(&self) -> Option<Vec<usize>> {
        let v = self.s.views_per_clip;
        let fresh = |_: usize, c: usize| Some(if self.made[c] { 0.2 } else { -1.0 });
        let away = self.hops_to_made(4);
        let walks: Vec<(usize, f64, Vec<usize>)> = self
            .heads()
            .into_iter()
            .filter_map(|head| {
                let path = self.trim(self.net.walk(head, v, &fresh));
                let new = path.iter().filter(|&&n| !self.made[n]).count();
                if new == 0 {
                    return None;
                }
                let reach: f64 = path.iter().filter(|&&n| !self.made[n]).map(|&n| away[n].min(3) as f64).sum();
                let score = reach + 0.25 * (path.len() - new) as f64 + if self.made[*path.last().unwrap()] { 0.8 } else { 0.0 };
                Some((new, score, path))
            })
            .collect();
        for least in [3.min(v - 2), 2, 1] {
            let mut best: Option<&(usize, f64, Vec<usize>)> = None;
            for w in walks.iter().filter(|w| w.0 >= least) {
                if best.is_none_or(|b| w.1 > b.1) {
                    best = Some(w);
                }
            }
            if let Some(b) = best {
                return Some(b.2.clone());
            }
        }
        None
    }

    /// Cross-linking (the reference run's rule): a smooth walk through made views along links no clip has walked. Every
    /// other view is held; the ones between are made again, each now held from both sides by views of other clips.
    /// A view is redone this way once; views of the first clip are never redone.
    fn cross_clip(&self) -> Option<Vec<usize>> {
        let v = self.s.views_per_clip;
        let among = |cur: usize, c: usize| if !self.made[c] { None } else if self.walked_at(cur, c) == 0 { Some(-1.0) } else { Some(0.3) };
        let fit = |x: usize| self.redone[x] == 0 && self.depth[x] > 1 && x != self.root;
        let mut best: Option<(f64, Vec<usize>)> = None;
        for u in 0..self.net.len() {
            if !self.made[u] {
                continue;
            }
            for &w in &self.net.wnb[u] {
                if !self.made[w] || self.walked_at(u, w) != 0 || !(fit(u) || fit(w)) {
                    continue;
                }
                let mut first = self.net.walk(vec![u, w], 3, &among);
                first.reverse();
                let mut path = self.net.walk(first, v, &among);
                if path.len() % 2 == 0 {
                    path.pop();
                }
                // (where the far end cannot be redone, the walk is cut back to its longest odd start that can: a
                // change from the reference run, where such a walk was dropped whole and views by it stayed in one clip)
                while path.len() >= 3 && path.iter().skip(1).step_by(2).any(|&x| !fit(x)) {
                    path.truncate(path.len() - 2);
                }
                if path.len() < 3 {
                    continue;
                }
                let new = path.windows(2).filter(|e| self.walked_at(e[0], e[1]) == 0).count();
                if new + 2 < path.len() {
                    continue;
                }
                let score = new as f64 - 0.3 * path.iter().map(|&x| self.depth[x]).min().unwrap_or(0) as f64;
                if best.as_ref().is_none_or(|b| score > b.0) {
                    best = Some((score, path));
                }
            }
        }
        best.map(|b| b.1)
    }

    /// The toy's stand-in for the Gaussian fit's mark: how far a view's details are from the mean of it and its made
    /// neighbours (the shared object all views make), as a rank (0 like the median view, 1 twice its difference), and
    /// the neighbour on whose side the difference sits.
    pub fn marks(&self) -> Vec<Option<(f64, usize)>> {
        let n = self.net.len();
        let mut raw: Vec<Option<(f64, usize)>> = vec![None; n];
        for v in 0..n {
            if !self.made[v] || v == self.root {
                continue;
            }
            let nbm: Vec<usize> = self.net.wnb[v].iter().copied().filter(|&m| self.made[m]).collect();
            if nbm.is_empty() {
                continue;
            }
            let mut c = self.e[v];
            for &m in &nbm {
                for i in 0..K {
                    c[i] += self.e[m][i];
                }
            }
            for x in c.iter_mut() {
                *x /= (nbm.len() + 1) as f64;
            }
            let toward = *nbm.iter().max_by(|&&a, &&b| diff(&self.e[v], &self.e[a]).total_cmp(&diff(&self.e[v], &self.e[b]))).unwrap();
            raw[v] = Some((diff(&self.e[v], &c), toward));
        }
        let all: Vec<f64> = raw.iter().flatten().map(|m| m.0).collect();
        let med = crate::geom::median(&all).max(1e-12);
        raw.into_iter().map(|m| m.map(|(d, t)| (d / med - 1.0, t))).collect()
    }

    /// Repairing (the reference run's rule): the clip that redoes the most wanted view, straight through it from one made
    /// neighbour to the one opposite, both held, and on through a second wanted view where the line goes on to
    /// another view that can be held. First choice is the line from the side the mark points to. At least one of its
    /// links must be new to cross-referencing clips, so no clip is made twice.
    fn repair(&self) -> Option<Vec<usize>> {
        let marks = self.marks();
        let n = self.net.len();
        let mut want = vec![0.0f64; n];
        let mut side = vec![usize::MAX; n];
        let mut any = false;
        for v in 0..n {
            if let Some((rank, toward)) = marks[v] {
                if rank >= MARK && self.depth[v] > 1 && self.redone[v] < REDO {
                    want[v] = 1.0 + rank;
                    side[v] = toward;
                    any = true;
                }
            }
        }
        if !any {
            return None;
        }
        let tm = self.net.turn_max;
        let mut best: Option<(f64, Vec<usize>)> = None;
        for x in 0..n {
            if want[x] == 0.0 {
                continue;
            }
            for &a in &self.net.wnb[x] {
                for &b in &self.net.wnb[x] {
                    if a == b || !self.made[a] || !self.made[b] || self.net.turn(a, x, b) > tm {
                        continue;
                    }
                    let mut paths: Vec<Vec<usize>> = Vec::new();
                    if a < b {
                        paths.push(vec![a, x, b]);
                    }
                    for &y in &self.net.wnb[b] {
                        if want[y] == 0.0 || y == a || y == x || self.net.turn(x, b, y) > tm {
                            continue;
                        }
                        for &c in &self.net.wnb[y] {
                            if self.made[c] && c != a && c != x && c != b && self.net.turn(b, y, c) <= tm {
                                paths.push(vec![a, x, b, y, c]);
                            }
                        }
                    }
                    for path in paths {
                        let links: Vec<u8> = path.windows(2).map(|e| self.walked_at(e[0], e[1])).collect();
                        if links.iter().all(|&k| k >= 3) {
                            continue; // every link has been cross-linked: this clip, or its like, was made before
                        }
                        let again: Vec<usize> = path.iter().copied().skip(1).step_by(2).collect();
                        let held: Vec<usize> = path.iter().copied().step_by(2).collect();
                        let top = again.iter().map(|&k| want[k]).fold(0.0, f64::max);
                        let sum: f64 = again.iter().map(|&k| want[k]).sum();
                        let sided = again.iter().enumerate().filter(|&(i, &k)| side[k] == path[2 * i] || side[k] == path[2 * i + 2]).count() as f64;
                        let fresh = links.iter().filter(|&&k| k == 0).count() as f64 / links.len() as f64;
                        let sharp = (0..path.len() - 2).map(|i| self.net.turn(path[i], path[i + 1], path[i + 2])).fold(0.0, f64::max) / tm;
                        let held_wanted = held.iter().filter(|&&k| want[k] > 0.0).count() as f64;
                        let near = again.iter().map(|&k| self.depth[k]).min().unwrap_or(0) as f64;
                        let score = top + 0.5 * sum + 1.5 * sided + 0.3 * fresh - 0.5 * sharp - 0.5 * held_wanted - 0.5 * near;
                        if best.as_ref().is_none_or(|b| score > b.0) {
                            best = Some((score, path));
                        }
                    }
                }
            }
        }
        best.map(|b| b.1)
    }

    /// Make a clip: the toy draws its new views, the shell follows, holes and crossings get nodes.
    pub fn make(&mut self, kind: Kind, frames: Vec<(usize, bool)>) {
        let m = frames.len();
        let step = self.net.step;
        let pos: Vec<V3> = frames.iter().map(|&(v, _)| self.net.p[v]).collect();
        // distance along the clip, in usual steps
        let mut along = vec![0.0; m];
        for i in 1..m {
            along[i] = along[i - 1] + angle(pos[i - 1], pos[i]) / step;
        }
        // one walk of details for the whole clip (its in-between frames are where it wanders; they are thrown away)
        let mut walk = vec![[0.0; K]; m];
        for i in 1..m {
            let sd = self.s.drift * (along[i] - along[i - 1]).max(0.0).sqrt();
            for k in 0..K {
                walk[i][k] = walk[i - 1][k] + sd * self.rng.normal();
            }
        }
        let shift = self.rng.normal3() * self.s.place_deg.to_radians();
        let given_depth = frames.iter().filter(|f| f.1).map(|f| self.depth[f.0]).min().unwrap_or(0);
        let g = given_depth.saturating_add(1);
        let before = self.e.clone();
        for i in 0..m {
            let (v, given) = frames[i];
            if given {
                continue;
            }
            let l = (0..i).rev().find(|&j| frames[j].1);
            let r = (i + 1..m).find(|&j| frames[j].1);
            let mut drawn = [0.0; K];
            match (l, r) {
                (Some(l), Some(r)) => {
                    let t = (along[i] - along[l]) / (along[r] - along[l]).max(1e-9);
                    for k in 0..K {
                        let anchor = (1.0 - t) * self.e[frames[l].0][k] + t * self.e[frames[r].0][k];
                        let pin = (1.0 - t) * walk[l][k] + t * walk[r][k];
                        drawn[k] = anchor + walk[i][k] - pin;
                    }
                }
                (Some(j), None) | (None, Some(j)) => {
                    for k in 0..K {
                        drawn[k] = self.e[frames[j].0][k] + walk[i][k] - walk[j][k];
                    }
                }
                (None, None) => {
                    for k in 0..K {
                        drawn[k] = walk[i][k];
                    }
                }
            }
            for x in drawn.iter_mut() {
                *x += self.s.noise * self.rng.normal();
            }
            let remade = self.made[v];
            let start = if !remade {
                None
            } else {
                match self.s.start {
                    Start::Noise => None,
                    Start::Existing => Some(before[v]),
                    Start::Render => {
                        let mut c = before[v];
                        let nbm: Vec<usize> = self.net.wnb[v].iter().copied().filter(|&x| self.made[x]).collect();
                        for &x in &nbm {
                            for k in 0..K {
                                c[k] += before[x][k];
                            }
                        }
                        for x in c.iter_mut() {
                            *x /= (nbm.len() + 1) as f64;
                        }
                        Some(c)
                    }
                }
            };
            self.e[v] = match start {
                None => drawn,
                Some(s0) => {
                    let mut out = [0.0; K];
                    for k in 0..K {
                        out[k] = (1.0 - self.s.strength) * s0[k] + self.s.strength * drawn[k];
                    }
                    out
                }
            };
            let here = self.net.p[v];
            let own = self.rng.normal3() * (0.3 * self.s.place_deg.to_radians());
            self.asked[v] = here;
            self.drawn[v] = (here + shift.tangent(here) + own.tangent(here)).unit();
            if remade {
                self.redone[v] += 1;
                self.depth[v] = self.depth[v].min(g);
            } else {
                self.depth[v] = g;
            }
            self.made[v] = true;
        }
        let mark = if kind == Kind::Grow { 2 } else { 3 };
        for w in frames.windows(2) {
            let e = self.walked.entry(key(w[0].0, w[1].0)).or_insert(0);
            *e = (*e).max(mark);
        }
        let new_views: Vec<usize> = frames.iter().filter(|f| !f.1).map(|f| f.0).collect();
        self.clips.push(Clip { kind, frames });
        self.settle(&new_views);
        self.stats.push(self.measure());
        if self.s.record {
            let last = self.clips.len() - 1;
            self.snapshot(Some(last));
        }
    }

    /// After a clip: snap views that landed nearer to a free node, carry the shell, add nodes in holes and at
    /// crossings, and see again which links may be walked.
    fn settle(&mut self, new_views: &[usize]) {
        self.snap(new_views);
        self.net.carry(&self.made, &self.drawn, 12);
        // holes: only where views of this clip now stand
        let mut look = Vec::new();
        let mut scratch = Vec::new();
        let mut seen = vec![false; self.samples.len()];
        for &v in new_views {
            self.sample_grid.near(self.drawn[v], self.net.link * 2.0, &mut scratch);
            for &k in &scratch {
                if !seen[k] && angle(self.samples[k], self.drawn[v]) < self.net.link * 2.0 {
                    seen[k] = true;
                    look.push(self.samples[k]);
                }
            }
        }
        let n = self.net.len();
        let (added, refused) = self.net.fill(&self.made, &look, 6);
        self.filled += added.len();
        self.refused += refused;
        for &k in &added {
            self.candidates.retain(|&(a, b, c, d)| self.net.nb[a].contains(&b) && self.net.nb[c].contains(&d));
            let fresh: Vec<(usize, usize)> = self.net.nb[k].iter().map(|&m| (m.min(k), m.max(k))).collect();
            let more = self.net.crossings_of(&fresh);
            self.candidates.extend(more);
        }
        self.grow_nodes(n);
        let n = self.net.len();
        let (added, _) = self.net.cross(&self.made, &mut self.candidates, self.checked, 8);
        self.checked = self.net.len();
        self.crossed += added.len();
        self.grow_nodes(n);
        if self.clips.len() % 100 == 0 {
            self.candidates = self.net.crossing_candidates(); // the shell drifts: look again now and then
        }
        self.net.refresh();
    }

    /// A view whose picture landed nearer to another node, where no picture exists yet, moves to that node: its own
    /// node is free again and is made later (the clip records are renamed with it).
    fn snap(&mut self, views: &[usize]) {
        let margin = GAP_MARGIN * self.net.step; // 1.5 degrees at 560 views
        let grid = Grid::new(&self.net.p, self.net.link);
        let mut scratch = Vec::new();
        for &n in views {
            if !self.made[n] || n == self.root {
                continue;
            }
            let d = self.drawn[n];
            grid.near(d, self.net.link, &mut scratch);
            let Some(j) = scratch.iter().copied().filter(|&j| j != n).min_by(|&a, &b| angle(d, self.net.p[a]).total_cmp(&angle(d, self.net.p[b])).then(a.cmp(&b))) else {
                continue;
            };
            if self.made[j] || angle(d, self.asked[n]) - angle(d, self.net.p[j]) < margin {
                continue;
            }
            self.made[j] = true;
            self.e[j] = self.e[n];
            self.depth[j] = self.depth[n];
            self.redone[j] = self.redone[n];
            self.drawn[j] = d;
            self.asked[j] = self.net.p[j];
            self.made[n] = false;
            self.depth[n] = NONE;
            self.redone[n] = 0;
            self.e[n] = [0.0; K];
            self.drawn[n] = self.net.p[n];
            for c in self.clips.iter_mut() {
                for f in c.frames.iter_mut() {
                    if f.0 == n {
                        f.0 = j;
                    }
                }
            }
            self.snapped += 1;
            self.rewalk();
        }
    }

    fn rewalk(&mut self) {
        self.walked.clear();
        for c in &self.clips {
            let mark = if c.kind == Kind::Grow { 2 } else { 3 };
            for w in c.frames.windows(2) {
                let e = self.walked.entry(key(w[0].0, w[1].0)).or_insert(0);
                *e = (*e).max(mark);
            }
        }
    }

    pub fn measure(&self) -> Stats {
        let n = self.net.len();
        let made = (0..n).filter(|&i| self.made[i]).count();
        let far_all = (0..n).filter(|&i| self.far[i]).count();
        let far_made = (0..n).filter(|&i| self.far[i] && self.made[i]).count();
        let (mut sum, mut cnt) = (0.0, 0usize);
        for a in 0..n {
            if !self.made[a] {
                continue;
            }
            for &b in &self.net.wnb[a] {
                if a < b && self.made[b] {
                    sum += diff(&self.e[a], &self.e[b]);
                    cnt += 1;
                }
            }
        }
        let drift = (0..n).filter(|&i| self.made[i]).map(|i| size(&self.e[i])).sum::<f64>() / made.max(1) as f64;
        Stats { made: made as f64 / n as f64, far: far_made as f64 / far_all.max(1) as f64, disagree: if cnt > 0 { sum / cnt as f64 } else { 0.0 }, drift }
    }

    fn snapshot(&mut self, clip: Option<usize>) {
        let n = self.net.len();
        let mut pos = Vec::with_capacity(n * 3);
        for p in &self.net.p {
            pos.extend_from_slice(&[p.x as f32, p.y as f32, p.z as f32]);
        }
        let mut flags: Vec<u8> = (0..n)
            .map(|i| FLAG_EXISTS | (self.made[i] as u8 * FLAG_MADE) | ((i == self.root) as u8 * FLAG_ROOT) | (self.net.added[i] as u8 * FLAG_ADDED) | (self.far[i] as u8 * FLAG_FAR))
            .collect();
        if let Some(c) = clip {
            for &(v, g) in &self.clips[c].frames {
                flags[v] |= if g { FLAG_GIVEN } else { FLAG_NEW };
            }
        }
        let depth = (0..n).map(|i| if self.depth[i] == NONE { 255 } else { self.depth[i].min(254) as u8 }).collect();
        let marks = self.marks();
        let mark = (0..n).map(|i| if self.made[i] { marks[i].map(|m| m.0 as f32).unwrap_or(0.0) } else { f32::NAN }).collect();
        let h = &mut self.history;
        let mut state = vec![0u8; h.edges.len()];
        for a in 0..n {
            for &b in &self.net.nb[a] {
                if a >= b {
                    continue;
                }
                let id = *h.edge_ids.entry((a, b)).or_insert_with(|| {
                    h.edges.push((a, b));
                    state.push(0);
                    h.edges.len() - 1
                });
                let walkable = self.net.wnb[a].contains(&b);
                let w = self.walked.get(&(a, b)).copied().unwrap_or(0);
                state[id] = if !walkable { 1 } else if w == 0 { 2 } else if w == 2 { 3 } else { 4 };
            }
        }
        h.pos.push(pos);
        h.flags.push(flags);
        h.depth.push(depth);
        h.mark.push(mark);
        h.edge_state.push(state);
        h.clip.push(clip.map(|c| (self.clips[c].kind, self.clips[c].frames.clone())));
    }

    /// For every made view: in how many clips it appears, and in how many directions clips pass through it (lines
    /// more than 45 degrees apart count as different directions).
    pub fn coverage_by_clips(&self) -> (Vec<u32>, Vec<u32>) {
        let n = self.net.len();
        let mut count = vec![0u32; n];
        let mut dirs: Vec<Vec<V3>> = vec![Vec::new(); n];
        for c in &self.clips {
            let f = &c.frames;
            for i in 0..f.len() {
                let v = f[i].0;
                count[v] += 1;
                let a = if i > 0 { self.net.p[f[i - 1].0] } else { self.net.p[v] };
                let b = if i + 1 < f.len() { self.net.p[f[i + 1].0] } else { self.net.p[v] };
                let d = (b - a).tangent(self.net.p[v]);
                if d.norm() > 1e-9 {
                    dirs[v].push(d.unit());
                }
            }
        }
        let cos45 = 45f64.to_radians().cos();
        let ways = dirs
            .iter()
            .map(|ds| {
                let mut kept: Vec<V3> = Vec::new();
                for &d in ds {
                    if kept.iter().all(|k| k.dot(d).abs() < cos45) {
                        kept.push(d);
                    }
                }
                kept.len() as u32
            })
            .collect();
        (count, ways)
    }

    /// Nodes that can be reached from the root along walkable links.
    pub fn reachable(&self) -> Vec<bool> {
        let mut seen = vec![false; self.net.len()];
        let mut q = vec![self.root];
        seen[self.root] = true;
        while let Some(i) = q.pop() {
            for &j in &self.net.wnb[i] {
                if !seen[j] {
                    seen[j] = true;
                    q.push(j);
                }
            }
        }
        seen
    }
}

