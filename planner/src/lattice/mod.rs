//! The lattice planner of the c5 run (car_weave), ported: a lattice of camera nodes over the sphere round the object,
//! a ring at the root picture's height, rows and columns above and below it (arms), cross-linking clips at an angle to
//! the clips that made their views, repairs, refinement from the fit's measurements, and the shell that follows where
//! the cameras landed.
//!
//! `Net` is the planner's view of a run's records (`orbit::Orbit`): the shell as it stands, which views are made,
//! doubted or settled, and the links a clip may walk. `choose` picks the next clip, `refine` its refinements,
//! `shape` changes the lattice after a clip (snap, the ring's row, the grid, relax, fill, crossings), `frame` the
//! guides' framing. Every tuned number is in `config::Config`.
//!
//! The port follows car_weave line by line where an order or a tie decides the outcome (dicts in insertion order,
//! sets sorted where Python sorts them, numpy's summation order), so that on c5's records it makes the same choices.

pub mod choose;
pub mod config;
pub mod frame;
pub mod orbit;
pub mod refine;
pub mod shape;

pub use crate::geom::V3;
pub use config::Config;
pub use orbit::Orbit;
use std::collections::BTreeMap;

/// numpy's sum of a 1-D float array (pairwise, blocks of eight).
pub fn np_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut r = 0.0;
        for &x in a {
            r += x;
        }
        r
    } else if n <= 128 {
        let mut r = [0.0; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i < n - n % 8 {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        np_sum(&a[..n2]) + np_sum(&a[n2..])
    }
}

pub fn np_mean(a: &[f64]) -> f64 {
    np_sum(a) / a.len() as f64
}

/// numpy's median (NaN when empty).
pub fn np_median(a: &[f64]) -> f64 {
    if a.is_empty() {
        return f64::NAN;
    }
    let mut s = a.to_vec();
    s.sort_by(|x, y| x.total_cmp(y));
    let m = s.len() / 2;
    if s.len() % 2 == 1 {
        s[m]
    } else {
        np_mean(&[s[m - 1], s[m]])
    }
}

pub fn np_std(a: &[f64]) -> f64 {
    let m = np_mean(a);
    let d: Vec<f64> = a.iter().map(|x| (x - m).abs().powi(2)).collect();
    np_mean(&d).sqrt()
}

/// The mean of 3-vectors as numpy takes it along the first axis (rows added in order, then divided).
pub fn mean3(v: &[V3]) -> V3 {
    let mut s = V3::default();
    for &x in v {
        s = s + x;
    }
    let k = v.len() as f64;
    V3::new(s.x / k, s.y / k, s.z / k)
}

/// Python's x % m for a positive m.
pub fn pymod(x: f64, m: f64) -> f64 {
    let r = x % m;
    if r < 0.0 {
        r + m
    } else {
        r
    }
}

/// Python's round(x, nd): the nearest multiple of 10^-nd to the exact value.
pub fn pyround(x: f64, nd: usize) -> f64 {
    format!("{x:.nd$}").parse().unwrap_or(x)
}

pub fn deg(a: V3, b: V3) -> f64 {
    a.dot(b).clamp(-1.0, 1.0).acos().to_degrees()
}

pub fn norm(v: V3) -> f64 {
    v.dot(v).sqrt()
}

pub fn unit(v: V3) -> V3 {
    let n = norm(v);
    V3::new(v.x / n, v.y / n, v.z / n)
}

/// Degrees up and round (from +z towards +x) of a direction.
pub fn up_deg(d: V3) -> f64 {
    d.y.clamp(-1.0, 1.0).asin().to_degrees()
}

pub fn az_deg(d: V3) -> f64 {
    d.x.atan2(d.z).to_degrees()
}

/// The finished clips as replayed in the order they were made (car_weave `history`): how many clips each view is from
/// the root (depth), how often a cross-linking clip redid it, which links were walked (2 growing, 3 cross-linking),
/// the way each view's maker went through it, and the finished clips in order. Keys are the clip records' names,
/// '~' marks included.
#[derive(Clone, Debug, Default)]
pub struct History {
    pub depth: BTreeMap<String, u32>,
    pub redone: BTreeMap<String, u32>,
    pub walked: BTreeMap<(String, String), u8>,
    pub maker: BTreeMap<String, V3>,
    pub done: Vec<(String, Vec<String>)>,
    pub now: Option<String>,
}

impl History {
    pub fn depth_or(&self, n: &str, d: u32) -> u32 {
        self.depth.get(n).copied().unwrap_or(d)
    }
    pub fn redone_of(&self, n: &str) -> u32 {
        self.redone.get(n).copied().unwrap_or(0)
    }
    pub fn walked_of(&self, a: &str, b: &str) -> u8 {
        let k = if a <= b { (a.to_string(), b.to_string()) } else { (b.to_string(), a.to_string()) };
        self.walked.get(&k).copied().unwrap_or(0)
    }
}

/// The planner's view of a run.
#[derive(Clone)]
pub struct Net {
    pub o: Orbit,
    pub cfg: Config,
    pub hero: usize,
    /// Node by name.
    pub index: BTreeMap<String, usize>,
    /// Every node but the root, sorted by name.
    pub names: Vec<usize>,
    /// Where each node stands (unit), and its camera from the object's middle.
    pub p: Vec<V3>,
    pub x: Vec<V3>,
    /// Placed cameras that hold the shell; of those the ones nothing doubts; the doubted.
    pub fit: Vec<bool>,
    pub ok: Vec<bool>,
    pub doubt: Vec<bool>,
    pub right: Vec<V3>,
    /// The links a clip may walk.
    pub nb: Vec<Vec<usize>>,
}

/// A number from a record.
pub fn fj(r: &crate::json::Json, k: &str) -> Option<f64> {
    r.get(k).and_then(|x| x.f64())
}

impl Net {
    pub fn new(o: Orbit, cfg: Config) -> Result<Net, String> {
        let hero = o.index("hero").ok_or("lattice.json: no hero")?;
        let n = o.views.len();
        let mut net = Net { hero, index: BTreeMap::new(), names: Vec::new(), p: o.views.iter().map(|v| v.dir).collect(), x: vec![V3::default(); n], fit: vec![false; n], ok: vec![false; n], doubt: vec![false; n], right: vec![V3::default(); n], nb: vec![Vec::new(); n], o, cfg };
        net.sort_names();
        net.links();
        Ok(net)
    }

    pub fn sort_names(&mut self) {
        let mut names: Vec<usize> = (0..self.o.views.len()).filter(|&i| i != self.hero).collect();
        names.sort_by(|&a, &b| self.o.views[a].name.cmp(&self.o.views[b].name));
        self.names = names;
        self.index = self.o.views.iter().enumerate().map(|(i, v)| (v.name.clone(), i)).collect();
    }

    pub fn name(&self, i: usize) -> &str {
        &self.o.views[i].name
    }

    pub fn idx(&self, name: &str) -> Option<usize> {
        self.index.get(name).copied()
    }

    /// A picture exists for node i (the root's too).
    pub fn here(&self, i: usize) -> bool {
        self.o.pool.get(i).is_some_and(|p| p.is_some())
    }

    /// A view exists at node i (the root is no view).
    pub fn made(&self, i: usize) -> bool {
        i != self.hero && self.here(i)
    }

    /// The root picture or a view that exists.
    pub fn given(&self, i: usize) -> bool {
        i == self.hero || self.made(i)
    }

    pub fn fitted(&self, i: usize) -> Option<&crate::json::Json> {
        self.o.fitted_of(i)
    }

    fn fitted_dir(&self, i: usize) -> Option<V3> {
        self.fitted(i).and_then(|f| f.get("dir")).map(|d| {
            let a = d.nums();
            V3::new(a[0], a[1], a[2])
        })
    }

    /// Degrees between the placed camera of n and where the view was asked for (the plan, for a view with no record).
    pub fn off(&self, n: usize) -> f64 {
        let d = self.fitted_dir(n).unwrap_or_default();
        let a = self.o.asked[n].unwrap_or(self.o.views[n].dir);
        d.dot(a).clamp(-1.0, 1.0).acos().to_degrees()
    }

    /// The shell follows the placed cameras (car_weave `deform`).
    pub fn deform(&mut self) {
        let n = self.o.views.len();
        let sh = &self.cfg.shell;
        let mut fit = vec![false; n];
        let mut doubt = vec![false; n];
        for (k, f) in &self.o.fitted {
            let k = *k;
            if !self.here(k) {
                continue;
            }
            if f.get("distance").is_some() && fj(f, "overlap").unwrap_or(0.0) >= sh.overlap_min && self.off(k) <= sh.fit_off {
                fit[k] = true;
            } else {
                doubt[k] = true;
            }
        }
        for k in 0..n {
            if !fit[k] {
                continue;
            }
            let f = self.fitted(k).unwrap();
            let shift = f.get("shift_px").map(|s| s.nums()).unwrap_or(vec![0.0, 0.0]);
            let lens = fj(f, "lens").unwrap_or(1.0);
            if self.off(k) > sh.drop || f.get("kept").is_some_and(|x| x.truthy()) || (shift[0] * shift[0] + shift[1] * shift[1]).sqrt() > sh.shift * self.cfg.frame.width || !(sh.lens.0 <= lens && lens <= sh.lens.1) {
                doubt[k] = true;
            }
        }
        for pair in &self.o.disagree {
            let ids: Vec<Option<usize>> = pair.iter().map(|x| self.idx(x)).collect();
            if ids.iter().all(|i| i.is_some_and(|i| self.here(i))) && !ids.is_empty() {
                // (the one whose camera moved most; the first of equals)
                let mut best: Option<(f64, usize)> = None;
                for i in ids.into_iter().flatten() {
                    let m = self.fitted(i).and_then(|f| fj(f, "moved_deg")).unwrap_or(0.0);
                    if best.is_none_or(|b| m > b.0) {
                        best = Some((m, i));
                    }
                }
                doubt[best.unwrap().1] = true;
            }
        }
        for (v, sharp, same, t) in &self.o.head {
            if let Some(i) = self.idx(v) {
                if self.here(i) && (*sharp < sh.head_sharp || *same < sh.head_same) && (*t == 0.0 || Some(*t) == self.o.pool[i].map(|p| p.t)) {
                    doubt[i] = true;
                }
            }
        }
        let notes: Vec<&Vec<(String, Option<f64>)>> = [(self.cfg.edge_notes, &self.o.edge), (self.cfg.admit_notes, &self.o.admit)].into_iter().filter(|x| x.0).map(|x| x.1).collect();
        for list in notes {
            for (v, t) in list {
                if let Some(i) = self.idx(v) {
                    if self.here(i) && *t == self.o.pool[i].map(|p| p.t) {
                        doubt[i] = true;
                    }
                }
            }
        }
        self.ok = (0..n).map(|i| fit[i] && !doubt[i]).collect();
        self.x = self.carry(&fit);
        let hp = self.o.views[self.hero].pose;
        self.x[self.hero] = V3::new(hp[0][3], hp[1][3] - self.o.target_y, hp[2][3]);
        for i in 0..n {
            if i != self.hero {
                self.p[i] = unit(self.x[i]);
            }
        }
        self.fit = fit;
        self.doubt = doubt;
    }

    /// The shell: the views of `hold` where their cameras were placed, every other carried along by its neighbours.
    pub fn carry(&self, hold: &[bool]) -> Vec<V3> {
        let n = self.o.views.len();
        let r = self.cfg.shell.radius;
        let mut off = vec![V3::default(); n];
        for i in 0..n {
            if i != self.hero && hold[i] {
                let f = self.fitted(i).unwrap();
                off[i] = self.fitted_dir(i).unwrap() * fj(f, "distance").unwrap_or(r) - self.o.views[i].dir * r;
            }
        }
        let share = self.cfg.shell.carry_share;
        for _ in 0..self.cfg.shell.carry_sweeps {
            for i in 0..n {
                if i == self.hero || hold[i] {
                    continue;
                }
                let m: Vec<V3> = self.o.views[i].nb.iter().map(|&m| off[m]).collect();
                off[i] = mean3(&m) * share;
            }
        }
        (0..n).map(|i| self.o.views[i].dir * r + off[i]).collect()
    }

    /// The shell and the links that may be walked (car_weave `_links`).
    pub fn links(&mut self) {
        self.deform();
        let n = self.o.views.len();
        self.right = self.o.views.iter().map(|v| V3::new(v.pose[0][0], v.pose[1][0], v.pose[2][0])).collect();
        let same = self.cfg.shell.same.to_radians().cos();
        let roll_max = self.cfg.shell.roll_max;
        let mut nb = vec![Vec::new(); n];
        for &i in &self.names {
            nb[i] = self.o.views[i].nb.iter().copied().filter(|&m| self.roll(i, m) <= roll_max && self.p[i].dot(self.p[m]) < same).collect();
        }
        self.nb = nb;
    }

    /// Degrees the picture turns about its middle from view a to view b.
    pub fn roll(&self, a: usize, b: usize) -> f64 {
        let (da, db) = (self.p[a], self.p[b]);
        let mut r = self.right[a];
        let ax = da.cross(db);
        let (sn, cs) = (norm(ax), da.dot(db));
        if sn > 1e-9 {
            let ax = V3::new(ax.x / sn, ax.y / sn, ax.z / sn);
            r = r * cs + ax.cross(r) * sn + ax * (ax.dot(r) * (1.0 - cs));
        }
        r.dot(self.right[b]).clamp(-1.0, 1.0).acos().to_degrees()
    }

    /// Degrees a walk a -> b -> c turns at b.
    pub fn turn(&self, a: usize, b: usize, c: usize) -> f64 {
        let (u, v) = (self.p[b] - self.p[a], self.p[c] - self.p[b]);
        (u.dot(v) / (norm(u) * norm(v) + 1e-12)).clamp(-1.0, 1.0).acos().to_degrees()
    }

    pub fn up(&self, i: usize) -> f64 {
        up_deg(self.p[i])
    }

    pub fn az(&self, i: usize) -> f64 {
        az_deg(self.p[i])
    }

    /// WEAVE_LEVEL: a clip keeps its height or only climbs (always true when off).
    pub fn level_ok(&self, path: &[usize]) -> bool {
        let Some((e, a)) = self.cfg.choose.level else { return true };
        let up: Vec<f64> = path.iter().map(|&n| self.up(n)).collect();
        let (lo, hi) = up.iter().fold((f64::MAX, f64::MIN), |(l, h), &x| (l.min(x), h.max(x)));
        if hi - lo <= e {
            return true;
        }
        let az: Vec<f64> = path.iter().map(|&n| self.az(n)).collect();
        for i in 0..path.len() {
            for j in 0..i {
                if (pymod(az[i] - az[j] + 180.0, 360.0) - 180.0).abs() * up[i].abs().max(up[j].abs()).to_radians().cos() > a {
                    return false;
                }
            }
        }
        true
    }

    /// The way a clip along `path` goes at each of its views: the unit tangent on the sphere.
    pub fn tangents(&self, path: &[usize]) -> Vec<V3> {
        let k = path.len();
        (0..k)
            .map(|i| {
                let x = self.p[path[i]];
                let t = self.p[path[(i + 1).min(k - 1)]] - self.p[path[i.saturating_sub(1)]];
                let t = t - x * t.dot(x);
                let s = norm(t) + 1e-12;
                V3::new(t.x / s, t.y / s, t.z / s)
            })
            .collect()
    }

    /// WEAVE_CROSS_ANGLE: None where a cross-linking clip along `path` runs less than the angle across the maker of
    /// any of its views, else a score to add (0 square, -1 at 60 degrees); 0 when off.
    pub fn squarely(&self, path: &[usize], h: &History) -> Option<f64> {
        let ca = self.cfg.choose.cross_angle;
        if ca == 0.0 {
            return Some(0.0);
        }
        let mut a = Vec::new();
        for (&n, t) in path.iter().zip(self.tangents(path)) {
            if let Some(m) = h.maker.get(self.name(n)) {
                a.push(t.dot(*m).abs().min(1.0).acos().to_degrees());
            }
        }
        if !a.is_empty() && a.iter().copied().fold(f64::MAX, f64::min) < ca {
            return None;
        }
        let mean = if a.is_empty() { 90.0 } else { np_mean(&a) };
        Some(-(90.0 - mean) / 30.0)
    }

    /// Go on from `path` (at least two) to `length` views, never turning more than allowed, keeping level, taking at
    /// each step the neighbour `want` likes best (lower is better; None: not allowed).
    pub fn walk(&self, mut path: Vec<usize>, length: usize, want: &dyn Fn(usize, usize) -> Option<f64>) -> Vec<usize> {
        let tm = self.cfg.shell.turn_max;
        while path.len() < length {
            let (prev, last) = (path[path.len() - 2], path[path.len() - 1]);
            let mut best: Option<(f64, usize)> = None;
            for &c in &self.nb[last] {
                if path.contains(&c) {
                    continue;
                }
                let t = self.turn(prev, last, c);
                if t > tm {
                    continue;
                }
                path.push(c);
                let lv = self.level_ok(&path);
                path.pop();
                if !lv {
                    continue;
                }
                let Some(w) = want(last, c) else { continue };
                let s = t / tm + w;
                if best.is_none_or(|b| s < b.0) {
                    best = Some((s, c));
                }
            }
            match best {
                Some((_, c)) => path.push(c),
                None => break,
            }
        }
        path
    }

    /// The finished clips in the order they were made (car_weave `history`).
    pub fn history(&self) -> History {
        let mut h = History::default();
        h.depth.insert("hero".into(), 0);
        let mut order: Vec<usize> = (0..self.o.clips.len()).filter(|&i| !self.o.clips[i].trial()).collect();
        order.sort_by(|&a, &b| self.o.clips[a].done.unwrap_or(9e18).total_cmp(&self.o.clips[b].done.unwrap_or(9e18)));
        for ci in order {
            let c = &self.o.clips[ci];
            let ids: Vec<String> = c.frames.iter().filter(|f| f.0 != "hero").map(|f| f.0.clone()).collect();
            if c.done.is_none() {
                h.now = Some(c.name.clone());
                continue;
            }
            let cross = c.cross();
            h.done.push((c.name.clone(), ids.clone()));
            let g = 1 + c.frames.iter().filter(|f| f.1).map(|f| h.depth_or(&f.0, 0)).min().unwrap_or(0);
            let plain: Vec<Option<usize>> = c.frames.iter().map(|f| self.idx(f.0.trim_start_matches('~'))).collect();
            if plain.iter().all(|x| x.is_some()) {
                let path: Vec<usize> = plain.into_iter().flatten().collect();
                for (f, t) in c.frames.iter().zip(self.tangents(&path)) {
                    if !f.1 {
                        h.maker.insert(f.0.clone(), t);
                    }
                }
            }
            for f in &c.frames {
                if !f.1 {
                    let d = if cross { h.depth_or(&f.0, 99).min(g) } else { g };
                    h.depth.insert(f.0.clone(), d);
                    if cross {
                        *h.redone.entry(f.0.clone()).or_insert(0) += 1;
                    }
                }
            }
            for e in ids.windows(2) {
                let k = if e[0] <= e[1] { (e[0].clone(), e[1].clone()) } else { (e[1].clone(), e[0].clone()) };
                let w = h.walked.entry(k).or_insert(0);
                *w = (*w).max(if cross { 3 } else { 2 });
            }
        }
        h
    }

    /// The made views, sorted by name.
    pub fn made_sorted(&self) -> Vec<usize> {
        self.names.iter().copied().filter(|&i| self.made(i)).collect()
    }
}
