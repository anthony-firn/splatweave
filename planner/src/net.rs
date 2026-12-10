//! The network of views: cameras over a whole sphere round the object, links between neighbours, smooth walks.
//!
//! Angles that depend on how dense the views are (holes, clearances, "one place") are kept as multiples of the
//! plan's usual spacing, `step`: the median angle from a view to its nearest neighbour. The constants below are the
//! reference run's degrees divided by its step (560 views: 12.66 degrees of link at 1.45 steps, so a step of 8.73 degrees).

use crate::geom::{angle, bend, fibonacci, nelder_mead2, Grid, V3};

/// A link reaches this many times the usual spacing by default (12.66 degrees at 560 views).
pub const LINK_FACTOR: f64 = 1.45;
/// A view keeps at most this many links of its own.
pub const MAX_LINKS: usize = 8;
/// A place this far from every view is a hole and gets a node (6.6 degrees at 560 views).
pub const GAP: f64 = 6.6 / STEP_560;
/// A node at a crossing of two links needs this much room round it (3.5 degrees).
pub const CLEAR: f64 = 3.5 / STEP_560;
/// Two views nearer than this are one place: no clip walks the link between them (2 degrees).
pub const SAME: f64 = 2.0 / STEP_560;
/// Extra reach when counting settled views round a hole (2 degrees), and the margin below GAP a new node may sit
/// from its nearest view (1.5 degrees).
pub const NEAR_EXTRA: f64 = 2.0 / STEP_560;
pub const GAP_MARGIN: f64 = 1.5 / STEP_560;
/// Links whose middles are within this of each other are checked for crossing (13 degrees).
pub const CROSS_REACH: f64 = 13.0 / STEP_560;
const STEP_560: f64 = 12.66 / 1.45;

/// The views as planned: `n` directions laid out by the golden angle over the whole sphere, then pushed apart
/// `push` times until they sit evenly (200 in the reference run; 0 keeps the plain sunflower).
pub fn plan(n: usize, push: usize) -> Vec<V3> {
    let mut p = fibonacci(n);
    let mut f = vec![V3::default(); n];
    for _ in 0..push {
        for v in f.iter_mut() {
            *v = V3::default();
        }
        for i in 0..n {
            for j in i + 1..n {
                let d = p[i] - p[j];
                let r2 = d.dot(d);
                let w = 1.0 / (r2 * r2);
                f[i] = f[i] + d * w;
                f[j] = f[j] - d * w;
            }
        }
        let mut most = 0.0f64;
        for i in 0..n {
            f[i] = f[i].tangent(p[i]);
            most = most.max(f[i].norm());
        }
        let s = 0.0075 / (most + 1e-12);
        for i in 0..n {
            p[i] = (p[i] + f[i] * s).unit();
        }
    }
    p
}

/// For every point, the angle (radians) to its nearest other point.
pub fn nearest(p: &[V3]) -> Vec<f64> {
    let mut best = vec![f64::MAX; p.len()];
    for i in 0..p.len() {
        for j in i + 1..p.len() {
            let a = angle(p[i], p[j]);
            best[i] = best[i].min(a);
            best[j] = best[j].min(a);
        }
    }
    best
}

/// The picture's "right" for a camera looking at the middle from direction d with the world's up (the picture's up is
/// the world's up, as in most footage of an object). Undefined straight above and below; any horizontal direction there.
pub fn right(d: V3) -> V3 {
    let r = V3::new(d.z, 0.0, -d.x);
    if r.norm() < 1e-9 {
        V3::new(1.0, 0.0, 0.0)
    } else {
        r.unit()
    }
}

/// How far the picture turns about its own middle from a camera at a to one at b, degrees: a's "right" carried the
/// shortest way round the sphere to b, against b's own. Small almost everywhere; large near the poles, where
/// neighbouring cameras are turned against each other.
pub fn roll(a: V3, b: V3) -> f64 {
    let mut r = right(a);
    let ax = a.cross(b);
    let (sn, cs) = (ax.norm(), a.dot(b));
    if sn > 1e-9 {
        let ax = ax * (1.0 / sn);
        r = r * cs + ax.cross(r) * sn + ax * (ax.dot(r) * (1.0 - cs));
    }
    angle(r.unit(), right(b)).to_degrees()
}

/// How many separate paths can pass through x: pairs of its neighbours nearly opposite each other (a bend of at most
/// `turn_max` degrees), no neighbour counted twice. A node on fewer than two is never checked against a second clip.
pub fn ways(x: V3, around: &[V3], turn_max: f64) -> usize {
    let mut pairs = Vec::new();
    for i in 0..around.len() {
        for j in i + 1..around.len() {
            pairs.push((bend(x - around[i], around[j] - x), i, j));
        }
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut used = vec![false; around.len()];
    let mut n = 0;
    for (b, i, j) in pairs {
        if b <= turn_max && !used[i] && !used[j] {
            used[i] = true;
            used[j] = true;
            n += 1;
        }
    }
    n
}

pub struct Net {
    /// Where each node was planned (a node added later: where it was put, less what its neighbours had moved).
    pub p0: Vec<V3>,
    /// Where each node stands now: a made view where it was drawn, every other node carried along by its neighbours.
    pub p: Vec<V3>,
    off: Vec<V3>,
    /// Links, both ways.
    pub nb: Vec<Vec<usize>>,
    /// The links a clip may walk: not where the picture would roll too far, not between two views in one place.
    pub wnb: Vec<Vec<usize>>,
    pub added: Vec<bool>,
    pub n_plan: usize,
    /// Radians: the median angle from a planned view to its nearest neighbour.
    pub step: f64,
    /// Radians.
    pub link: f64,
    /// Degrees: the sharpest turn a walk may take from one step to the next.
    pub turn_max: f64,
    /// Degrees: the most the picture may turn about its middle from one view of a clip to the next.
    pub roll_max: f64,
}

impl Net {
    pub fn new(p: Vec<V3>, link_factor: f64, turn_max: f64, roll_max: f64) -> Net {
        let n = p.len();
        let step = crate::geom::median(&nearest(&p));
        let link = step * link_factor;
        let mut nb: Vec<Vec<usize>> = vec![Vec::new(); n];
        let grid = Grid::new(&p, link);
        let mut near = Vec::new();
        for k in 0..n {
            grid.near(p[k], link, &mut near);
            let mut c: Vec<(f64, usize)> = near.iter().filter(|&&j| j != k).map(|&j| (angle(p[k], p[j]), j)).filter(|&(a, _)| a < link).collect();
            c.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            for &(_, j) in c.iter().take(MAX_LINKS) {
                if !nb[k].contains(&j) {
                    nb[k].push(j);
                }
                if !nb[j].contains(&k) {
                    nb[j].push(k);
                }
            }
        }
        for l in nb.iter_mut() {
            l.sort_unstable();
        }
        let mut net = Net { p0: p.clone(), p, off: vec![V3::default(); n], nb, wnb: Vec::new(), added: vec![false; n], n_plan: n, step, link, turn_max, roll_max };
        net.refresh();
        net
    }

    pub fn len(&self) -> usize {
        self.p.len()
    }

    pub fn is_empty(&self) -> bool {
        self.p.is_empty()
    }

    pub fn walkable(&self, a: usize, b: usize) -> bool {
        roll(self.p[a], self.p[b]) <= self.roll_max && angle(self.p[a], self.p[b]) > SAME * self.step
    }

    /// Which links may be walked, from where the nodes stand now.
    pub fn refresh(&mut self) {
        // (roll is the same both ways: each link is measured once)
        let mut wnb: Vec<Vec<usize>> = vec![Vec::new(); self.len()];
        for a in 0..self.len() {
            for &b in &self.nb[a] {
                if a < b && self.walkable(a, b) {
                    wnb[a].push(b);
                    wnb[b].push(a);
                }
            }
        }
        for l in wnb.iter_mut() {
            l.sort_unstable();
        }
        self.wnb = wnb;
    }

    /// Every link once, (lower, higher).
    pub fn edges(&self) -> Vec<(usize, usize)> {
        let mut e = Vec::new();
        for a in 0..self.len() {
            for &b in &self.nb[a] {
                if a < b {
                    e.push((a, b));
                }
            }
        }
        e
    }

    /// Degrees: how sharply a walk a -> b -> c turns at b.
    pub fn turn(&self, a: usize, b: usize, c: usize) -> f64 {
        bend(self.p[b] - self.p[a], self.p[c] - self.p[b])
    }

    /// Go on from `path` (at least two nodes) to `length` nodes, one walkable link at a time, never turning by more than
    /// `turn_max`, taking at each step the neighbour that `want` likes best (lower is better; None: not allowed).
    pub fn walk(&self, mut path: Vec<usize>, length: usize, want: &dyn Fn(usize, usize) -> Option<f64>) -> Vec<usize> {
        while path.len() < length && path.len() >= 2 {
            let (prev, last) = (path[path.len() - 2], path[path.len() - 1]);
            let mut best: Option<(f64, usize)> = None;
            for &c in &self.wnb[last] {
                if path.contains(&c) {
                    continue;
                }
                let t = self.turn(prev, last, c);
                if t > self.turn_max {
                    continue;
                }
                let Some(w) = want(last, c) else { continue };
                let s = t / self.turn_max + w;
                if best.is_none_or(|(b, _)| s < b) {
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

    /// The shell follows the views: a made view stands where it was drawn; every other node is carried along with its
    /// neighbours (0.8 of their mean offset), so the views still to be made keep their spacing to those that exist.
    pub fn carry(&mut self, made: &[bool], drawn: &[V3], sweeps: usize) {
        let n = self.len();
        for i in 0..n {
            if made[i] {
                self.off[i] = drawn[i] - self.p0[i];
            }
        }
        for _ in 0..sweeps {
            for i in 0..n {
                if made[i] || self.nb[i].is_empty() {
                    continue;
                }
                let mut s = V3::default();
                for &m in &self.nb[i] {
                    s = s + self.off[m];
                }
                self.off[i] = s * (0.8 / self.nb[i].len() as f64);
            }
        }
        for i in 0..n {
            self.p[i] = if made[i] { drawn[i] } else { (self.p0[i] + self.off[i]).unit() };
        }
    }

    pub fn unlink(&mut self, a: usize, b: usize) {
        self.nb[a].retain(|&x| x != b);
        self.nb[b].retain(|&x| x != a);
    }

    /// A new node at x (as the shell stands now), linked to `links`. It is planned where, carried along with its
    /// neighbours, it stands at x.
    pub fn add_node(&mut self, x: V3, links: &[usize]) -> usize {
        let mut off = V3::default();
        for &m in links {
            off = off + self.off[m];
        }
        let off = off * (0.8 / links.len().max(1) as f64);
        let p0 = (x - off).unit();
        let k = self.len();
        self.p0.push(p0);
        self.p.push(x);
        self.off.push(x - p0);
        self.nb.push(links.to_vec());
        self.added.push(true);
        for &m in links {
            if !self.nb[m].contains(&k) {
                self.nb[m].push(k);
            }
        }
        k
    }

    fn grid(&self, reach: f64) -> Grid {
        Grid::new(&self.p, reach)
    }

    fn nearest_to(&self, grid: &Grid, x: V3, reach: f64, scratch: &mut Vec<usize>) -> f64 {
        grid.near(x, reach, scratch);
        scratch.iter().map(|&j| angle(x, self.p[j])).fold(reach, f64::min)
    }

    /// Holes get a node. Where views stand apart and leave a place more than GAP from every node among views that are
    /// settled (`ok`: made), a node is put there so that the links through it run on as straight as can be: for each
    /// neighbour another nearly opposite it, each link carrying on into one of that neighbour's own, and nothing
    /// nearer than a normal step. Never a node that only one path could pass: it would never be cross-checked.
    /// `samples`: the places to look at. Returns (nodes added, holes refused because only one way runs through).
    pub fn fill(&mut self, ok: &[bool], samples: &[V3], limit: usize) -> (Vec<usize>, usize) {
        let gap = GAP * self.step;
        let reach = gap * 1.6;
        let mut grid = self.grid(reach.max(self.link));
        let mut scratch = Vec::new();
        let mut far: Vec<f64> = samples.iter().map(|&s| self.nearest_to(&grid, s, reach, &mut scratch)).collect();
        let mut skip = vec![false; samples.len()];
        let (mut added, mut refused) = (Vec::new(), 0);
        let link_deg = self.link.to_degrees();
        let gap_deg = gap.to_degrees();
        while added.len() < limit {
            let Some(k) = (0..samples.len()).filter(|&k| !skip[k]).max_by(|&a, &b| far[a].total_cmp(&far[b]).then(b.cmp(&a))) else { break };
            if far[k] < gap {
                break;
            }
            let c = samples[k];
            for j in 0..samples.len() {
                if angle(samples[j], c) < gap {
                    skip[j] = true;
                }
            }
            grid.near(c, self.link + NEAR_EXTRA * self.step, &mut scratch);
            let settled = scratch.iter().filter(|&&j| ok.get(j).copied().unwrap_or(false) && angle(self.p[j], c) < self.link + NEAR_EXTRA * self.step).count();
            if settled < 3 {
                continue; // not settled here yet: views still to be made move with their neighbours
            }
            let e1 = c.cross(if c.y.abs() < 0.9 { V3::new(0.0, 1.0, 0.0) } else { V3::new(1.0, 0.0, 0.0) }).unit();
            let e2 = c.cross(e1);
            let at = |u: [f64; 2]| (c + e1 * u[0] + e2 * u[1]).unit();
            let neighbours = |x: V3, scratch: &mut Vec<usize>| -> Vec<(f64, usize)> {
                grid.near(x, self.link * 1.3, scratch);
                let mut d: Vec<(f64, usize)> = scratch.iter().map(|&j| (angle(x, self.p[j]).to_degrees(), j)).collect();
                d.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                d
            };
            let mut cost = |u: [f64; 2]| -> f64 {
                let x = at(u);
                let d = neighbours(x, &mut Vec::new());
                let nb: Vec<usize> = d.iter().filter(|q| q.0 < link_deg).take(MAX_LINKS).map(|q| q.1).collect();
                if nb.len() < 3 {
                    return 1e3;
                }
                let mut through = 0.0;
                for &a in &nb {
                    through += nb.iter().filter(|&&b| b != a).map(|&b| bend(x - self.p[a], self.p[b] - x)).fold(f64::MAX, f64::min);
                }
                let mut onward = 0.0;
                for &a in &nb {
                    onward += self.nb[a].iter().map(|&m| bend(self.p[a] - x, self.p[m] - self.p[a])).fold(90f64, f64::min);
                }
                let crowd: f64 = d.iter().map(|q| (gap_deg - q.0).max(0.0).powi(2)).sum();
                let dn: Vec<f64> = d.iter().filter(|q| q.0 < link_deg).take(MAX_LINKS).map(|q| q.0).collect();
                let mean = dn.iter().sum::<f64>() / dn.len() as f64;
                let sd = (dn.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / dn.len() as f64).sqrt();
                through / nb.len() as f64 + onward / nb.len() as f64 + 4.0 * crowd + 2.0 * sd
            };
            let (u, _) = nelder_mead2(&mut cost, [0.0, 0.0], 0.03, 300, 1e-4);
            let x = at(u);
            let d = neighbours(x, &mut scratch);
            let nb: Vec<usize> = d.iter().filter(|q| q.0 < link_deg).take(MAX_LINKS).map(|q| q.1).collect();
            let nearest = d.first().map(|q| q.0.to_radians()).unwrap_or(f64::MAX);
            if nb.len() < 3 || nearest < gap - GAP_MARGIN * self.step {
                continue;
            }
            let around: Vec<V3> = nb.iter().map(|&m| self.p[m]).collect();
            if ways(x, &around, self.turn_max) < 2 {
                refused += 1; // a node only one path could pass: never cross-checked, so never added
                continue;
            }
            let k = self.add_node(x, &nb);
            added.push(k);
            grid = self.grid(reach.max(self.link));
            for j in 0..samples.len() {
                far[j] = far[j].min(angle(samples[j], x));
            }
        }
        (added, refused)
    }

    /// Link pairs that cross or nearly cross: the only ones `cross` has to look at closely.
    pub fn crossing_candidates(&self) -> Vec<(usize, usize, usize, usize)> {
        let e = self.edges();
        self.crossings_of(&e)
    }

    /// Candidate crossings between the links `of` and every link.
    pub fn crossings_of(&self, of: &[(usize, usize)]) -> Vec<(usize, usize, usize, usize)> {
        let e = self.edges();
        let mids: Vec<V3> = e.iter().map(|&(a, b)| (self.p[a] + self.p[b]).unit()).collect();
        let reach = CROSS_REACH * self.step;
        let grid = Grid::new(&mids, reach);
        let mut scratch = Vec::new();
        let mut out = Vec::new();
        for &(a, b) in of {
            let m = (self.p[a] + self.p[b]).unit();
            grid.near(m, reach, &mut scratch);
            for &j in &scratch {
                let (c, d) = e[j];
                if (c, d) <= (a.min(b), a.max(b)) && of.len() > 1 && of.contains(&(c, d)) {
                    continue; // (each pair once when both links are asked about)
                }
                if a == c || a == d || b == c || b == d || angle(m, mids[j]) > reach {
                    continue;
                }
                if self.crossing(a, b, c, d, 1.3).is_some() {
                    out.push((a.min(b), a.max(b), c, d));
                }
            }
        }
        out
    }

    /// Where the great-circle arcs a-b and c-d cross, if they do within `slack` times their half-lengths.
    pub fn crossing(&self, a: usize, b: usize, c: usize, d: usize, slack: f64) -> Option<V3> {
        let (pa, pb, pc, pd) = (self.p[a], self.p[b], self.p[c], self.p[d]);
        let (n1, n2) = (pa.cross(pb), pc.cross(pd));
        let x = n1.cross(n2);
        if x.norm() < 1e-12 {
            return None;
        }
        let m1 = (pa + pb).unit();
        let x = if x.dot(m1) > 0.0 { x.unit() } else { -x.unit() };
        let m2 = (pc + pd).unit();
        let inside = angle(m1, x) < 0.5 * angle(pa, pb) * slack && angle(m2, x) < 0.5 * angle(pc, pd) * slack;
        inside.then_some(x)
    }

    /// Crossings get a node. Where two links cross, a frame made there is also on another clip's way: it has its
    /// cross reference, so it is a view to keep rather than an in-between to throw away. Only where three of the four
    /// ends are settled (made, or added), and only with CLEAR of room. A link that runs straight through an added node
    /// is first cut in two there.
    /// `from`: added nodes from this index on have not been checked for links running through them.
    pub fn cross(&mut self, settled: &[bool], candidates: &mut Vec<(usize, usize, usize, usize)>, from: usize, limit: usize) -> (Vec<usize>, bool) {
        let mut changed = false;
        let on_line = 0.3f64.to_radians();
        for n in from.max(self.n_plan)..self.len() {
            let links = self.nb[n].clone();
            for &a in &links {
                for &b in &links {
                    if a < b && self.nb[a].contains(&b) && angle(self.p[a], self.p[n]) + angle(self.p[n], self.p[b]) - angle(self.p[a], self.p[b]) < on_line {
                        self.unlink(a, b);
                        changed = true;
                    }
                }
            }
        }
        let is_settled = |k: usize| settled.get(k).copied().unwrap_or(false);
        let mut added = Vec::new();
        while added.len() < limit {
            let grid = self.grid(CLEAR * self.step * 1.5);
            let mut scratch = Vec::new();
            let mut found: Option<(f64, V3, (usize, usize), (usize, usize))> = None;
            for &(a, b, c, d) in candidates.iter() {
                if !(self.nb[a].contains(&b) && self.nb[c].contains(&d)) {
                    continue;
                }
                let s = [a, b, c, d].iter().filter(|&&k| is_settled(k) || self.added[k]).count();
                if s < 3 {
                    continue;
                }
                let Some(x) = self.crossing(a, b, c, d, 1.0) else { continue };
                let clear = self.nearest_to(&grid, x, CLEAR * self.step * 1.5, &mut scratch);
                if clear >= CLEAR * self.step && found.as_ref().is_none_or(|f| clear > f.0) {
                    found = Some((clear, x, (a, b), (c, d)));
                }
            }
            let Some((_, x, e1, e2)) = found else { break };
            self.unlink(e1.0, e1.1);
            self.unlink(e2.0, e2.1);
            let k = self.add_node(x, &[e1.0, e1.1, e2.0, e2.1]);
            added.push(k);
            changed = true;
            candidates.retain(|&(a, b, c, d)| self.nb[a].contains(&b) && self.nb[c].contains(&d));
            let fresh: Vec<(usize, usize)> = self.nb[k].iter().map(|&m| (m.min(k), m.max(k))).collect();
            candidates.extend(self.crossings_of(&fresh));
        }
        (added, changed)
    }
}
