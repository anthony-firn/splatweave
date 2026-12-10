//! The lattice and how it changes after a clip (car_weave `plan`, `Net.snap`, `level_ring`, `level_grid`, `voids`,
//! `relax`, `spread`, `relink`, `fill`, `cross`, `backfill`). Every number comes from `Config`; the log entries are
//! kept in `Orbit::snaps` as car_weave keeps them in snaps.json. Files are not touched here: `snap` says which
//! pictures move or go (`Snapped`) and the caller's store moves them.

use super::frame::{self, Lens, Pose};
use super::orbit::{Orbit, Pic, View};
use super::{deg, np_mean, np_median, pymod, pyround, unit, Net, V3};
use crate::json::Json;
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;

/// Python's round() to a whole number (halves to even).
pub fn round_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 && r % 2.0 != 0.0 {
        r - x.signum()
    } else {
        r
    }
}

/// n directions over the sphere: the golden angle round, even steps in height (the plan's and the void search's).
pub fn sunflower(n: usize) -> Vec<V3> {
    (0..n)
        .map(|i| {
            let y = -1.0 + 2.0 * (i as f64 + 0.5) / n as f64;
            let a = i as f64 * PI * (3.0 - 5f64.sqrt());
            let r = (1.0 - y * y).sqrt();
            V3::new(r * a.sin(), y, r * a.cos())
        })
        .collect()
}

/// The seeds push each other apart (`w`: how freely each moves, 0 to 1), `rounds` times.
pub fn push(p: &mut [V3], w: &[f64], rounds: usize) {
    let n = p.len();
    if !w.iter().any(|&x| x > 0.0) {
        return;
    }
    let mut f = vec![V3::default(); n];
    for _ in 0..rounds {
        let mut big = 0f64;
        for i in 0..n {
            let mut s = V3::default();
            if w[i] > 0.0 {
                for j in 0..n {
                    if j != i {
                        let d = p[i] - p[j];
                        let r2 = d.dot(d);
                        s = s + d * (1.0 / (r2 * r2));
                    }
                }
                s = (s - p[i] * s.dot(p[i])) * w[i];
            }
            big = big.max(s.norm());
            f[i] = s;
        }
        for i in 0..n {
            p[i] = unit(p[i] + f[i] * (0.25 / (big + 1e-12) * 0.03));
        }
    }
}

/// The nearest-angle neighbours of each direction: the k nearest within `link` degrees.
fn nearest_within(p: &[V3], i: usize, link: f64, k: usize) -> Vec<usize> {
    let mut a: Vec<(f64, usize)> = (0..p.len()).filter(|&j| j != i).map(|j| (deg(p[i], p[j]), j)).collect();
    a.sort_by(|x, y| x.0.total_cmp(&y.0));
    a.into_iter().filter(|x| x.0 < link).take(k).map(|x| x.1).collect()
}

/// A new lattice (car_weave `plan`, no shape): n directions from the sunflower pushed apart, each linked to its 8
/// nearest within 1.45 times the middle step, every camera's lens drawing the object as large as the root picture.
/// The root ('hero') is the given picture's camera. -> the orbit, and the measured link (degrees).
pub fn plan(cfg: &super::Config, n: usize, push_rounds: usize, hero_pose: Pose, hero_k: Lens, target_y: f64) -> (Orbit, f64) {
    let mut p = sunflower(n);
    push(&mut p, &vec![1.0; n], push_rounds);
    let near: Vec<f64> = (0..n).map(|i| (0..n).filter(|&j| j != i).map(|j| deg(p[i], p[j])).fold(f64::MAX, f64::min)).collect();
    let link = np_median(&near) * 1.45;
    let target = V3::new(0.0, target_y, 0.0);
    let lens = frame::lens_per_m(&hero_pose, &hero_k, target_y);
    let r5 = |v: V3| V3::new(pyround(v.x, 5), pyround(v.y, 5), pyround(v.z, 5));
    let mut views: Vec<View> = (0..n)
        .map(|k| {
            let (pose, kk) = frame::sphere_view(cfg, p[k], target, None, None, lens);
            View {
                name: format!("v{k:03}"),
                dir: r5(p[k]),
                nb: nearest_within(&p, k, link, 8),
                pose,
                k: kk,
                az: pyround(pymod(p[k].x.atan2(p[k].z).to_degrees(), 360.0), 2),
                el: pyround(p[k].y.asin().to_degrees(), 2),
                ring: false,
                grid: None,
                added: false,
            }
        })
        .collect();
    let hd = unit(frame::position(&hero_pose) - target);
    views.push(View { name: "hero".into(), dir: r5(hd), nb: vec![], pose: hero_pose, k: hero_k, az: pyround(pymod(hd.x.atan2(hd.z).to_degrees(), 360.0), 2), el: pyround(hd.y.asin().to_degrees(), 2), ring: false, grid: None, added: false });
    let mut o = Orbit { views, target_y, nearest_median: Some(pyround(np_median(&near), 2)), ..Default::default() };
    let mm = |f: fn(f64, f64) -> f64, s: f64| pyround(near.iter().copied().fold(s, f), 2);
    o.lattice_extra = vec![
        ("link_deg".into(), Json::Float(pyround(link, 2))),
        ("nearest_deg".into(), Json::Obj(vec![("median".into(), Json::Float(pyround(np_median(&near), 2))), ("min".into(), Json::Float(mm(f64::min, f64::MAX))), ("max".into(), Json::Float(mm(f64::max, f64::MIN)))])),
    ];
    let m = o.views.len();
    o.grow_to(m);
    (o, link)
}

/// What `snap` did to the pictures: the store moves the files (pool/<from> to pool/<to>; a dropped one aside).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Snapped {
    pub moved: Vec<(String, String)>,
    pub dropped: Vec<String>,
    pub kept: Vec<String>,
    pub placed: Vec<String>,
}

fn ev(kv: Vec<(&str, Json)>) -> Json {
    Json::Obj(kv.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

impl Net {
    /// The lens per metre that draws the object as large as the root picture.
    pub fn lens(&self) -> f64 {
        let h = &self.o.views[self.hero];
        frame::lens_per_m(&h.pose, &h.k, self.o.target_y)
    }

    fn rename_in_clips(&mut self, from: &str, to: &str) {
        for c in &mut self.o.clips {
            for f in &mut c.frames {
                if f.0 == from {
                    f.0 = to.to_string();
                }
            }
        }
    }

    /// Node m planned where, carried along with its neighbours nb, it stands at x (car_weave `_place`).
    pub fn place(&mut self, m: usize, x: V3, nb: &[usize]) {
        let r = self.cfg.shell.radius;
        let (off, scale) = if nb.is_empty() {
            (V3::default(), r)
        } else {
            let offs: Vec<V3> = nb.iter().map(|&q| self.x[q] - self.o.views[q].dir * r).collect();
            (super::mean3(&offs) * self.cfg.shell.carry_share, np_mean(&nb.iter().map(|&q| self.x[q].norm()).collect::<Vec<_>>()))
        };
        let p0 = unit(x * scale - off);
        let target = V3::new(0.0, self.o.target_y, 0.0);
        let (pose, k) = frame::sphere_view(&self.cfg, p0, target, None, None, self.lens());
        let v = &mut self.o.views[m];
        v.pose = pose;
        v.k = k;
        v.az = pyround(pymod(p0.x.atan2(p0.z).to_degrees(), 360.0), 2);
        v.el = pyround(p0.y.asin().to_degrees(), 2);
        v.dir = V3::new(pyround(p0.x, 5), pyround(p0.y, 5), pyround(p0.z, 5));
        self.p[m] = unit(x);
    }

    /// A new node in direction x (as the shell stands now), linked both ways to nb (car_weave `_node`).
    pub fn add_node(&mut self, x: V3, nb: Vec<usize>) -> usize {
        let top = self.names.iter().filter_map(|&n| self.name(n).get(1..).and_then(|s| s.parse::<u32>().ok())).max().unwrap_or(0);
        let i = self.o.views.len();
        let h = &self.o.views[self.hero];
        self.o.views.push(View { name: format!("v{:03}", top + 1), dir: x, nb: Vec::new(), pose: h.pose, k: h.k, az: 0.0, el: 0.0, ring: false, grid: None, added: false });
        self.o.grow_to(i + 1);
        for v in [&mut self.p, &mut self.x, &mut self.right] {
            v.push(V3::default());
        }
        for v in [&mut self.fit, &mut self.ok, &mut self.doubt] {
            v.push(false);
        }
        self.nb.push(Vec::new());
        self.x[i] = x * self.cfg.shell.radius;
        self.place(i, x, &nb);
        self.o.views[i].nb = nb.clone();
        self.o.views[i].added = true;
        for m in nb {
            self.o.views[m].nb.push(i);
        }
        self.sort_names();
        self.links();
        i
    }

    /// The places farther than `least` degrees (config `relax_deg`) from every node and the root, largest first:
    /// (direction, radius in degrees); each suppresses the places inside its own cap.
    pub fn voids(&self, least: Option<f64>) -> Vec<(V3, f64)> {
        let s = sunflower(20000);
        let p: Vec<V3> = self.names.iter().map(|&n| self.p[n]).chain([self.p[self.hero]]).collect();
        let far: Vec<f64> = s.iter().map(|x| p.iter().map(|q| x.dot(*q)).fold(f64::MIN, f64::max).clamp(-1.0, 1.0).acos().to_degrees()).collect();
        let mut live = far.clone();
        let least = least.unwrap_or(self.cfg.relax_deg);
        let mut out = Vec::new();
        loop {
            let (k, &m) = live.iter().enumerate().fold((0, &f64::MIN), |b, x| if *x.1 > *b.1 { x } else { b });
            if m <= least {
                break;
            }
            out.push((s[k], far[k]));
            let c = far[k].to_radians().cos();
            for (j, l) in live.iter_mut().enumerate() {
                if s[j].dot(s[k]) > c {
                    *l = 0.0;
                }
            }
            live[k] = 0.0;
        }
        out
    }

    /// The plan's own spacing for the nodes of `free` (node: how freely it moves, 0 to 1); every other node and the
    /// root stand still. -> node: degrees moved.
    pub fn spread(&mut self, free: &BTreeMap<usize, f64>, rounds: usize) -> BTreeMap<usize, f64> {
        let order: Vec<usize> = (0..self.o.views.len()).filter(|&i| i != self.hero).collect();
        let mut p: Vec<V3> = order.iter().map(|&m| self.p[m]).chain([self.p[self.hero]]).collect();
        let w: Vec<f64> = order.iter().map(|m| free.get(m).copied().unwrap_or(0.0)).chain([0.0]).collect();
        let p0 = p.clone();
        push(&mut p, &w, rounds);
        let mut out = BTreeMap::new();
        for (k, &m) in order.iter().enumerate() {
            if w[k] > 0.0 {
                let nb = self.o.views[m].nb.clone();
                self.place(m, p[k], &nb);
                out.insert(m, deg(p[k], p0[k]));
            }
        }
        out
    }

    /// The links of `nodes` and of every node within two links of them made again by the plan's rule (the 8 nearest
    /// within the link), by where they stand now.
    pub fn relink(&mut self, nodes: &BTreeSet<usize>) {
        self.sort_names();
        self.deform();
        let link = self.cfg.shell.link;
        let order: Vec<usize> = (0..self.o.views.len()).filter(|&i| i != self.hero).collect();
        let c2 = (2.0 * link).to_radians().cos();
        let near: BTreeSet<usize> = nodes.iter().flat_map(|&m| order.iter().map(move |&q| (m, q))).filter(|&(m, q)| self.p[q].dot(self.p[m]) > c2).map(|x| x.1).collect();
        let p: Vec<V3> = order.iter().map(|&m| self.p[m]).collect();
        let mut mine: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for &m in &near {
            let k = order.iter().position(|&q| q == m).unwrap();
            mine.insert(m, nearest_within(&p, k, link, 8).into_iter().map(|j| order[j]).collect());
        }
        // a link either end chose is a link both ways (each node's 8 nearest is not symmetric: where more than 8 are
        // in reach a node can list one that does not list it; c5's cross crashed on three such, Dec 8)
        for &m in &near {
            let back: Vec<usize> = near.iter().copied().filter(|q| mine[q].contains(&m) && !mine[&m].contains(q)).collect();
            self.o.views[m].nb = mine[&m].iter().copied().chain(back).collect();
        }
        for &m in &order {
            if near.contains(&m) {
                continue;
            }
            let nb = self.o.views[m].nb.clone();
            let mut new: Vec<usize> = nb.iter().copied().filter(|q| !near.contains(q) || self.o.views[*q].nb.contains(&m)).collect();
            new.extend(near.iter().copied().filter(|q| self.o.views[*q].nb.contains(&m) && !nb.contains(q)));
            self.o.views[m].nb = new;
        }
        self.links();
    }

    /// How many separate paths can pass through x: pairs of neighbours nearly opposite (a bend of at most turn_max),
    /// none counted twice.
    pub fn ways(&self, x: V3, around: &[V3]) -> usize {
        let bend = |a: V3, b: V3| {
            let (u, v) = (x - a, b - x);
            (u.dot(v) / (u.norm() * v.norm() + 1e-12)).clamp(-1.0, 1.0).acos().to_degrees()
        };
        let mut pairs: Vec<(f64, usize, usize)> = Vec::new();
        for i in 0..around.len() {
            for j in i + 1..around.len() {
                pairs.push((bend(around[i], around[j]), i, j));
            }
        }
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        let mut used = BTreeSet::new();
        let mut n = 0;
        for (b, i, j) in pairs {
            if b <= self.cfg.shell.turn_max && !used.contains(&i) && !used.contains(&j) {
                used.insert(i);
                used.insert(j);
                n += 1;
            }
        }
        n
    }

    fn height(&self, m: usize) -> f64 {
        self.p[m].y.clamp(-1.0, 1.0).asin()
    }

    fn azi(&self, m: usize) -> f64 {
        self.p[m].x.atan2(self.p[m].z)
    }

    fn nearest_nodes(&self, x: V3, k: usize) -> Vec<usize> {
        let mut a: Vec<(f64, usize)> = self.names.iter().map(|&q| (deg(self.p[q], x), q)).filter(|e| e.0 < self.cfg.shell.link).collect();
        a.sort_by(|x, y| x.0.total_cmp(&y.0));
        a.into_iter().take(k).map(|e| e.1).collect()
    }

    /// Spacing weights round a set of fixed directions: fully free within two links, less and less out to `reach`.
    fn round_about(&self, fixed: &[V3], skip: &dyn Fn(usize) -> bool, reach: f64, fade: f64) -> BTreeMap<usize, f64> {
        let link = self.cfg.shell.link;
        self.names
            .iter()
            .copied()
            .filter(|&m| !self.made(m) && !skip(m))
            .filter_map(|m| {
                let d = fixed.iter().map(|q| q.dot(self.p[m])).fold(f64::MIN, f64::max).clamp(-1.0, 1.0).acos().to_degrees();
                (d < reach * link).then(|| (m, 1f64.min((reach * link - d) / (fade * link))))
            })
            .collect()
    }

    /// A row of nodes all round at the root picture's height, a normal step apart, for the ring (config
    /// `choose.level`): the root and every made view within level/2 of the height stand where they are, each stretch
    /// between two of them cut into equal steps; on each place the nearest node not made within half a step moves
    /// there, else a node is added. The nodes round the row are spaced again and linked again. Done once.
    pub fn level_ring(&mut self, now: &str) -> Vec<Json> {
        let Some((band, _)) = self.cfg.choose.level else { return vec![] };
        if self.o.views.iter().any(|v| v.ring) {
            return vec![];
        }
        let step = self.o.nearest_median.unwrap_or(self.cfg.shell.link / 1.45);
        let n = 8f64.max(round_even(360.0 / step));
        let half = 180.0 / n;
        let h = self.p[self.hero];
        let (up, az0) = (h.y.clamp(-1.0, 1.0).asin(), h.x.atan2(h.z));
        let mut touched: BTreeSet<usize> = self.names.iter().copied().filter(|&m| self.made(m) && (self.height(m) - up).to_degrees().abs() <= band / 2.0).collect();
        let tau = 2.0 * PI;
        let mut held: Vec<f64> = std::iter::once(az0).chain(touched.iter().map(|&m| self.azi(m))).collect();
        held.sort_by(|a, b| pymod(a - az0, tau).total_cmp(&pymod(b - az0, tau)));
        let mut places = Vec::new();
        for i in 0..held.len() {
            let (a, b) = (held[i], held[(i + 1) % held.len()]);
            let gap = match pymod(b - a, tau) {
                g if g == 0.0 => tau,
                g => g,
            };
            let k = 1f64.max(round_even(gap.to_degrees() / (360.0 / n))) as usize;
            places.extend((1..k).map(|j| a + gap * j as f64 / k as f64));
        }
        for &m in &touched {
            self.o.views[m].ring = true;
        }
        let mut done = Vec::new();
        for a in places {
            let x = V3::new(up.cos() * a.sin(), up.sin(), up.cos() * a.cos());
            let free: Vec<(f64, usize)> = self.names.iter().copied().filter(|&m| !self.o.views[m].ring && !self.made(m)).map(|m| (deg(self.p[m], x), m)).filter(|e| e.0 <= half).collect();
            let m = if let Some(&(d, m)) = free.iter().fold(None, |b: Option<&(f64, usize)>, e| if b.is_none_or(|b| e.0 < b.0) { Some(e) } else { b }) {
                let nb = self.o.views[m].nb.clone();
                self.place(m, x, &nb);
                done.push(ev(vec![("moved", Json::Str(self.name(m).into())), ("deg", Json::Float(pyround(d, 1))), ("at", Json::Str(now.into()))]));
                m
            } else {
                let nb = self.nearest_nodes(x, 8);
                let m = self.add_node(x, nb);
                done.push(ev(vec![("added", Json::Str(self.name(m).into())), ("ring", Json::Bool(true)), ("at", Json::Str(now.into()))]));
                m
            };
            self.o.views[m].ring = true;
            touched.insert(m);
        }
        let row: Vec<V3> = touched.iter().map(|&m| self.p[m]).collect();
        let free = self.round_about(&row, &|m| touched.contains(&m), 4.0, 2.0);
        let moved: Vec<f64> = self.spread(&free, 400).into_values().filter(|&d| d > 0.5).collect();
        done.push(ev(vec![("spread", Json::Int(moved.len() as i64)), ("max_deg", Json::Float(pyround(moved.iter().copied().fold(0.0, f64::max), 1))), ("at", Json::Str(now.into()))]));
        let all: BTreeSet<usize> = touched.iter().copied().chain(free.keys().copied()).collect();
        self.relink(&all);
        self.o.snaps.extend(done.iter().cloned());
        done
    }

    /// Rows above and below the ring's row at the ring nodes' own azimuths, a normal step apart (config
    /// `choose.arms`: up, down), done once after level_ring; inside the band a cell keeps one diagonal. Nodes are
    /// marked grid (row, column): row 0 the ring's, column 0 the root's.
    pub fn level_grid(&mut self, now: &str) -> Vec<Json> {
        let Some((up_, down_, _)) = self.cfg.choose.arms else { return vec![] };
        if self.o.views.iter().any(|v| v.grid.is_some()) || !self.o.views.iter().any(|v| v.ring) {
            return vec![];
        }
        let tau = 2.0 * PI;
        let a_h = self.azi(self.hero);
        let mut ring: Vec<usize> = std::iter::once(self.hero).chain(self.names.iter().copied().filter(|&m| self.o.views[m].ring)).collect();
        ring.sort_by(|&a, &b| pymod(self.azi(a) - a_h, tau).total_cmp(&pymod(self.azi(b) - a_h, tau)));
        let e0 = self.height(self.hero);
        let step = np_median(&(0..ring.len()).map(|i| deg(self.p[ring[i]], self.p[ring[(i + 1) % ring.len()]])).collect::<Vec<_>>()).to_radians();
        let mut places: Vec<(i32, usize, V3)> = Vec::new();
        for k in -down_..=up_ {
            if k == 0 {
                continue;
            }
            for (i, &m) in ring.iter().enumerate() {
                let (e, a) = (e0 + k as f64 * step, self.azi(m));
                places.push((k, i, V3::new(e.cos() * a.sin(), e.sin(), e.cos() * a.cos())));
            }
        }
        let (lo, hi) = (e0 - (down_ as f64 + 0.5) * step, e0 + (up_ as f64 + 0.5) * step);
        let band: Vec<usize> = self.names.iter().copied().filter(|&m| !self.made(m) && !self.o.views[m].ring && (lo..=hi).contains(&self.height(m))).collect();
        let mut pairs: Vec<(f64, usize, usize)> = Vec::new();
        for (j, p) in places.iter().enumerate() {
            for (q, &m) in band.iter().enumerate() {
                pairs.push((p.2.dot(self.p[m]), j, q));
            }
        }
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        let (mut got, mut used) = (BTreeMap::new(), BTreeSet::new());
        for (_, j, q) in pairs {
            if !got.contains_key(&j) && !used.contains(&q) {
                got.insert(j, band[q]);
                used.insert(q);
            }
        }
        let mut done = vec![ev(vec![("grid", Json::Str("rows".into())), ("up", Json::Int(up_ as i64)), ("down", Json::Int(down_ as i64)), ("step_deg", Json::Float(pyround(step.to_degrees(), 2))), ("places", Json::Int(places.len() as i64)), ("band_nodes", Json::Int(band.len() as i64)), ("at", Json::Str(now.into()))])];
        for (j, &(k, i, x)) in places.iter().enumerate() {
            let m = match got.get(&j) {
                Some(&m) => {
                    done.push(ev(vec![("moved", Json::Str(self.name(m).into())), ("deg", Json::Float(pyround(deg(self.p[m], x), 1))), ("grid", Json::Arr(vec![Json::Int(k as i64), Json::Int(i as i64)]))]));
                    let nb = self.o.views[m].nb.clone();
                    self.place(m, x, &nb);
                    m
                }
                None => {
                    let nb = self.nearest_nodes(x, 8);
                    let m = self.add_node(x, nb);
                    done.push(ev(vec![("added", Json::Str(self.name(m).into())), ("grid", Json::Arr(vec![Json::Int(k as i64), Json::Int(i as i64)]))]));
                    m
                }
            };
            self.o.views[m].grid = Some((k, i as i32));
        }
        for (i, &m) in ring.iter().enumerate().skip(1) {
            self.o.views[m].grid = Some((0, i as i32));
        }
        let kept = self.respace_outside(&|v: &View| v.grid.is_some(), lo, hi, 4.0, 2.0);
        done.push(ev(vec![("spread", Json::Int(kept.1 as i64)), ("kept_out_of_band", Json::from_strs(&kept.0.iter().map(|&m| self.name(m).to_string()).collect::<Vec<_>>())), ("at", Json::Str(now.into()))]));
        self.grid_links(ring.len());
        self.o.snaps.extend(done.iter().cloned());
        done
    }

    /// The nodes round the marked ones spaced again (a node the spacing would carry into the band [lo, hi] stays
    /// where it was), then linked again. -> (kept out of the band, nodes moved).
    fn respace_outside(&mut self, mark: &dyn Fn(&View) -> bool, lo: f64, hi: f64, reach: f64, fade: f64) -> (Vec<usize>, usize) {
        let grid: BTreeSet<usize> = self.names.iter().copied().filter(|&m| mark(&self.o.views[m])).collect();
        let rows: Vec<V3> = grid.iter().map(|&m| self.p[m]).collect();
        let mut free = self.round_about(&rows, &|m| grid.contains(&m), reach, fade);
        let all: BTreeSet<usize> = grid.iter().copied().chain(free.keys().copied()).collect();
        let (moved, kept) = self.spread_outside(&mut free, lo, hi);
        self.relink(&all);
        (kept, moved.values().filter(|&&d| d > 0.5).count())
    }

    /// spread, four times at most, holding back a node the spacing would carry into the band.
    fn spread_outside(&mut self, free: &mut BTreeMap<usize, f64>, lo: f64, hi: f64) -> (BTreeMap<usize, f64>, Vec<usize>) {
        let p0: BTreeMap<usize, V3> = free.keys().map(|&m| (m, self.p[m])).collect();
        let mut kept = Vec::new();
        let mut moved = BTreeMap::new();
        for _ in 0..4 {
            moved = self.spread(free, 400);
            let inn: Vec<usize> = moved.keys().copied().filter(|&m| (lo..=hi).contains(&self.height(m))).collect();
            if inn.is_empty() {
                break;
            }
            for &m in moved.keys() {
                let nb = self.o.views[m].nb.clone();
                self.place(m, p0[&m], &nb);
            }
            for &m in &inn {
                free.insert(m, 0.0);
            }
            kept.extend(inn);
        }
        let late: Vec<usize> = moved.keys().copied().filter(|&m| (lo..=hi).contains(&self.height(m))).collect();
        for &m in &late {
            let nb = self.o.views[m].nb.clone();
            self.place(m, p0[&m], &nb);
            moved.remove(&m);
        }
        kept.extend(late);
        (moved, kept)
    }

    /// Inside the grid its own links: along its rows and columns and one diagonal a cell.
    fn grid_links(&mut self, cols: usize) {
        let at: BTreeMap<(i32, i32), usize> = self.names.iter().filter_map(|&m| self.o.views[m].grid.map(|g| (g, m))).collect();
        let grid: BTreeSet<usize> = at.values().copied().collect();
        for &m in &grid {
            let (k, i) = self.o.views[m].grid.unwrap();
            let mine: BTreeSet<usize> = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1)].iter().filter_map(|&(dk, di)| at.get(&(k + dk, (i + di).rem_euclid(cols as i32))).copied()).collect();
            let mut nb: Vec<usize> = self.o.views[m].nb.iter().copied().filter(|q| !grid.contains(q)).collect();
            let mut mine: Vec<usize> = mine.into_iter().collect();
            mine.sort_by(|a, b| self.name(*a).cmp(self.name(*b)));
            nb.extend(mine);
            self.o.views[m].nb = nb;
        }
        self.links();
    }

    /// The voids closed by moving nodes not made yet (config `relax`, `relax_deg`): inside the grid's band the
    /// columns between columns that hold a made view are cut again into equal steps; outside it the free nodes round
    /// each void are spaced again. -> the log's entries.
    pub fn relax(&mut self, now: &str) -> Vec<Json> {
        if !self.cfg.relax {
            return vec![];
        }
        let found = self.voids(None);
        if found.is_empty() {
            return vec![];
        }
        let tau = 2.0 * PI;
        let azi = |d: V3| d.x.atan2(d.z);
        let height = |d: V3| d.y.clamp(-1.0, 1.0).asin();
        let made: BTreeSet<usize> = self.names.iter().copied().filter(|&m| self.made(m)).collect();
        let fmt = |f: &[(V3, f64)]| Json::Arr(f.iter().map(|(c, r)| Json::from_f64s(&[pyround(pymod(azi(*c).to_degrees(), 360.0), 1), pyround(height(*c).to_degrees(), 1), pyround(*r, 1)])).collect());
        let mut done = vec![ev(vec![("relax", Json::Str("voids".into())), ("over_deg", Json::Float(self.cfg.relax_deg)), ("before", fmt(&found)), ("at", Json::Str(now.into()))])];
        let mut moved: BTreeMap<usize, f64> = BTreeMap::new();
        let mut target: BTreeMap<usize, V3> = BTreeMap::new();
        let grid: BTreeMap<usize, (i32, i32)> = self.names.iter().filter_map(|&m| self.o.views[m].grid.map(|g| (m, g))).collect();
        let mut band: Option<(f64, f64)> = None;
        let mut ncols = 0;
        if !grid.is_empty() {
            let mut cols: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
            for (&m, &(_, i)) in &grid {
                cols.entry(i).or_default().push(m);
            }
            let n = 1 + *cols.keys().max().unwrap();
            ncols = n as usize;
            let hs: Vec<f64> = grid.keys().map(|&m| self.height(m)).collect();
            let (kmax, kmin) = (grid.values().map(|g| g.0).max().unwrap(), grid.values().map(|g| g.0).min().unwrap());
            let (hmax, hmin) = (hs.iter().copied().fold(f64::MIN, f64::max), hs.iter().copied().fold(f64::MAX, f64::min));
            let step = (hmax - hmin) / 1.max(kmax - kmin) as f64;
            let (lo, hi) = (hmin - step / 2.0, hmax + step / 2.0);
            band = Some((lo, hi));
            let mut fixed: BTreeMap<i32, f64> = cols
                .iter()
                .filter(|(_, ms)| ms.iter().any(|m| made.contains(m)))
                .map(|(&i, ms)| {
                    let (s, c) = ms.iter().filter(|m| made.contains(m)).fold((0.0, 0.0), |(s, c), &m| (s + azi(self.p[m]).sin(), c + azi(self.p[m]).cos()));
                    (i, s.atan2(c))
                })
                .collect();
            fixed.insert(0, azi(self.p[self.hero]));
            let keys: Vec<i32> = fixed.keys().copied().collect();
            for (ka, &a) in keys.iter().enumerate() {
                let b = if ka + 1 < keys.len() { keys[ka + 1] } else { keys[0] + n };
                let free: Vec<i32> = (a + 1..b).map(|i| i.rem_euclid(n)).filter(|i| cols.contains_key(i)).collect();
                if free.is_empty() {
                    continue;
                }
                let span = match pymod(fixed[&b.rem_euclid(n)] - fixed[&a], tau) {
                    s if s == 0.0 => tau,
                    s => s,
                };
                let hit: Vec<f64> = found.iter().filter(|(c, _)| (lo..=hi).contains(&height(*c)) && pymod(azi(*c) - fixed[&a], tau) < span).map(|e| e.1).collect();
                if hit.is_empty() {
                    continue;
                }
                for (j, i) in free.iter().enumerate() {
                    let az = fixed[&a] + span * (j + 1) as f64 / (free.len() + 1) as f64;
                    for &m in &cols[i] {
                        let e = self.height(m);
                        let x = V3::new(e.cos() * az.sin(), e.sin(), e.cos() * az.cos());
                        if deg(x, self.p[m]) > 0.3 {
                            moved.insert(m, pyround(deg(x, self.p[m]), 2));
                            target.insert(m, x);
                            let nb = self.o.views[m].nb.clone();
                            self.place(m, x, &nb);
                        }
                    }
                }
                done.push(ev(vec![("relax", Json::Str("columns".into())), ("between", Json::Arr(vec![Json::Int(a as i64), Json::Int(b.rem_euclid(n) as i64)])), ("columns", Json::Int(free.len() as i64)), ("voids_deg", Json::from_f64s(&hit.iter().map(|r| pyround(*r, 1)).collect::<Vec<_>>()))]));
            }
        }
        let in_band = |h: f64| band.is_some_and(|(lo, hi)| (lo..=hi).contains(&h));
        let out_band: Vec<V3> = found.iter().filter(|(c, _)| !in_band(height(*c))).map(|e| e.0).collect();
        let link = self.cfg.shell.link;
        let near = |net: &Net, m: usize| out_band.iter().map(|c| deg(net.p[m], *c)).chain(moved.keys().map(|&q| deg(net.p[m], net.p[q]))).fold(999.0, f64::min);
        let mut free: BTreeMap<usize, f64> = self.names.iter().copied().filter(|&m| !made.contains(&m) && !grid.contains_key(&m) && !self.o.views[m].ring && near(self, m) < 3.0 * link).map(|m| (m, 1f64.min((3.0 * link - near(self, m)) / (1.5 * link)))).collect();
        if !free.is_empty() {
            let (lo, hi) = band.unwrap_or((f64::INFINITY, f64::NEG_INFINITY));
            let (sp, kept) = self.spread_outside(&mut free, lo, hi);
            let max = sp.values().copied().fold(0.0, f64::max);
            for (&m, &d) in &sp {
                if d > 0.3 && !kept.contains(&m) {
                    moved.insert(m, pyround(d, 2));
                }
            }
            done.push(ev(vec![("relax", Json::Str("spread".into())), ("nodes", Json::Int(sp.values().filter(|&&d| d > 0.3).count() as i64)), ("max_deg", Json::Float(pyround(max, 1)))]));
        }
        if moved.is_empty() {
            self.links();
            return vec![];
        }
        self.relink(&moved.keys().copied().collect());
        if !grid.is_empty() {
            self.grid_links(ncols);
        }
        for _ in 0..3 {
            let off: Vec<usize> = target.iter().filter(|(m, x)| deg(self.p[**m], **x) > 0.3).map(|e| *e.0).collect();
            if off.is_empty() {
                break;
            }
            for m in off {
                let nb = self.o.views[m].nb.clone();
                self.place(m, target[&m], &nb);
            }
            self.links();
        }
        let after = self.voids(None);
        done.push(ev(vec![("relax", Json::Str("moved".into())), ("nodes", Json::Int(moved.len() as i64)), ("max_deg", Json::Float(pyround(moved.values().copied().fold(0.0, f64::max), 1))), ("after", fmt(&after))]));
        self.o.snaps.extend(done.iter().cloned());
        done
    }

    /// Where the shell has moved apart and left a hole (farther than `shell.gap` from every view) between settled
    /// views, a node is added where the links through it run on as straight as can be (Nelder-Mead on the bends).
    pub fn fill(&mut self, limit: usize, now: &str) -> Vec<Json> {
        let (gap, link) = (self.cfg.shell.gap, self.cfg.shell.link);
        let s = sunflower(20000);
        let mut skip = vec![false; s.len()];
        let mut added = Vec::new();
        let band = self.grid_band();
        while added.len() < limit {
            let names = self.names.clone();
            let p: Vec<V3> = names.iter().map(|&n| self.p[n]).collect();
            let hero = unit(self.x[self.hero]);
            let far: Vec<f64> = s.iter().enumerate().map(|(k, x)| if skip[k] { 0.0 } else { p.iter().map(|q| x.dot(*q)).fold(x.dot(hero), f64::max).clamp(-1.0, 1.0).acos().to_degrees() }).collect();
            let (k, &fk) = far.iter().enumerate().fold((0, &f64::MIN), |b, x| if *x.1 > *b.1 { x } else { b });
            if fk < gap {
                break;
            }
            let c = s[k];
            let cg = gap.to_radians().cos();
            for (j, sk) in skip.iter_mut().enumerate() {
                if s[j].dot(c) > cg {
                    *sk = true;
                }
            }
            if band.is_some_and(|(lo, hi)| (lo..=hi).contains(&c.y.clamp(-1.0, 1.0).asin())) {
                continue;
            }
            if names.iter().filter(|&&n| self.ok[n] && deg(self.p[n], c) < link + 2.0).count() < 3 {
                continue;
            }
            let e1 = unit(c.cross(if c.y.abs() < 0.9 { V3::new(0.0, 1.0, 0.0) } else { V3::new(1.0, 0.0, 0.0) }));
            let e2 = c.cross(e1);
            let at = |u: [f64; 2]| unit(c + e1 * u[0] + e2 * u[1]);
            let bend = |a: V3, b: V3, c: V3| {
                let (u, v) = (b - a, c - b);
                (u.dot(v) / (u.norm() * v.norm() + 1e-12)).clamp(-1.0, 1.0).acos().to_degrees()
            };
            let nbs = |x: V3| {
                let mut d: Vec<(f64, usize)> = p.iter().enumerate().map(|(j, q)| (deg(*q, x), j)).collect();
                d.sort_by(|a, b| a.0.total_cmp(&b.0));
                d.into_iter().filter(|e| e.0 < link).take(8).map(|e| e.1).collect::<Vec<_>>()
            };
            let net = &*self;
            let mut cost = |u: [f64; 2]| {
                let x = at(u);
                let nb = nbs(x);
                if nb.len() < 3 {
                    return 1e3;
                }
                let through = np_mean(&nb.iter().map(|&a| nb.iter().filter(|&&b| b != a).map(|&b| bend(p[a], x, p[b])).fold(f64::MAX, f64::min)).collect::<Vec<_>>());
                let onward = np_mean(&nb.iter().map(|&a| net.o.views[names[a]].nb.iter().map(|&m| bend(x, p[a], net.p[m])).fold(None, |b: Option<f64>, v| Some(b.map_or(v, |b| b.min(v)))).unwrap_or(90.0)).collect::<Vec<_>>());
                let d: Vec<f64> = p.iter().map(|q| deg(*q, x)).chain([deg(x, hero)]).collect();
                let crowd: f64 = d.iter().map(|&a| (gap - a).max(0.0).powi(2)).sum();
                let dn: Vec<f64> = nb.iter().map(|&j| deg(p[j], x)).collect();
                through + onward + 4.0 * crowd + 2.0 * super::np_std(&dn)
            };
            let (u, fun) = crate::geom::nelder_mead2(&mut cost, [0.0, 0.0], 0.03, 300, 1e-4);
            let x = at(u);
            let nb = nbs(x);
            let dmin = p.iter().map(|q| deg(*q, x)).fold(f64::MAX, f64::min);
            let around: Vec<V3> = nb.iter().map(|&j| p[j]).collect();
            if nb.len() < 3 || dmin < gap - 1.5 || self.ways(x, &around) < 2 {
                continue;
            }
            let nb: Vec<usize> = nb.into_iter().map(|j| names[j]).collect();
            let links = Json::from_strs(&nb.iter().map(|&m| self.name(m).to_string()).collect::<Vec<_>>());
            let m = self.add_node(x, nb);
            added.push(ev(vec![("added", Json::Str(self.name(m).into())), ("links", links), ("hole_deg", Json::Float(pyround(fk, 1))), ("nearest_deg", Json::Float(pyround(dmin, 1))), ("bend_deg", Json::Float(pyround(fun, 1))), ("at", Json::Str(now.into()))]));
        }
        self.o.snaps.extend(added.iter().cloned());
        added
    }

    /// The grid's cells' band of heights (radians up): from its lowest row to its highest (the rows' middle heights),
    /// where `shell.grid_cells_kept` keeps fill and cross out. (Above the top row there are no cells: c5's v615, a
    /// crossing 3.6 degrees above its top row, is outside.)
    pub fn grid_band(&self) -> Option<(f64, f64)> {
        if !self.cfg.shell.grid_cells_kept {
            return None;
        }
        let g: Vec<(i32, f64)> = self.names.iter().filter_map(|&m| self.o.views[m].grid.map(|g| (g.0, self.height(m)))).collect();
        let (kmin, kmax) = (g.iter().map(|x| x.0).min()?, g.iter().map(|x| x.0).max()?);
        let mean = |k: i32| np_mean(&g.iter().filter(|x| x.0 == k).map(|x| x.1).collect::<Vec<_>>());
        Some((mean(kmin), mean(kmax)))
    }

    fn unlink(&mut self, a: usize, b: usize) {
        self.o.views[a].nb.retain(|&x| x != b);
        self.o.views[b].nb.retain(|&x| x != a);
    }

    /// Where two links cross, a node is added at the crossing and both links go through it, so a frame made there
    /// has its cross reference; only where three of the four ends are settled and nothing stands within
    /// `shell.clear`. A link that runs through an added node is cut in two there first.
    pub fn cross_nodes(&mut self, limit: usize, now: &str) -> Vec<Json> {
        let mut added = Vec::new();
        let added_nodes: Vec<usize> = self.names.iter().copied().filter(|&n| self.o.views[n].added).collect();
        for n in added_nodes {
            for a in self.o.views[n].nb.clone() {
                for b in self.o.views[n].nb.clone() {
                    if self.name(a) < self.name(b) && self.o.views[a].nb.contains(&b) && deg(self.p[a], self.p[n]) + deg(self.p[n], self.p[b]) - deg(self.p[a], self.p[b]) < 0.3 {
                        self.unlink(a, b);
                        added.push(ev(vec![("link_through_node", Json::from_strs(&[self.name(a), self.name(n), self.name(b)])), ("at", Json::Str(now.into()))]));
                    }
                }
            }
        }
        let mut count = 0;
        let band = self.grid_band();
        while count < limit {
            let settled = |n: usize| self.ok[n] || self.o.views[n].added;
            let mut e: Vec<(usize, usize)> = Vec::new();
            for &n in &self.names {
                for &m in &self.o.views[n].nb {
                    let k = if self.name(n) <= self.name(m) { (n, m) } else { (m, n) };
                    e.push(k);
                }
            }
            e.sort_by(|a, b| (self.name(a.0), self.name(a.1)).cmp(&(self.name(b.0), self.name(b.1))));
            e.dedup();
            let nn: Vec<V3> = e.iter().map(|&(a, b)| self.p[a].cross(self.p[b])).collect();
            let mid: Vec<V3> = e.iter().map(|&(a, b)| unit(self.p[a] + self.p[b])).collect();
            let c13 = self.cfg.shell.cross_mid.to_radians().cos();
            let mut found: Option<(f64, V3, (usize, usize), (usize, usize))> = None;
            for i in 0..e.len() {
                let (a, b) = e[i];
                for j in i + 1..e.len() {
                    if mid[j].dot(mid[i]) <= c13 {
                        continue;
                    }
                    let (c, d) = e[j];
                    let ends: BTreeSet<usize> = [a, b, c, d].into();
                    if ends.len() < 4 || [a, b, c, d].iter().filter(|&&x| settled(x)).count() < 3 {
                        continue;
                    }
                    let x = nn[i].cross(nn[j]);
                    let x = unit(x) * if x.dot(mid[i]) > 0.0 { 1.0 } else { -1.0 };
                    let inside = [(self.p[a], self.p[b], nn[i]), (self.p[c], self.p[d], nn[j])].iter().all(|&(p, q, n)| p.cross(x).dot(n) > 0.0 && x.cross(q).dot(n) > 0.0);
                    if !inside {
                        continue;
                    }
                    if band.is_some_and(|(lo, hi)| (lo..=hi).contains(&x.y.clamp(-1.0, 1.0).asin())) {
                        continue;
                    }
                    let clear = self.names.iter().map(|&q| self.p[q].dot(x)).fold(f64::MIN, f64::max).clamp(-1.0, 1.0).acos().to_degrees();
                    if clear >= self.cfg.shell.clear && found.as_ref().is_none_or(|f| clear > f.0) {
                        found = Some((clear, x, (a, b), (c, d)));
                    }
                }
            }
            let Some((clear, x, e1, e2)) = found else { break };
            self.unlink(e1.0, e1.1);
            self.unlink(e2.0, e2.1);
            let names = [self.name(e1.0).to_string(), self.name(e1.1).to_string(), self.name(e2.0).to_string(), self.name(e2.1).to_string()];
            let m = self.add_node(x, vec![e1.0, e1.1, e2.0, e2.1]);
            added.push(ev(vec![("added", Json::Str(self.name(m).into())), ("at_crossing_of", Json::Arr(vec![Json::from_strs(&names[..2]), Json::from_strs(&names[2..])])), ("nearest_deg", Json::Float(pyround(clear, 1))), ("at", Json::Str(now.into()))]));
            count += 1;
        }
        if !added.is_empty() {
            self.links();
        }
        self.o.snaps.extend(added.iter().cloned());
        added
    }

    /// Views made before asked.json existed: where each was asked for is estimated as where the shell would carry its
    /// node if the view itself did not hold it (marked guessed).
    pub fn backfill(&mut self) -> Vec<usize> {
        let todo: Vec<usize> = self.o.fitted.iter().map(|e| e.0).filter(|&n| (self.fit[n] || self.doubt[n]) && self.o.asked[n].is_none()).collect();
        for &n in &todo {
            let mut hold = self.fit.clone();
            hold[n] = false;
            let x = self.carry(&hold)[n];
            self.o.asked[n] = Some(unit(x));
            self.o.guessed[n] = true;
        }
        if !todo.is_empty() {
            self.links();
        }
        todo
    }

    /// How far a placed camera stands in front of or behind the shell around it: against the middle of the views
    /// within two links (all views where fewer than three), by the object's size in the picture (lens over distance)
    /// where `shell.by_size`, else by distance.
    pub fn off_shell(&self, n: usize) -> f64 {
        let mut near: BTreeSet<usize> = BTreeSet::new();
        for &k in &self.o.views[n].nb {
            near.insert(k);
            near.extend(self.o.views[k].nb.iter().copied());
        }
        near.remove(&n);
        let f = |m: usize| self.fitted(m);
        if self.cfg.shell.by_size && f(n).is_some_and(|r| r.get("K").is_some()) {
            let sc = |m: usize| {
                let r = f(m).unwrap();
                r.get("K").unwrap().arr()[0].nums()[0] / super::fj(r, "distance").unwrap_or(self.cfg.shell.radius)
            };
            let has = |m: usize| f(m).is_some_and(|r| r.get("K").is_some()) && self.here(m);
            let mut ss: Vec<f64> = near.iter().copied().filter(|&m| has(m)).map(sc).collect();
            if ss.len() < 3 {
                ss = self.o.fitted.iter().map(|e| e.0).filter(|&m| m != n && has(m)).map(sc).collect();
            }
            return (np_median(&ss) / sc(n) - 1.0).abs();
        }
        let ds: Vec<f64> = near.iter().copied().filter(|&m| f(m).is_some() && self.here(m)).filter_map(|m| super::fj(f(m).unwrap(), "distance")).collect();
        let mid = if ds.len() >= 3 { np_median(&ds) } else { self.cfg.shell.radius };
        (f(n).and_then(|r| super::fj(r, "distance")).unwrap_or(mid) / mid - 1.0).abs()
    }

    /// After a clip's cameras are placed (car_weave `snap`): a picture nearer another free node than its own moves
    /// there; one still far from its node, or in front of or behind the shell, is dropped (its node is made again
    /// later), except that a node whose picture has been dropped `shell.drops_before_keep` times keeps the next,
    /// doubtful; with `shell.keep_placed` a well placed picture far from its node moves to the nearest free node
    /// within `shell.drop`, or its node moves to it where nothing stands within `shell.keep_apart`.
    pub fn snap(&mut self, now: &str) -> Snapped {
        let sh = self.cfg.shell.clone();
        let mut out = Snapped::default();
        let fdir = |net: &Net, n: usize| -> V3 {
            let a = net.fitted(n).unwrap().get("dir").unwrap().nums();
            V3::new(a[0], a[1], a[2])
        };
        let overlap = |net: &Net, n: usize| net.fitted(n).and_then(|f| super::fj(f, "overlap")).unwrap_or(0.0);
        let move_to = |net: &mut Net, n: usize, j: usize, out: &mut Snapped| {
            let d = fdir(net, n);
            let moved_deg = pyround(deg(d, net.o.views[j].dir), 2);
            net.o.pool[j] = net.o.pool[n].take();
            let mut rec = net.o.pop_fitted(n).unwrap();
            rec.set("moved_deg", Json::Float(moved_deg));
            rec.set("snapped_from", Json::Str(net.name(n).into()));
            net.o.set_fitted(j, rec);
            net.o.asked[j] = Some(net.p[j]);
            net.o.asked[n] = None;
            let (a, b) = (net.name(n).to_string(), net.name(j).to_string());
            net.rename_in_clips(&a, &b);
            out.moved.push((a, b));
        };
        let mut order: Vec<usize> = self.o.fitted.iter().map(|e| e.0).filter(|&n| n != self.hero).collect();
        order.sort_by(|&a, &b| (-self.off(a)).total_cmp(&-self.off(b)));
        for n in order {
            if self.o.fitted_of(n).is_none() || !self.here(n) || overlap(self, n) < sh.overlap_min || self.o.guessed[n] {
                continue;
            }
            let d = fdir(self, n);
            let j = self.names.iter().copied().filter(|&m| m != n).fold(None, |b: Option<(f64, usize)>, m| {
                let s = self.p[m].dot(d);
                if b.is_none_or(|b| s > b.0) {
                    Some((s, m))
                } else {
                    b
                }
            });
            let Some((_, j)) = j else { continue };
            if self.here(j) || self.off(n) - deg(d, self.p[j]) < sh.snap_margin {
                continue;
            }
            move_to(self, n, j, &mut out);
        }
        let past = |net: &Net, n: usize| net.o.snaps.iter().filter(|e| e.get("dropped").and_then(|x| x.str()) == Some(net.name(n))).count();
        let mut order: Vec<usize> = self.o.fitted.iter().map(|e| e.0).collect();
        let key: BTreeMap<usize, f64> = order.iter().map(|&n| (n, if n != self.hero { -self.off_shell(n) } else { 0.0 })).collect();
        order.sort_by(|a, b| key[a].total_cmp(&key[b]));
        let mut log = Vec::new();
        for n in order {
            if n == self.hero || !self.here(n) {
                continue;
            }
            let ov = overlap(self, n);
            let shell_off = self.off_shell(n);
            if ov >= sh.overlap_min && self.off(n) <= sh.drop && shell_off <= sh.drop_depth {
                continue;
            }
            if self.o.guessed[n] && past(self, n) < sh.drops_before_keep {
                continue;
            }
            if past(self, n) >= sh.drops_before_keep {
                let f = self.o.fitted_mut(n).unwrap();
                if !f.get("kept").is_some_and(|k| k.truthy()) {
                    f.set("kept", Json::Bool(true));
                    out.kept.push(self.name(n).into());
                }
                continue;
            }
            if sh.keep_placed && self.fit[n] && ov >= sh.overlap_min && shell_off <= sh.drop_depth {
                let d = fdir(self, n);
                let far = pyround(self.off(n), 2);
                let mut near: Vec<(f64, usize)> = self.names.iter().copied().chain([self.hero]).filter(|&m| m != n).map(|m| (deg(d, self.p[m]), m)).collect();
                near.sort_by(|a, b| a.0.total_cmp(&b.0).then(self.name(a.1).cmp(self.name(b.1))));
                if !near.iter().any(|&(a, m)| a < sh.keep_apart && (m == self.hero || self.here(m))) {
                    let j = near.iter().copied().find(|&(_, m)| m != self.hero && !self.here(m));
                    if let Some((a, j)) = j.filter(|j| j.0 <= sh.drop) {
                        let name = self.name(n).to_string();
                        move_to(self, n, j, &mut out);
                        out.placed.push(name.clone());
                        log.push(ev(vec![("kept", Json::Str(name)), ("as", Json::Str(self.name(j).into())), ("from_asked_deg", Json::Float(far)), ("deg", Json::Float(pyround(a, 2))), ("at", Json::Str(now.into()))]));
                        continue;
                    }
                    if near[0].0 >= sh.keep_apart {
                        out.placed.push(self.name(n).into());
                        log.push(ev(vec![("kept", Json::Str(self.name(n).into())), ("node_moved_deg", Json::Float(far)), ("nearest_deg", Json::Float(pyround(near[0].0, 2))), ("at", Json::Str(now.into()))]));
                        self.o.asked[n] = Some(d);
                        self.o.fitted_mut(n).unwrap().set("node_moved_deg", Json::Float(far));
                        continue;
                    }
                }
            }
            let name = self.name(n).to_string();
            let moved_deg = self.fitted(n).and_then(|f| f.get("moved_deg")).cloned().unwrap_or(Json::Null);
            log.push(ev(vec![("dropped", Json::Str(name.clone())), ("moved_deg", moved_deg), ("from_asked_deg", Json::Float(pyround(self.off(n), 2))), ("overlap", Json::Float(ov)), ("off_shell", Json::Float(pyround(shell_off, 3))), ("at", Json::Str(now.into()))]));
            self.o.pool[n] = None;
            self.rename_in_clips(&name, &format!("~{name}"));
            self.o.pop_fitted(n);
            self.o.asked[n] = None;
            out.dropped.push(name);
            // (the count of drops is read from the log as it grows)
            self.o.snaps.push(log.pop().unwrap());
        }
        self.o.snaps.extend(log);
        for (a, b) in out.moved.clone() {
            self.o.snaps.push(ev(vec![("from", Json::Str(a)), ("to", Json::Str(b)), ("at", Json::Str(now.into()))]));
        }
        self.links();
        out
    }
}

/// Pictures made now (a run's clock in seconds) for views of a clip, as the pool records them.
pub fn stamp(t: f64) -> Pic {
    Pic::at(t)
}
