//! The run: the loop of plan section 5 as an event log. Every step's outcome is an event; the run's state is the fold
//! of its events (`reduce`, pure), and the next step is read off the state (`next`). So a run survives any reload:
//! open the store, fold the committed events (from the last snapshot), and ask for the next step; a clip planned but
//! not finished is run again (every stage is idempotent).
//!
//! Steps: start (the lattice from the root picture), plan (the planner's next clip, committed before it runs), clip
//! (the video model, the masks, the geometry judge, placement; then the lattice follows: snap, relax, fill, crossings),
//! fit (admission; the first after `fit_after` clips, fresh every `fresh_every`), K-fold (every `kfold_every` clips),
//! stop (coverage, yield stall, quality plateau, budget; a final fresh fit follows), resume (after a pause).
//! Failures: a clip that fails runs again on the next seed; `fails_to_pause` in a row pause the run.
//!
//! `stub` stands in for the video model, the judge, placement and the fit; `store` keeps the log as the platform's
//! OPFS project store does (events.jsonl, state.json, files written atomically).

pub mod api;
pub mod object;
pub mod store;
pub mod stub;

use crate::json::Json;
use crate::lattice::choose::{self, Evidence, Logistic};
use crate::lattice::frame::{self, Lens, Pose};
use crate::lattice::orbit::{ClipRec, JudgeRec, Pic};
use crate::lattice::shape::{self, sunflower};
use crate::lattice::{deg, Config, Net, Orbit, V3};
use std::collections::BTreeSet;

/// The run's rules (plan section 5) and the planner's config. Every number is c5's or the plan's, as stated.
#[derive(Clone, Debug)]
pub struct Settings {
    /// The planner (lattice::Config::default(), carried to the lattice's spacing at the start).
    pub planner: Config,
    /// Nodes in the plan (c5: 560) and rounds of pushing them apart.
    pub lattice: usize,
    pub push: usize,
    /// The root picture's camera: degrees up, and its lens in px at the frame's width (c5's hero: 5 degrees).
    pub hero_el: f64,
    pub hero_lens: f64,
    pub target_y: f64,
    /// Coverage stop: every direction in this band (degrees up) within `cover_deg` of an admitted view.
    pub band: (f64, f64),
    pub cover_deg: f64,
    /// Fits: the first after this many clips (c5: 4); a fresh one every so many fits (3 of 4 warm); a K-fold
    /// refresh every so many clips (8).
    pub fit_after: usize,
    pub fresh_every: usize,
    pub kfold_every: usize,
    /// Quality plateau: two K-folds in a row improving held-out LPIPS by less than this (.003, the fit-to-fit spread).
    pub plateau: f64,
    /// Yield stall: kept views per clip over the last `stall_window` clips under `stall_rate` (.25 over 8), with
    /// every reachable target parked.
    pub stall_rate: f64,
    pub stall_window: usize,
    /// Clip failures in a row that pause the run (c5: 3).
    pub fails_to_pause: usize,
    /// Budget: hours of work and bytes of disk; what each step costs (c5's medians: clip 11.8 min, fresh fit 14.1).
    pub budget_hours: f64,
    pub disk_bytes: f64,
    pub clip_hours: f64,
    pub warm_fit_hours: f64,
    pub fresh_fit_hours: f64,
    pub kfold_hours: f64,
    /// A failed clip costs this share of a clip.
    pub failed_share: f64,
    pub view_bytes: f64,
    /// Admission: a placed view's outline overlap at least this (stand-in for the fit's admission test).
    pub admit_overlap: f64,
    /// Nodes added per clip at most, in holes and at crossings (car_weave fill(6), cross(8)).
    pub fill_limit: usize,
    pub cross_limit: usize,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings {
            planner: Config::default(),
            lattice: 560,
            push: 300,
            hero_el: 5.0,
            hero_lens: 1500.0,
            target_y: 0.6,
            band: (-10.0, 45.0),
            cover_deg: 12.0,
            fit_after: 4,
            fresh_every: 4,
            kfold_every: 8,
            plateau: 0.003,
            stall_rate: 0.25,
            stall_window: 8,
            fails_to_pause: 3,
            budget_hours: 72.0,
            disk_bytes: 20e9,
            clip_hours: 11.8 / 60.0,
            warm_fit_hours: 5.0 / 60.0,
            fresh_fit_hours: 14.1 / 60.0,
            kfold_hours: 20.0 / 60.0,
            failed_share: 0.5,
            view_bytes: 2.5e6,
            admit_overlap: 0.95,
            fill_limit: 6,
            cross_limit: 8,
        }
    }
}

impl Settings {
    /// The settings a project records at its start (the rest are the defaults).
    pub fn to_json(&self) -> Json {
        Json::Obj(vec![
            ("lattice".into(), Json::Int(self.lattice as i64)),
            ("push".into(), Json::Int(self.push as i64)),
            ("hero_el".into(), Json::Float(self.hero_el)),
            ("hero_lens".into(), Json::Float(self.hero_lens)),
            ("band".into(), Json::from_f64s(&[self.band.0, self.band.1])),
            ("cover_deg".into(), Json::Float(self.cover_deg)),
            ("budget_hours".into(), Json::Float(self.budget_hours)),
            ("disk_bytes".into(), Json::Float(self.disk_bytes)),
            ("yield".into(), Json::Bool(self.planner.yld.on)),
        ])
    }

    pub fn from_json(j: &Json) -> Settings {
        let mut s = Settings::default();
        let f = |k: &str| j.get(k).and_then(|x| x.f64());
        if let Some(x) = f("lattice") {
            s.lattice = x as usize;
        }
        if let Some(x) = f("push") {
            s.push = x as usize;
        }
        s.hero_el = f("hero_el").unwrap_or(s.hero_el);
        s.hero_lens = f("hero_lens").unwrap_or(s.hero_lens);
        if let Some(b) = j.get("band").map(|b| b.nums()).filter(|b| b.len() == 2) {
            s.band = (b[0], b[1]);
        }
        s.cover_deg = f("cover_deg").unwrap_or(s.cover_deg);
        s.budget_hours = f("budget_hours").unwrap_or(s.budget_hours);
        s.disk_bytes = f("disk_bytes").unwrap_or(s.disk_bytes);
        s.planner.yld.on = j.get("yield").is_some_and(|x| x.truthy());
        s
    }

    /// The root picture's camera.
    pub fn hero(&self) -> (Pose, Lens) {
        let e = self.hero_el.to_radians();
        let target = V3::new(0.0, self.target_y, 0.0);
        let r = self.planner.shell.radius;
        let (w, h) = (self.planner.frame.width, self.planner.frame.height);
        (frame::look_at(target + V3::new(0.0, e.sin(), e.cos()) * r, target, V3::new(0.0, 1.0, 0.0)), [[self.hero_lens, 0.0, w / 2.0], [0.0, self.hero_lens, h / 2.0], [0.0, 0.0, 1.0]])
    }
}

/// A clip the planner chose: its name, frames (view, given) and which chooser.
#[derive(Clone, Debug, PartialEq)]
pub struct Planned {
    pub name: String,
    pub frames: Vec<(String, bool)>,
    pub by: String,
}

/// What to do next.
#[derive(Clone, Debug, PartialEq)]
pub enum Step {
    Start,
    Plan(Planned),
    Clip(Planned),
    Fit { fresh: bool, last: bool },
    KFold,
    Stop(String),
    Paused(String),
    Done,
}

/// The run as its events leave it.
#[derive(Clone)]
pub struct RunState {
    pub s: Settings,
    pub net: Net,
    /// Events folded so far (the run's clock: pictures and clips are stamped with it).
    pub seq: u64,
    pub clips: usize,
    pub fails_in_row: usize,
    /// Failed attempts at the pending clip (a pause and resume does not reset it).
    pub attempts: usize,
    pub seed: u64,
    pub pending: Option<Planned>,
    pub paused: Option<String>,
    pub stopped: Option<String>,
    pub done: bool,
    pub fits: usize,
    pub last_fit: usize,
    pub kfolds: Vec<(usize, f64)>,
    pub admitted: BTreeSet<String>,
    pub refused: BTreeSet<String>,
    /// New views kept, per clip.
    pub kept: Vec<usize>,
    pub hours: f64,
    pub bytes: f64,
}

fn now(seq: u64) -> String {
    format!("{seq:08}")
}

/// The planner's config carried to a lattice of `step` degrees.
fn planner_for(s: &Settings, step: f64) -> Config {
    s.planner.clone().scaled_to(step)
}

impl RunState {
    /// The start: the lattice planned round the root picture, the ring's row and the grid laid, voids closed.
    pub fn start(s: Settings, seed: u64) -> RunState {
        let (hp, hk) = s.hero();
        let (mut o, _) = shape::plan(&s.planner, s.lattice, s.push, hp, hk, s.target_y);
        let h = o.index("hero").unwrap();
        o.pool[h] = Some(Pic::at(0.0));
        let cfg = planner_for(&s, o.nearest_median.unwrap());
        let mut net = Net::new(o, cfg).unwrap();
        let t = now(0);
        net.level_ring(&t);
        net.level_grid(&t);
        net.relax(&t);
        net.fill(s.fill_limit, &t);
        net.cross_nodes(s.cross_limit, &t);
        RunState { s, net, seq: 0, clips: 0, fails_in_row: 0, attempts: 0, seed, pending: None, paused: None, stopped: None, done: false, fits: 0, last_fit: 0, kfolds: vec![], admitted: BTreeSet::new(), refused: BTreeSet::new(), kept: vec![], hours: 0.0, bytes: 0.0 }
    }

    /// Directions in the coverage band (a fixed sample).
    pub fn band_samples(&self) -> Vec<V3> {
        let (lo, hi) = (self.s.band.0.to_radians().sin(), self.s.band.1.to_radians().sin());
        sunflower(4000).into_iter().filter(|d| d.y >= lo && d.y <= hi).collect()
    }

    /// The admitted views' cameras (the root picture's too), as directions from the middle.
    pub fn admitted_dirs(&self) -> Vec<V3> {
        let net = &self.net;
        let mut out = vec![net.p[net.hero]];
        for n in &self.admitted {
            if let Some(i) = net.idx(n) {
                if let Some(d) = net.fitted(i).and_then(|f| f.get("dir")) {
                    let a = d.nums();
                    out.push(V3::new(a[0], a[1], a[2]));
                }
            }
        }
        out
    }

    /// Share of the band within `cover_deg` of an admitted view, and the largest distance from one (degrees).
    pub fn coverage(&self) -> (f64, f64) {
        let views = self.admitted_dirs();
        let samples = self.band_samples();
        let far: Vec<f64> = samples.iter().map(|x| views.iter().map(|v| deg(*x, *v)).fold(f64::MAX, f64::min)).collect();
        let covered = far.iter().filter(|&&d| d <= self.s.cover_deg).count() as f64 / far.len() as f64;
        (covered, far.iter().copied().fold(0.0, f64::max))
    }

    /// The nodes a clip could reach next: not made, above the horizon, linked to a made view or within the root's
    /// reach (the planner's heads).
    pub fn reachable(&self) -> Vec<usize> {
        let net = &self.net;
        let horizon = net.cfg.shell.horizon.to_radians().sin();
        let near_hero = net.cfg.choose.hero_reach;
        net.names
            .iter()
            .copied()
            .filter(|&n| !net.made(n) && (net.cfg.shell.allow_below || net.p[n].y >= horizon) && (deg(net.p[n], net.p[net.hero]) < near_hero || net.o.views[n].nb.iter().any(|&m| net.made(m))))
            .collect()
    }

    /// Why growth stops now, if it does (plan 5.2).
    pub fn stop_reason(&self) -> Option<String> {
        let (cov, far) = self.coverage();
        if self.fits > 0 && cov >= 1.0 {
            return Some(format!("coverage: every direction from {} to {} degrees up within {} degrees of an admitted view (farthest {far:.1})", self.s.band.0, self.s.band.1, self.s.cover_deg));
        }
        let w = self.s.stall_window;
        if self.kept.len() >= w {
            let rate = self.kept[self.kept.len() - w..].iter().sum::<usize>() as f64 / w as f64;
            if rate < self.s.stall_rate {
                let parked = Logistic.parked(&self.net, &choose::judged(&self.net));
                let reach = self.reachable();
                if reach.iter().all(|&n| parked.contains(self.net.name(n))) {
                    return Some(format!("yield stall: {rate:.2} views kept per clip over the last {w} clips, every reachable view parked"));
                }
            }
        }
        let k = &self.kfolds;
        if k.len() >= 3 && k[k.len() - 3].1 - k[k.len() - 2].1 < self.s.plateau && k[k.len() - 2].1 - k[k.len() - 1].1 < self.s.plateau {
            return Some(format!("quality plateau: two K-folds in a row improved held-out LPIPS by less than {}", self.s.plateau));
        }
        if self.hours >= self.s.budget_hours {
            return Some(format!("budget: {:.1} of {} hours", self.hours, self.s.budget_hours));
        }
        if self.bytes >= self.s.disk_bytes {
            return Some(format!("budget: {:.0} of {:.0} bytes of disk", self.bytes, self.s.disk_bytes));
        }
        None
    }

    fn clip_name(&self, kind: &str) -> String {
        let n = self.net.o.clips.iter().filter(|c| c.name.starts_with(kind)).count();
        format!("{kind}-{n:03}")
    }

    /// What to do next.
    pub fn next(&self) -> Step {
        if self.done {
            return Step::Done;
        }
        if let Some(why) = &self.paused {
            return Step::Paused(why.clone());
        }
        if self.stopped.is_some() {
            return Step::Fit { fresh: true, last: true };
        }
        if let Some(p) = &self.pending {
            return Step::Clip(p.clone());
        }
        if self.clips >= self.s.fit_after && self.last_fit < self.clips {
            return Step::Fit { fresh: self.fits % self.s.fresh_every == 0, last: false };
        }
        if self.fits > 0 && self.clips > 0 && self.clips % self.s.kfold_every == 0 && self.kfolds.last().map(|k| k.0) != Some(self.clips) {
            return Step::KFold;
        }
        if let Some(why) = self.stop_reason() {
            return Step::Stop(why);
        }
        match choose::next_clip(&self.net) {
            Some(p) => Step::Plan(Planned { name: self.clip_name(p.kind.as_str()), frames: p.frames.iter().map(|&(v, g)| (self.net.name(v).to_string(), g)).collect(), by: p.by.into() }),
            // short of coverage, a planner with nothing left (every reachable view made, parked or spent) is a stall
            None => Step::Stop(match self.coverage() {
                (c, far) if c < 1.0 => format!("yield stall: the planner has no clip left at coverage {c:.3} (farthest {far:.1}): every reachable view made, parked or spent"),
                _ => "nothing left to make: the planner has no clip".into(),
            }),
        }
    }

    /// Fold one event in (pure: the same events from the same start give the same state).
    pub fn apply(&mut self, ev: &Json) -> Result<(), String> {
        let t = ev.get("t").and_then(|x| x.str()).ok_or("an event without a type")?;
        self.seq += 1;
        let stamp = now(self.seq);
        match t {
            "plan" => {
                let frames = ev.get("frames").ok_or("plan: no frames")?.arr().iter().map(|f| (f.arr()[0].str().unwrap_or("").to_string(), f.arr()[1].truthy())).collect();
                self.pending = Some(Planned { name: ev.get("clip").and_then(|x| x.str()).unwrap_or("").into(), frames, by: ev.get("by").and_then(|x| x.str()).unwrap_or("").into() });
            }
            "clip" => self.apply_clip(ev, &stamp)?,
            "clip_failed" => {
                self.fails_in_row += 1;
                self.attempts += 1;
                self.seed += 1;
                self.hours += self.s.clip_hours * self.s.failed_share;
                if self.fails_in_row >= self.s.fails_to_pause {
                    self.paused = Some(format!("{} clip failures in a row (last: {})", self.fails_in_row, ev.get("why").and_then(|x| x.str()).unwrap_or("?")));
                }
            }
            "resume" => {
                self.paused = None;
                self.fails_in_row = 0;
            }
            "fit" => {
                for n in ev.get("admitted").map(|a| a.arr()).unwrap_or(&[]) {
                    self.admitted.insert(n.str().unwrap_or("").into());
                }
                for n in ev.get("refused").map(|a| a.arr()).unwrap_or(&[]) {
                    let n = n.str().unwrap_or("");
                    self.refused.insert(n.into());
                    if let Some(i) = self.net.idx(n) {
                        let st = self.net.o.pool[i].map(|p| p.t);
                        self.net.o.admit.push((n.into(), st));
                    }
                }
                let fresh = ev.get("fresh").is_some_and(|x| x.truthy());
                self.hours += if fresh { self.s.fresh_fit_hours } else { self.s.warm_fit_hours };
                self.fits += 1;
                self.last_fit = self.clips;
                if ev.get("last").is_some_and(|x| x.truthy()) {
                    self.done = true;
                }
                self.net.links();
            }
            "kfold" => {
                self.kfolds.push((self.clips, ev.get("lpips").and_then(|x| x.f64()).unwrap_or(f64::NAN)));
                self.hours += self.s.kfold_hours;
            }
            "stop" => self.stopped = Some(ev.get("why").and_then(|x| x.str()).unwrap_or("").into()),
            other => return Err(format!("unknown event {other}")),
        }
        Ok(())
    }

    fn apply_clip(&mut self, ev: &Json, stamp: &str) -> Result<(), String> {
        let p = self.pending.take().ok_or("clip: none planned")?;
        let views = ev.get("views").ok_or("clip: no views")?;
        let mut frames = p.frames.clone();
        let mut verdicts = Vec::new();
        let mut kept = 0;
        for f in frames.iter_mut().filter(|f| !f.1) {
            let i = self.net.idx(&f.0).ok_or("clip: unknown view")?;
            let r = views.get(&f.0).ok_or("clip: a frame without a result")?;
            let verdict = r.get("verdict").and_then(|x| x.str()).unwrap_or("retire").to_string();
            self.admitted.remove(&f.0);
            self.refused.remove(&f.0);
            if verdict == "keep" {
                let was = self.net.made(i);
                self.net.o.pool[i] = Some(Pic::at(self.seq as f64));
                self.net.o.set_fitted(i, r.get("fitted").cloned().ok_or("clip: kept without a camera")?);
                let a = r.get("asked").map(|a| a.nums()).unwrap_or_default();
                if a.len() == 3 {
                    self.net.o.asked[i] = Some(V3::new(a[0], a[1], a[2]));
                }
                kept += (!was) as usize;
            } else {
                self.net.o.pool[i] = None;
                self.net.o.pop_fitted(i);
                self.net.o.asked[i] = None;
                f.0 = format!("~{}", f.0);
            }
            verdicts.push((f.0.trim_start_matches('~').to_string(), Some(verdict)));
        }
        self.net.o.judge.push(JudgeRec { at: stamp.into(), views: verdicts });
        self.net.o.clips.push(ClipRec { name: p.name.clone(), frames, done: Some(self.seq as f64), extra: Json::Null });
        self.net.links();
        let sn = self.net.snap(stamp);
        for (a, b) in &sn.moved {
            if self.admitted.remove(a) {
                self.admitted.insert(b.clone());
            }
            if self.refused.remove(a) {
                self.refused.insert(b.clone());
            }
        }
        for d in &sn.dropped {
            self.admitted.remove(d);
            self.refused.remove(d);
        }
        self.net.relax(stamp);
        self.net.fill(self.s.fill_limit, stamp);
        self.net.cross_nodes(self.s.cross_limit, stamp);
        self.kept.push(kept);
        self.clips += 1;
        self.fails_in_row = 0;
        self.attempts = 0;
        self.seed += 1;
        self.hours += self.s.clip_hours;
        self.bytes += self.s.view_bytes * kept as f64;
        Ok(())
    }

    /// The state as JSON (state.json's `state`): the lattice and its records, and the run's counters.
    pub fn to_json(&self) -> Json {
        let o = &self.net.o;
        let names = |s: &BTreeSet<String>| Json::from_strs(&s.iter().collect::<Vec<_>>());
        Json::Obj(vec![
            ("format".into(), Json::Str("splatweave-run/1".into())),
            ("settings".into(), self.s.to_json()),
            ("seq".into(), Json::Int(self.seq as i64)),
            ("clips".into(), Json::Int(self.clips as i64)),
            ("fails_in_row".into(), Json::Int(self.fails_in_row as i64)),
            ("attempts".into(), Json::Int(self.attempts as i64)),
            ("seed".into(), Json::Int(self.seed as i64)),
            ("pending".into(), self.pending.as_ref().map_or(Json::Null, |p| Json::Obj(vec![("clip".into(), Json::Str(p.name.clone())), ("frames".into(), frames_json(&p.frames)), ("by".into(), Json::Str(p.by.clone()))]))),
            ("paused".into(), self.paused.clone().map_or(Json::Null, Json::Str)),
            ("stopped".into(), self.stopped.clone().map_or(Json::Null, Json::Str)),
            ("done".into(), Json::Bool(self.done)),
            ("fits".into(), Json::Int(self.fits as i64)),
            ("last_fit".into(), Json::Int(self.last_fit as i64)),
            ("kfolds".into(), Json::Arr(self.kfolds.iter().map(|k| Json::Arr(vec![Json::Int(k.0 as i64), Json::Float(k.1)])).collect())),
            ("admitted".into(), names(&self.admitted)),
            ("refused".into(), names(&self.refused)),
            ("kept".into(), Json::Arr(self.kept.iter().map(|&k| Json::Int(k as i64)).collect())),
            ("hours".into(), Json::Float(self.hours)),
            ("bytes".into(), Json::Float(self.bytes)),
            ("lattice".into(), o.lattice_json()),
            ("fitted".into(), o.fitted_json()),
            ("asked".into(), Json::Obj(o.views.iter().zip(&o.asked).filter_map(|(v, a)| a.map(|a| (v.name.clone(), Json::from_f64s(&[a.x, a.y, a.z])))).collect())),
            ("guessed".into(), Json::from_strs(&o.views.iter().zip(&o.guessed).filter(|e| *e.1).map(|e| e.0.name.clone()).collect::<Vec<_>>())),
            ("pool".into(), Json::Obj(o.views.iter().zip(&o.pool).filter_map(|(v, p)| p.map(|p| (v.name.clone(), Json::Float(p.t)))).collect())),
            ("clip_log".into(), Json::Arr(o.clips.iter().map(|c| Json::Obj(vec![("clip".into(), Json::Str(c.name.clone())), ("frames".into(), frames_json(&c.frames)), ("done".into(), c.done.map_or(Json::Null, Json::Float))])).collect())),
            ("judge".into(), Json::Arr(o.judge.iter().map(|j| Json::Obj(vec![("at".into(), Json::Str(j.at.clone())), ("views".into(), Json::Obj(j.views.iter().map(|(v, d)| (v.clone(), d.clone().map_or(Json::Null, Json::Str))).collect()))])).collect())),
            ("admit_notes".into(), Json::Arr(o.admit.iter().map(|(v, t)| Json::Arr(vec![Json::Str(v.clone()), t.map_or(Json::Null, Json::Float)])).collect())),
            ("snaps".into(), Json::Arr(o.snaps.clone())),
        ])
    }

    pub fn from_json(j: &Json) -> Result<RunState, String> {
        if j.get("format").and_then(|x| x.str()) != Some("splatweave-run/1") {
            return Err("not a run state".into());
        }
        let s = Settings::from_json(j.get("settings").unwrap_or(&Json::Null));
        let mut o = Orbit::default();
        o.lattice_from(j.get("lattice").ok_or("no lattice")?)?;
        o.fitted_from(j.get("fitted").unwrap_or(&Json::Null));
        for (n, a) in j.get("asked").map(|a| a.obj()).unwrap_or(&[]) {
            if let Some(i) = o.index(n) {
                let a = a.nums();
                o.asked[i] = Some(V3::new(a[0], a[1], a[2]));
            }
        }
        for n in j.get("guessed").map(|a| a.arr()).unwrap_or(&[]) {
            if let Some(i) = n.str().and_then(|n| o.index(n)) {
                o.guessed[i] = true;
            }
        }
        for (n, t) in j.get("pool").map(|a| a.obj()).unwrap_or(&[]) {
            if let Some(i) = o.index(n) {
                o.pool[i] = Some(Pic::at(t.f64().unwrap_or(0.0)));
            }
        }
        o.clips = j.get("clip_log").map(|a| a.arr()).unwrap_or(&[]).iter().map(|c| ClipRec { name: c.get("clip").and_then(|x| x.str()).unwrap_or("").into(), frames: frames_from(c.get("frames").unwrap_or(&Json::Null)), done: c.get("done").and_then(|x| x.f64()), extra: Json::Null }).collect();
        o.judge = j.get("judge").map(|a| a.arr()).unwrap_or(&[]).iter().map(|r| JudgeRec { at: r.get("at").and_then(|x| x.str()).unwrap_or("").into(), views: r.get("views").map(|v| v.obj()).unwrap_or(&[]).iter().map(|(v, d)| (v.clone(), d.str().map(String::from))).collect() }).collect();
        o.admit = j.get("admit_notes").map(|a| a.arr()).unwrap_or(&[]).iter().map(|e| (e.arr()[0].str().unwrap_or("").into(), e.arr()[1].f64())).collect();
        o.snaps = j.get("snaps").map(|a| a.arr().to_vec()).unwrap_or_default();
        let cfg = planner_for(&s, o.nearest_median.ok_or("no spacing")?);
        let net = Net::new(o, cfg)?;
        let n = |k: &str| j.get(k).and_then(|x| x.i64()).unwrap_or(0);
        let set = |k: &str| j.get(k).map(|a| a.arr()).unwrap_or(&[]).iter().filter_map(|x| x.str().map(String::from)).collect::<BTreeSet<String>>();
        Ok(RunState {
            s,
            net,
            seq: n("seq") as u64,
            clips: n("clips") as usize,
            fails_in_row: n("fails_in_row") as usize,
            attempts: n("attempts") as usize,
            seed: n("seed") as u64,
            pending: j.get("pending").filter(|p| p.is_obj()).map(|p| Planned { name: p.get("clip").and_then(|x| x.str()).unwrap_or("").into(), frames: frames_from(p.get("frames").unwrap_or(&Json::Null)), by: p.get("by").and_then(|x| x.str()).unwrap_or("").into() }),
            paused: j.get("paused").and_then(|x| x.str()).map(String::from),
            stopped: j.get("stopped").and_then(|x| x.str()).map(String::from),
            done: j.get("done").is_some_and(|x| x.truthy()),
            fits: n("fits") as usize,
            last_fit: n("last_fit") as usize,
            kfolds: j.get("kfolds").map(|a| a.arr()).unwrap_or(&[]).iter().map(|k| (k.arr()[0].i64().unwrap_or(0) as usize, k.arr()[1].f64().unwrap_or(f64::NAN))).collect(),
            admitted: set("admitted"),
            refused: set("refused"),
            kept: j.get("kept").map(|a| a.arr()).unwrap_or(&[]).iter().map(|x| x.i64().unwrap_or(0) as usize).collect(),
            hours: j.get("hours").and_then(|x| x.f64()).unwrap_or(0.0),
            bytes: j.get("bytes").and_then(|x| x.f64()).unwrap_or(0.0),
        })
    }
}

pub fn frames_json(f: &[(String, bool)]) -> Json {
    Json::Arr(f.iter().map(|(v, g)| Json::Arr(vec![Json::Str(v.clone()), Json::Bool(*g)])).collect())
}

pub fn frames_from(j: &Json) -> Vec<(String, bool)> {
    j.arr().iter().map(|f| (f.arr()[0].str().unwrap_or("").to_string(), f.arr()[1].truthy())).collect()
}

/// The event a step that needs no outside work commits: start, plan, stop.
pub fn start_event(s: &Settings, seed: u64) -> Json {
    Json::Obj(vec![("t".into(), Json::Str("start".into())), ("settings".into(), s.to_json()), ("seed".into(), Json::Int(seed as i64))])
}

pub fn plan_event(p: &Planned) -> Json {
    Json::Obj(vec![("t".into(), Json::Str("plan".into())), ("clip".into(), Json::Str(p.name.clone())), ("frames".into(), frames_json(&p.frames)), ("by".into(), Json::Str(p.by.clone()))])
}

pub fn stop_event(why: &str) -> Json {
    Json::Obj(vec![("t".into(), Json::Str("stop".into())), ("why".into(), Json::Str(why.into()))])
}

pub fn resume_event() -> Json {
    Json::Obj(vec![("t".into(), Json::Str("resume".into()))])
}

/// The fold: no state and a start event give the start; otherwise the event is applied.
pub fn reduce(state: Option<RunState>, ev: &Json) -> Result<RunState, String> {
    match (state, ev.get("t").and_then(|x| x.str())) {
        (None, Some("start")) => {
            let s = Settings::from_json(ev.get("settings").unwrap_or(&Json::Null));
            let mut st = RunState::start(s, ev.get("seed").and_then(|x| x.i64()).unwrap_or(1) as u64);
            st.seq = 1;
            Ok(st)
        }
        (None, _) => Err("the first event must be the start".into()),
        (Some(_), Some("start")) => Err("a second start".into()),
        (Some(mut st), _) => {
            st.apply(ev)?;
            Ok(st)
        }
    }
}
