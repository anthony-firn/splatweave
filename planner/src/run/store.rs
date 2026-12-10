//! Where a run is kept. The platform lane's OPFS project store (platform/web/store.js) is the browser's: a project
//! folder with events.jsonl (the truth: one complete line commits an event; a torn last line was never committed and
//! is cut off on opening), state.json (a snapshot every few events: {events, state}), and files written atomically.
//! `Store` is that interface for Rust; `MemStore` keeps it in memory (tests, and a page without OPFS), and `Project`
//! is the same open/commit logic as store.js's Project, with `run::reduce` as its fold.

use super::stub::Stub;
use super::{plan_event, reduce, resume_event, start_event, stop_event, RunState, Settings, Step};
use crate::json::Json;
use std::collections::BTreeMap;

/// A project folder: whole files, each replaced atomically, and one append-only log.
pub trait Store {
    fn read(&self, path: &str) -> Option<Vec<u8>>;
    /// Replace a file atomically (a reader sees the old or the new content).
    fn write(&mut self, path: &str, bytes: &[u8]);
    /// Append to a file (the log), flushed when this returns.
    fn append(&mut self, path: &str, bytes: &[u8]);
    fn truncate(&mut self, path: &str, len: usize);
}

#[derive(Clone, Debug, Default)]
pub struct MemStore {
    pub files: BTreeMap<String, Vec<u8>>,
}

impl Store for MemStore {
    fn read(&self, path: &str) -> Option<Vec<u8>> {
        self.files.get(path).cloned()
    }
    fn write(&mut self, path: &str, bytes: &[u8]) {
        self.files.insert(path.into(), bytes.to_vec());
    }
    fn append(&mut self, path: &str, bytes: &[u8]) {
        self.files.entry(path.into()).or_default().extend_from_slice(bytes);
    }
    fn truncate(&mut self, path: &str, len: usize) {
        if let Some(f) = self.files.get_mut(path) {
            f.truncate(len);
        }
    }
}

/// An open project: the store, the state folded from its log, and how it was opened.
pub struct Project<S: Store> {
    pub store: S,
    pub state: Option<RunState>,
    pub events: usize,
    pub snapshot_every: usize,
    /// Events folded on opening (after the snapshot), and the bytes of a torn last line cut off.
    pub replayed: usize,
    pub torn: usize,
}

impl<S: Store> Project<S> {
    pub fn open(mut store: S, snapshot_every: usize) -> Result<Project<S>, String> {
        if store.read("project.json").is_none() {
            store.write("project.json", br#"{"format":"splatweave-project/1","kind":"run"}"#);
        }
        let log = store.read("events.jsonl").unwrap_or_default();
        let end = log.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1);
        let torn = log.len() - end;
        if torn > 0 {
            store.truncate("events.jsonl", end);
        }
        let text = std::str::from_utf8(&log[..end]).map_err(|e| e.to_string())?;
        let lines: Vec<&str> = text.lines().collect();
        let mut state = None;
        let mut from = 0;
        if let Some(snap) = store.read("state.json").and_then(|b| String::from_utf8(b).ok()).and_then(|t| Json::parse(&t).ok()) {
            let n = snap.get("events").and_then(|x| x.i64()).unwrap_or(-1);
            if n >= 0 && n as usize <= lines.len() {
                if let Some(s) = snap.get("state").filter(|s| s.is_obj()) {
                    state = Some(RunState::from_json(s)?);
                    from = n as usize;
                }
            }
        }
        for l in &lines[from..] {
            state = Some(reduce(state, &Json::parse(l)?)?);
        }
        Ok(Project { store, state, events: lines.len(), snapshot_every, replayed: lines.len() - from, torn })
    }

    /// Commit one event: append its line (the commit point), then fold it in.
    pub fn commit(&mut self, ev: Json) -> Result<(), String> {
        let next = reduce(self.state.clone(), &ev);
        let mut line = ev.dump().into_bytes();
        line.push(b'\n');
        match next {
            Ok(s) => {
                self.store.append("events.jsonl", &line);
                self.state = Some(s);
                self.events += 1;
                if self.events % self.snapshot_every == 0 {
                    self.snapshot();
                }
                Ok(())
            }
            Err(e) => Err(e),
        }
    }

    pub fn snapshot(&mut self) {
        if let Some(s) = &self.state {
            let j = Json::Obj(vec![("events".into(), Json::Int(self.events as i64)), ("state".into(), s.to_json())]);
            self.store.write("state.json", j.dump().as_bytes());
        }
    }

    pub fn events(&self) -> Vec<Json> {
        let log = self.store.read("events.jsonl").unwrap_or_default();
        String::from_utf8_lossy(&log).lines().filter_map(|l| Json::parse(l).ok()).collect()
    }
}

/// What one step did.
#[derive(Clone, Debug, PartialEq)]
pub enum Did {
    Committed(String),
    Paused(String),
    Done,
}

/// The out/ files after a fit: the admitted views' cameras (what a visitor can take away at any time).
pub fn out_views(st: &RunState) -> Json {
    let net = &st.net;
    Json::Obj(vec![
        ("fits".into(), Json::Int(st.fits as i64)),
        ("coverage".into(), Json::Float(st.coverage().0)),
        ("views".into(), Json::Obj(st.admitted.iter().filter_map(|n| net.idx(n).and_then(|i| net.fitted(i)).map(|f| (n.clone(), f.get("pose").cloned().unwrap_or(Json::Null)))).collect())),
    ])
}

/// One step of the loop, natively (the CPU draws the stub's pictures): ask the state for the next step, do it, and
/// commit its event.
pub fn step<S: Store>(p: &mut Project<S>, settings: &Settings, stub: &Stub, seed: u64) -> Result<Did, String> {
    let Some(st) = &p.state else {
        p.commit(start_event(settings, seed))?;
        return Ok(Did::Committed("start".into()));
    };
    let ev = match st.next() {
        Step::Done => return Ok(Did::Done),
        Step::Paused(why) => return Ok(Did::Paused(why)),
        Step::Start => start_event(settings, seed),
        Step::Plan(pl) => plan_event(&pl),
        Step::Clip(pl) => match stub.fails(st) {
            Some(why) => stub.failed(&pl, &why),
            None => {
                let drawn = stub.cameras(st, &pl);
                let obj = stub.object(st);
                let pics: Vec<Vec<u8>> = drawn.iter().map(|d| stub.render(&obj, d)).collect();
                stub.observe(st, &pl, &drawn, &pics)
            }
        },
        Step::Fit { fresh, last } => stub.fit(st, fresh, last),
        Step::KFold => stub.kfold(st),
        Step::Stop(why) => stop_event(&why),
    };
    let t = ev.get("t").and_then(|x| x.str()).unwrap_or("").to_string();
    p.commit(ev)?;
    if t == "fit" {
        let out = out_views(p.state.as_ref().unwrap());
        p.store.write("out/views.json", out.dump().as_bytes());
    }
    Ok(Did::Committed(t))
}

/// Resume a paused run (the visitor's choice).
pub fn resume<S: Store>(p: &mut Project<S>) -> Result<(), String> {
    p.commit(resume_event())
}
