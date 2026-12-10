//! Phase 9 natively: the run's loop on the stub video model (the CPU draws its pictures), to the coverage stop; the
//! same run reloaded at random points (a torn last line now and then) ends in the same events; failures pause and
//! resume; the budget, the quality plateau and the yield stall stop it.

use splatweave_planner::geom::Rng;
use splatweave_planner::run::store::{resume, step, Did, MemStore, Project};
use splatweave_planner::run::stub::Stub;
use splatweave_planner::run::{RunState, Settings};
use splatweave_planner::json::Json;

fn settings() -> Settings {
    Settings { lattice: 300, ..Settings::default() }
}

/// Run to the end (or `limit` events); resume a pause `resumes` times.
fn run(p: &mut Project<MemStore>, s: &Settings, stub: &Stub, limit: usize, mut resumes: usize) -> Option<String> {
    while p.events < limit {
        match step(p, s, stub, 7).unwrap() {
            Did::Done => return p.state.as_ref().unwrap().stopped.clone(),
            Did::Paused(why) => {
                if resumes == 0 {
                    return Some(format!("paused: {why}"));
                }
                resumes -= 1;
                resume(p).unwrap();
            }
            Did::Committed(_) => {}
        }
    }
    None
}

fn summary(st: &RunState) -> String {
    let net = &st.net;
    let retired: usize = net.o.judge.iter().flat_map(|j| &j.views).filter(|v| v.1.as_deref() == Some("retire")).count();
    let (cov, far) = st.coverage();
    format!(
        "{} events: {} clips ({} grow, {} cross), {} fits, {} K-folds, views made {} (kept {} new, {} set aside), admitted {}, refused {}, nodes {}, coverage {:.3} (farthest {far:.1}), {:.1} h",
        st.seq,
        st.clips,
        net.o.clips.iter().filter(|c| c.name.starts_with("grow")).count(),
        net.o.clips.iter().filter(|c| c.name.starts_with("cross")).count(),
        st.fits,
        st.kfolds.len(),
        net.names.iter().filter(|&&i| net.made(i)).count(),
        st.kept.iter().sum::<usize>(),
        retired,
        st.admitted.len(),
        st.refused.len(),
        net.o.views.len(),
        cov,
        st.hours
    )
}

#[test]
fn reaches_the_coverage_stop_and_survives_reloads() {
    let s = settings();
    let stub = Stub::default();
    let mut a = Project::open(MemStore::default(), 16).unwrap();
    let why = run(&mut a, &s, &stub, 2000, 0).expect("the run did not stop");
    let st = a.state.as_ref().unwrap();
    println!("uninterrupted: {}\n  stop: {why}", summary(st));
    assert!(why.starts_with("coverage"), "stopped by {why}");
    assert!(st.done && st.coverage().0 >= 1.0);
    let by: Vec<String> = a.events().iter().filter(|e| e.get("t").and_then(|x| x.str()) == Some("plan")).map(|e| e.get("by").unwrap().str().unwrap().to_string()).collect();
    let mut count = std::collections::BTreeMap::new();
    for b in &by {
        *count.entry(b.as_str()).or_insert(0) += 1;
    }
    println!("  clips by chooser: {count:?}");
    // the same run, reloaded at random points; now and then the tab dies halfway through writing a line
    let mut rng = Rng::new(11);
    let mut store = MemStore::default();
    let (mut reloads, mut torn, mut replayed) = (0, 0, 0);
    loop {
        let mut p = Project::open(store, 16).unwrap();
        replayed += p.replayed;
        torn += (p.torn > 0) as usize;
        let upto = p.events + 1 + (rng.uniform() * 40.0) as usize;
        let why = run(&mut p, &s, &stub, upto, 0);
        store = p.store;
        if why.is_some() {
            break;
        }
        if rng.uniform() < 0.3 {
            let mut half = Json::Obj(vec![("t".into(), Json::Str("clip".into()))]).dump().into_bytes();
            half.truncate(7);
            store.files.get_mut("events.jsonl").unwrap().extend_from_slice(&half);
        }
        reloads += 1;
    }
    let b = Project::open(store, 16).unwrap();
    println!("reloaded {reloads} times ({torn} torn lines cut off, {replayed} events replayed in all): {}", summary(b.state.as_ref().unwrap()));
    assert!(reloads >= 10);
    let (ea, eb) = (a.events(), b.events());
    assert_eq!(ea.len(), eb.len(), "a different number of events");
    for (i, (x, y)) in ea.iter().zip(&eb).enumerate() {
        assert_eq!(x.dump(), y.dump(), "event {i} differs");
    }
    assert_eq!(a.state.as_ref().unwrap().to_json().dump(), b.state.as_ref().unwrap().to_json().dump(), "the states differ");
    // a state read back from its snapshot is the state
    let j = st.to_json();
    assert_eq!(RunState::from_json(&j).unwrap().to_json().dump(), j.dump());
}

#[test]
fn three_failures_in_a_row_pause_and_resume() {
    let s = settings();
    let stub = Stub { fail: vec![(5, 3), (9, 2)], ..Stub::default() };
    let mut p = Project::open(MemStore::default(), 16).unwrap();
    let why = run(&mut p, &s, &stub, 2000, 0).unwrap();
    println!("{why}");
    assert!(why.starts_with("paused: 3 clip failures in a row"));
    assert_eq!(p.state.as_ref().unwrap().clips, 5);
    let why = run(&mut p, &s, &stub, 2000, 1).unwrap();
    let st = p.state.as_ref().unwrap();
    println!("after resuming: {}\n  stop: {why}", summary(st));
    assert!(st.done && !why.starts_with("paused"), "the run did not go on to its end");
    let fails = p.events().iter().filter(|e| e.get("t").and_then(|x| x.str()) == Some("clip_failed")).count();
    assert_eq!(fails, 5, "two failures at clip 9 run on without a pause");
}

#[test]
fn the_budget_stops_it() {
    let s = Settings { budget_hours: 3.0, ..settings() };
    let mut p = Project::open(MemStore::default(), 16).unwrap();
    let why = run(&mut p, &s, &Stub::default(), 2000, 0).unwrap();
    let st = p.state.as_ref().unwrap();
    println!("{}\n  stop: {why}", summary(st));
    assert!(why.starts_with("budget"));
    assert!(st.done, "a final fit follows the stop");
}

#[test]
fn a_flat_score_stops_on_the_plateau() {
    let mut p = Project::open(MemStore::default(), 16).unwrap();
    let why = run(&mut p, &settings(), &Stub { flat_score: true, ..Stub::default() }, 2000, 0).unwrap();
    println!("{}\n  stop: {why}", summary(p.state.as_ref().unwrap()));
    assert!(why.starts_with("quality plateau"));
    assert_eq!(p.state.as_ref().unwrap().kfolds.len(), 3);
}

#[test]
fn nothing_kept_stalls() {
    // nearly every frame set aside (19 of 20), the yield planner on: it parks what keeps failing
    let mut s = settings();
    s.planner.yld.on = true;
    let mut p = Project::open(MemStore::default(), 16).unwrap();
    let why = run(&mut p, &s, &Stub { bad_rate: 0.95, ..Stub::default() }, 2000, 0).unwrap();
    println!("{}\n  stop: {why}", summary(p.state.as_ref().unwrap()));
    assert!(why.starts_with("yield stall"));
}
