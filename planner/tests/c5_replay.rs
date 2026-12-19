//! Phase 2's parity test: c5's planner (car_weave) and this port make the same next clip at every step of c5's run.
//!
//! The steps are snapshots of c5's records as they stood when each clip started (tests/c5/snap.py builds them from
//! $SPLATWEAVE_C5, read only), each with car_weave's own choice beside it (written with c5's planner, which is not in
//! this repository: `ref.json` for the live car_weave d9d28031 with the yield planner off and on, `ref-orig.json` for
//! 55d156a4, before the ring-retry fix, and `ref-noarms.json`, `ref-plain.json`, `ref-flat.json` for c5's settings
//! without the arms; without the arms, level, ring and refinement (the fit's marks drive repairs); and also without
//! the cross angle and ONCE, so that repairs, cross-linking and growing by the usual order are exercised as well as
//! the arms, rows, ring and refinement).
//! Beside the choice, the planner's state and each chooser's own answer are compared (`components`).
//! The snapshots hold c5 records, so they live outside the repository: $SPLATWEAVE_C5_SNAPS, one folder or several
//! joined like PATH (e.g. snap.py's and fill.py's, whose filled states reach the cross-linking walk and the last resort,
//! which c5's run never did). So the test is ignored by a plain `cargo test` (a machine without c5): run it with
//! `SPLATWEAVE_C5_SNAPS=... cargo test --test c5_replay -- --ignored`, which fails if the variable names no snapshots.
//!
//! Known differences, with their cause, are listed in KNOWN; anything else fails.

use splatweave_planner::lattice::choose::{next_clip, Ctx, Logistic, Pick};
use splatweave_planner::lattice::refine;
use splatweave_planner::lattice::orbit::disk;
use splatweave_planner::lattice::{Config, Net};
use splatweave_planner::json::Json;
use std::path::{Path, PathBuf};

fn snaps() -> Vec<PathBuf> {
    let Some(v) = std::env::var_os("SPLATWEAVE_C5_SNAPS") else { return Vec::new() };
    std::env::split_paths(&v).filter(|p| p.join("index.json").exists()).collect()
}

fn show(net: &Net, p: &Option<Pick>) -> String {
    match p {
        None => "-".into(),
        Some(p) => format!("{} {}", p.kind.as_str(), p.frames.iter().map(|&(n, g)| format!("{}{}", if g { "+" } else { "" }, net.name(n))).collect::<Vec<_>>().join(" ")),
    }
}

fn show_ref(r: &Json) -> String {
    if r == &Json::Null {
        return "-".into();
    }
    let a = r.arr();
    format!("{} {}", a[0].str().unwrap(), a[1].arr().iter().map(|f| format!("{}{}", if f.arr()[1].truthy() { "+" } else { "" }, f.arr()[0].str().unwrap())).collect::<Vec<_>>().join(" "))
}

fn read(p: &Path) -> Json {
    Json::parse(&std::fs::read_to_string(p).unwrap()).unwrap()
}

/// (snapshot, variant, why): car_weave and the port differ there, for a reason that is not the planner's.
const KNOWN: &[(&str, &str, &str)] = &[];

#[test]
#[ignore = "needs c5's snapshots, which are not in this repository (SPLATWEAVE_C5_SNAPS)"]
fn same_next_clip_as_car_weave() {
    let dirs = snaps();
    assert!(!dirs.is_empty(), "SPLATWEAVE_C5_SNAPS is not set, or none of its folders has an index.json");
    let (mut same, mut known, mut differ) = (0, 0, Vec::new());
    let mut by_count: std::collections::BTreeMap<String, usize> = Default::default();
    for (dir, s) in dirs.iter().flat_map(|d| read(&d.join("index.json")).get("snapshots").unwrap().arr().to_vec().into_iter().map(move |s| (d.clone(), s))) {
        let name = s.get("name").unwrap().str().unwrap();
        let name = &if s.get("filled").is_some() { format!("{name}+") } else { name.to_string() };
        let base = name.trim_end_matches('+');
        let run = dir.join(base);
        let r = read(&run.join("ref.json"));
        let other = |v: &str| read(&run.join(format!("ref-{v}.json"))).get(&format!("next_{v}")).unwrap().clone();
        let orbit = disk::load(&run).unwrap();
        let live = || {
            let mut c = Config::c5();
            c.yld.on = false;
            c
        };
        let plain = || {
            let mut c = live();
            c.choose.arms = None;
            c.choose.level = None;
            c.choose.ring = None;
            c.refine.on = false;
            c
        };
        let variants: Vec<(&str, Config, Json)> = vec![
            ("live", live(), r.get("next").unwrap().clone()),
            ("yield", Config::c5(), r.get("next_yield").unwrap().clone()),
            ("orig", Config::c5_before_fixes(), other("orig")),
            ("noarms", Config { choose: splatweave_planner::lattice::config::Choose { arms: None, ..live().choose }, ..live() }, other("noarms")),
            ("plain", plain(), other("plain")),
            ("flat", Config { choose: splatweave_planner::lattice::config::Choose { cross_angle: 0.0, once: false, ..plain().choose }, ..plain() }, other("flat")),
        ];
        components(name, &orbit, &r, &mut differ);
        for (v, cfg, want) in variants {
            let want = &want;
            let net = Net::new(orbit.clone(), cfg).unwrap();
            let pick = next_clip(&net);
            let got = show(&net, &pick);
            let by = pick.as_ref().map(|p| p.by).unwrap_or("-");
            let want = show_ref(want);
            if got == want {
                same += 1;
                *by_count.entry(by.to_string()).or_default() += 1;
                println!("{name:10} {v:6} same   {by:6} {got}");
            } else if let Some(k) = KNOWN.iter().find(|k| k.0 == name && k.1 == v) {
                known += 1;
                println!("{name:10} {v:6} KNOWN  car_weave {want} | port {got} | {}", k.2);
            } else {
                println!("{name:10} {v:6} DIFFER car_weave {want} | port {got}");
                differ.push(format!("{name} {v}"));
            }
        }
    }
    println!("same {same} (made by {by_count:?}), known differences {known}, unexplained {}", differ.len());
    assert!(differ.is_empty(), "the port chose differently at {differ:?}");
}

fn names(net: &Net, v: &[usize]) -> Vec<String> {
    v.iter().map(|&i| net.name(i).to_string()).collect()
}

fn strs(j: &Json) -> Vec<String> {
    j.arr().iter().map(|x| x.str().unwrap().to_string()).collect()
}

fn frames(net: &Net, f: &Option<Vec<(usize, bool)>>) -> String {
    match f {
        None => "-".into(),
        Some(f) => f.iter().map(|&(n, g)| format!("{}{}", if g { "+" } else { "" }, net.name(n))).collect::<Vec<_>>().join(" "),
    }
}

fn frames_ref(j: &Json) -> String {
    if !j.truthy() {
        return "-".into();
    }
    j.arr().iter().map(|f| format!("{}{}", if f.arr()[1].truthy() { "+" } else { "" }, f.arr()[0].str().unwrap())).collect::<Vec<_>>().join(" ")
}

/// The planner's state and each chooser's own answer on one snapshot, against car_weave's (live, yield off).
fn components(name: &str, orbit: &splatweave_planner::lattice::Orbit, r: &Json, differ: &mut Vec<String>) {
    let mut cfg = Config::c5();
    cfg.yld.on = false;
    let net = Net::new(orbit.clone(), cfg.clone()).unwrap();
    let mut bad = Vec::new();
    let set = |f: &dyn Fn(usize) -> bool| names(&net, &net.names.iter().copied().filter(|&i| f(i)).collect::<Vec<_>>());
    for (k, mine) in [("made", set(&|i| net.made(i))), ("doubt", set(&|i| net.doubt[i])), ("fit", set(&|i| net.fit[i])), ("ok", set(&|i| net.ok[i]))] {
        if mine != strs(r.get(k).unwrap()) {
            bad.push(k.to_string());
        }
    }
    let mut dp = 0f64;
    for (n, p) in r.get("P").unwrap().obj() {
        let i = net.idx(n).unwrap();
        let q = p.nums();
        dp = dp.max((net.p[i].x - q[0]).abs()).max((net.p[i].y - q[1]).abs()).max((net.p[i].z - q[2]).abs());
    }
    if dp > 1e-12 {
        bad.push(format!("P off by {dp:e}"));
    }
    for (n, l) in r.get("nb").unwrap().obj() {
        if names(&net, &net.nb[net.idx(n).unwrap()]) != strs(l) {
            bad.push(format!("nb {n}"));
            break;
        }
    }
    let cx = Ctx::new(&net, &Logistic);
    for (n, d) in r.get("depth").unwrap().obj() {
        if cx.h.depth.get(n).copied() != d.i64().map(|d| d as u32) {
            bad.push(format!("depth {n}"));
            break;
        }
    }
    let (want, side) = cx.wanted();
    let rep = cx.repair(&want, &side);
    let rep = rep.map(|p| p.iter().map(|&n| net.name(n).to_string()).collect::<Vec<_>>());
    let rep_ref = r.get("repair").filter(|x| x.truthy()).map(strs);
    if rep != rep_ref {
        bad.push(format!("repair {rep:?} / {rep_ref:?}"));
    }
    let ref_ = refine::next_clip(&cx).map(|p| (p.kind.as_str(), p.frames));
    let ref_ref = r.get("refine").unwrap();
    let a = ref_.as_ref().map(|p| format!("{} {}", p.0, frames(&net, &Some(p.1.clone())))).unwrap_or("-".into());
    let b = if ref_ref.truthy() { format!("{} {}", ref_ref.arr()[0].str().unwrap(), frames_ref(&ref_ref.arr()[1])) } else { "-".into() };
    if a != b {
        bad.push(format!("refine {a} / {b}"));
    }
    let ring = cx.ring_clip();
    if frames(&net, &ring) != frames_ref(r.get("ring").unwrap()) {
        bad.push(format!("ring {} / {}", frames(&net, &ring), frames_ref(r.get("ring").unwrap())));
    }
    let arm = cx.arm_clip(ring).map(|a| a.0);
    if frames(&net, &arm) != frames_ref(r.get("arm").unwrap()) {
        bad.push(format!("arm {} / {}", frames(&net, &arm), frames_ref(r.get("arm").unwrap())));
    }
    let net_y = Net::new(orbit.clone(), Config::c5()).unwrap();
    let cy = Ctx::new(&net_y, &Logistic);
    let arm_y = cy.arm_clip(cy.ring_clip()).map(|a| a.0);
    if frames(&net_y, &arm_y) != frames_ref(r.get("arm_yield").unwrap()) {
        bad.push(format!("arm_yield {} / {}", frames(&net_y, &arm_y), frames_ref(r.get("arm_yield").unwrap())));
    }
    let parked: Vec<String> = cy.tried().tries.keys().cloned().collect();
    let parked_ref = strs(r.get("parked").unwrap());
    if !net_y.o.judge.is_empty() && parked != parked_ref {
        bad.push(format!("parked {parked:?} / {parked_ref:?}"));
    }
    if bad.is_empty() {
        println!("{name:10} state and choosers same (P within {dp:.1e})");
    } else {
        println!("{name:10} STATE DIFFERS: {}", bad.join("; "));
        differ.push(format!("{name} state"));
    }
}
