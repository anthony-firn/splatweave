//! The run's loop on the stub video model, natively, with a report: how it stopped, what each chooser made, and the
//! band's directions farthest from an admitted view with the state of the nodes near them.
//!     cargo run --release --example run_stub [lattice] [max events]

use splatweave_planner::lattice::deg;
use splatweave_planner::run::store::{step, Did, MemStore, Project};
use splatweave_planner::run::stub::Stub;
use splatweave_planner::run::Settings;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let s = Settings { lattice: a.get(1).and_then(|x| x.parse().ok()).unwrap_or(300), ..Settings::default() };
    let max: usize = a.get(2).and_then(|x| x.parse().ok()).unwrap_or(2000);
    let stub = Stub::default();
    let mut p = Project::open(MemStore::default(), 16).unwrap();
    let t0 = std::time::Instant::now();
    while p.events < max {
        match step(&mut p, &s, &stub, 7).unwrap() {
            Did::Committed(_) => {}
            other => {
                println!("{other:?}");
                break;
            }
        }
    }
    let st = p.state.as_ref().unwrap();
    let net = &st.net;
    println!("{} events in {:.1} s; stop: {:?}", st.seq, t0.elapsed().as_secs_f64(), st.stopped);
    let mut by = std::collections::BTreeMap::new();
    for e in p.events() {
        if e.get("t").and_then(|x| x.str()) == Some("plan") {
            *by.entry(e.get("by").unwrap().str().unwrap().to_string()).or_insert(0) += 1;
        }
    }
    println!("clips by chooser {by:?}; K-folds {:?}", st.kfolds.iter().map(|k| (k.0, (k.1 * 1e4).round() / 1e4)).collect::<Vec<_>>());
    let views = st.admitted_dirs();
    let mut far: Vec<(f64, usize)> = st.band_samples().iter().enumerate().map(|(i, x)| (views.iter().map(|v| deg(*x, *v)).fold(f64::MAX, f64::min), i)).collect();
    far.sort_by(|a, b| b.0.total_cmp(&a.0));
    let samples = st.band_samples();
    let parked = splatweave_planner::lattice::choose::Evidence::parked(&splatweave_planner::lattice::choose::Logistic, net, &splatweave_planner::lattice::choose::judged(net));
    for &(d, i) in far.iter().take(6) {
        let x = samples[i];
        let mut near: Vec<(f64, usize)> = net.names.iter().map(|&n| (deg(net.p[n], x), n)).collect();
        near.sort_by(|a, b| a.0.total_cmp(&b.0));
        let info: Vec<String> = near
            .iter()
            .take(3)
            .map(|&(dd, n)| {
                format!(
                    "{} {:.1}deg el {:.1} made {} doubt {} admitted {} parked {} links {} walkable {}",
                    net.name(n),
                    dd,
                    net.p[n].y.asin().to_degrees(),
                    net.made(n),
                    net.doubt[n],
                    st.admitted.contains(net.name(n)),
                    parked.contains(net.name(n)),
                    net.o.views[n].nb.len(),
                    net.nb[n].len()
                )
            })
            .collect();
        println!("{d:.1} deg uncovered at el {:.1} az {:.1}: {}", x.y.asin().to_degrees(), x.x.atan2(x.z).to_degrees(), info.join(" | "));
    }

    // the grid round the farthest place: each column's nodes (+ made, xN tried N times), then its even column's links
    let x = samples[far[0].1];
    let n0 = net.names.iter().copied().min_by(|&a, &b| deg(net.p[a], x).total_cmp(&deg(net.p[b], x))).unwrap();
    let cx = splatweave_planner::lattice::choose::Ctx::new(net, &splatweave_planner::lattice::choose::Logistic);
    let t = cx.tried();
    if let Some((_, c0)) = net.o.views[n0].grid {
        for c in c0 - 2..=c0 + 2 {
            let col: Vec<String> = (-1..=4)
                .filter_map(|k| net.o.views.iter().position(|v| v.grid == Some((k, c))).map(|i| format!("{}:{}{}{}", k, net.name(i), if net.made(i) { "+" } else { "" }, t.tries.get(net.name(i)).map_or(String::new(), |n| format!("x{n}")))))
                .collect();
            println!("column {c}: {}", col.join(" "));
        }
    }
    if let Some((_, c0)) = net.o.views[n0].grid {
        let c = c0 - c0 % 2;
        let col: Vec<usize> = (-1..=4).filter_map(|k| net.o.views.iter().position(|v| v.grid == Some((k, c)))).collect();
        for w in col.windows(2) {
            println!("{} -> {}: linked {} walkable {} roll {:.1} az {:.1} -> {:.1} el {:.1} -> {:.1}", net.name(w[0]), net.name(w[1]), net.o.views[w[0]].nb.contains(&w[1]), net.nb[w[0]].contains(&w[1]), net.roll(w[0], w[1]), net.az(w[0]), net.az(w[1]), net.up(w[0]), net.up(w[1]));
        }
        for k in 2..col.len() {
            let p = &col[k.saturating_sub(3)..=k];
            println!("level_ok {:?}: {}", p.iter().map(|&i| net.name(i)).collect::<Vec<_>>(), net.level_ok(p));
        }
    }

    // what fill and cross did: the nodes added and the links they cut
    for e in &net.o.snaps {
        let t = e.dump();
        if t.contains("link_through_node") || t.contains("at_crossing_of") || t.contains("hole_deg") {
            println!("snaps: {}", &t[..t.len().min(220)]);
        }
    }
}
