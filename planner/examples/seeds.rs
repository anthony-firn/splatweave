//! How the schedules compare over seeds: `cargo run --release --example seeds [views]`.
use splatweave_planner::net::{plan, Net, LINK_FACTOR};
use splatweave_planner::weave::{Order, Settings, Start, Weave};

fn main() {
    let n: usize = std::env::args().nth(1).and_then(|a| a.parse().ok()).unwrap_or(240);
    let p = plan(n, 200);
    let runs = [("root-first, cross+repair", Order::RootFirst, true, true), ("root-first, cross only", Order::RootFirst, true, false), ("coverage-first, cross+repair", Order::CoverageFirst, true, true), ("root-first, growing only", Order::RootFirst, false, false)];
    for start in [Start::Noise, Start::Existing, Start::Render] {
        println!("start {start:?}");
        for (name, order, cross, repair) in runs {
            let mut rows = Vec::new();
            for seed in 1..=8 {
                let mut w = Weave::new(Net::new(p.clone(), LINK_FACTOR, 50.0, 22.0), Settings { order, cross, repair, start, seed, ..Settings::default() });
                w.run();
                let half = w.stats.iter().position(|s| s.far >= 0.5).unwrap_or(9999) as f64;
                let grow_end = w.stats.iter().position(|s| s.made >= 0.999).unwrap_or(w.stats.len()) as f64;
                let last = w.stats.last().unwrap();
                // disagreement when every view first exists, and at the end
                let at_grow_end = w.stats[(grow_end as usize).min(w.stats.len() - 1)].disagree;
                rows.push([w.clips.len() as f64, half, grow_end, at_grow_end, last.disagree, last.drift]);
            }
            let stat = |k: usize| {
                let v: Vec<f64> = rows.iter().map(|r| r[k]).collect();
                let m = v.iter().sum::<f64>() / v.len() as f64;
                let lo = v.iter().copied().fold(f64::MAX, f64::min);
                let hi = v.iter().copied().fold(0.0, f64::max);
                format!("{m:.2} [{lo:.2}-{hi:.2}]")
            };
            println!("  {name:30} clips {} far-half {} all-made {} disagree@all-made {} final disagree {} drift {}", stat(0), stat(1), stat(2), stat(3), stat(4), stat(5));
        }
    }
}
