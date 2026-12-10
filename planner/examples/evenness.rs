//! Prints how even the plan is, plain and pushed apart: `cargo run --release --example evenness`.
use splatweave_planner::geom::{angle, fibonacci, median};
use splatweave_planner::net::{nearest, plan, Net, LINK_FACTOR};

fn main() {
    let probe = fibonacci(40000);
    for n in [120, 240, 560] {
        for push in [0, 200] {
            let p = plan(n, push);
            let near = nearest(&p);
            let med = median(&near);
            let mean = near.iter().sum::<f64>() / n as f64;
            let sd = (near.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n as f64).sqrt();
            let hole = probe.iter().map(|q| p.iter().map(|x| angle(*q, *x)).fold(f64::MAX, f64::min)).fold(0.0, f64::max);
            let energy: f64 = (0..n).flat_map(|i| (i + 1..n).map(move |j| (i, j))).map(|(i, j)| 1.0 / (p[i] - p[j]).norm().powi(2)).sum();
            let net = Net::new(p.clone(), LINK_FACTOR, 50.0, 22.0);
            let deg: Vec<f64> = net.nb.iter().map(|l| l.len() as f64).collect();
            let dm = deg.iter().sum::<f64>() / n as f64;
            let dsd = (deg.iter().map(|x| (x - dm).powi(2)).sum::<f64>() / n as f64).sqrt();
            let cut = net.edges().iter().filter(|&&(a, b)| !net.wnb[a].contains(&b)).count();
            println!("n {n} push {push}: nearest sd/med {:.4} min {:.3} max {:.3}; largest hole {:.2} deg = {:.3} step; energy {:.1}; links {} ({:.2} each, sd {:.2}); cut by roll {}",
                sd / med, near.iter().copied().fold(f64::MAX, f64::min) / med, near.iter().copied().fold(0.0, f64::max) / med, hole.to_degrees(), hole / med, energy, net.edges().len(), dm, dsd, cut);
        }
    }
}
