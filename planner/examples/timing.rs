//! Times full weaves natively and prints their summaries: `cargo run --release --example timing [views]`.
use splatweave_planner::api::{last_summary, weave};
use std::time::Instant;

fn main() {
    let n: u32 = std::env::args().nth(1).and_then(|a| a.parse().ok()).unwrap_or(560);
    for (order, cross) in [(0, 2), (0, 1), (1, 2), (1, 1), (0, 0)] {
        let t = Instant::now();
        let clips = weave(n, 200, 1.45, 50.0, 22.0, order, cross, 1, 1, 1.5, 0);
        println!("order {order} cross {cross}: {clips} clips in {:.0} ms\n{}\n", t.elapsed().as_secs_f64() * 1e3, last_summary());
    }
}
