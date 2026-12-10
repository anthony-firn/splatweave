//! Read-only probe of a c5 run (SPLATWEAVE_C5): the grid's cells and what fill and cross would do next. Loads the
//! run into memory, measures the largest hole inside the grid's band of cells against fill's gap, then runs fill and
//! cross on the in-memory copy with the c5 preset (car_weave's rules) and says whether a node would land in a cell.
//! Nothing is written.
//!     cargo run --release --example c5_cells

use splatweave_planner::lattice::orbit::disk;
use splatweave_planner::lattice::{Config, Net};

fn main() {
    let run = std::env::var("SPLATWEAVE_C5").unwrap_or(format!("{}/data/splatweave-c5", std::env::var("HOME").unwrap_or_default()));
    let orbit = disk::load(std::path::Path::new(&run)).unwrap();
    let net = Net::new(orbit, Config::c5()).unwrap();
    let mut kept = net.clone();
    kept.cfg.shell.grid_cells_kept = true;
    let (lo, hi) = kept.grid_band().expect("no grid");
    let inside = |y: f64| (lo..=hi).contains(&y.clamp(-1.0, 1.0).asin());
    println!("grid cells from {:.1} to {:.1} degrees up; fill's gap {:.2}, crossing room {:.2}", lo.to_degrees(), hi.to_degrees(), net.cfg.shell.gap, net.cfg.shell.clear);
    let holes: Vec<(f64, f64)> = net.voids(Some(0.0)).into_iter().filter(|(x, _)| inside(x.y)).map(|(x, r)| (r, x.y.asin().to_degrees())).take(5).collect();
    println!("largest holes inside the cells (radius, degrees up): {holes:.2?}");
    let before = net.o.views.len();
    // as car_weave does after a clip: snap, relax (WEAVE_RELAX), then fill and cross
    let mut dry = net.clone();
    let sn = dry.snap("probe");
    let rl = if dry.cfg.relax { dry.relax("probe") } else { vec![] };
    let f = dry.fill(6, "probe");
    let c = dry.cross_nodes(8, "probe");
    println!("snap moved {} dropped {}; relax events {}", sn.moved.len(), sn.dropped.len(), rl.len());
    for e in f.iter().chain(&c) {
        println!("  {}", e.dump());
    }
    let added: Vec<String> = (before..dry.o.views.len()).map(|i| format!("{} at {:.1} up{}", dry.name(i), dry.p[i].y.asin().to_degrees(), if inside(dry.p[i].y) { " INSIDE the cells" } else { "" })).collect();
    println!("a fill and cross now (c5 preset, in memory): {} events, nodes {:?}", f.len() + c.len(), added);
}
