//! Which views end in clips along one direction only: `cargo run --release --example oneway`.
use splatweave_planner::net::{plan, Net, LINK_FACTOR};
use splatweave_planner::weave::{Settings, Weave};

fn main() {
    for (cross, repair) in [(true, false), (true, true)] {
        let net = Net::new(plan(240, 200), LINK_FACTOR, 50.0, 22.0);
        let mut w = Weave::new(net, Settings { cross, repair, ..Settings::default() });
        w.run();
        let (count, ways) = w.coverage_by_clips();
        let one: Vec<usize> = (0..w.net.len()).filter(|&i| w.made[i] && i != w.root && ways[i] < 2).collect();
        let added = one.iter().filter(|&&i| i >= w.net.n_plan).count();
        let unwalked_links = |i: usize| w.net.wnb[i].iter().filter(|&&j| !w.walked.contains_key(&(i.min(j), i.max(j)))).count();
        println!("cross {cross} repair {repair}: {} clips, {} of {} made views one-way ({} added nodes)", w.clips.len(), one.len(), (0..w.net.len()).filter(|&i| w.made[i]).count(), added);
        for &i in one.iter().take(12) {
            println!("  v{i}: added {} clips {} depth {} redone {} walkable links {} unwalked {} lat {:.0}", i >= w.net.n_plan, count[i], w.depth[i], w.redone[i], w.net.wnb[i].len(), unwalked_links(i), w.net.p[i].y.asin().to_degrees());
        }
    }
}
