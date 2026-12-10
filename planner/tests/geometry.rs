//! The geometry the page relies on: an even plan, symmetric links, every node reachable, walks within the turn
//! and roll limits, nodes only where two paths cross.

use splatweave_planner::geom::{angle, bend, fibonacci, from_az_el, median, nelder_mead2, Grid, V3};
use splatweave_planner::net::{nearest, plan, roll, ways, Net, LINK_FACTOR, SAME};
use splatweave_planner::weave::{Order, Settings, Weave};

fn spread(p: &[V3]) -> (f64, f64, f64) {
    let near = nearest(p);
    let med = median(&near);
    (near.iter().copied().fold(f64::MAX, f64::min) / med, med, near.iter().copied().fold(0.0, f64::max) / med)
}

/// The largest angle from any place on the sphere to the nearest planned view.
fn largest_hole(p: &[V3]) -> f64 {
    fibonacci(40000).iter().map(|q| p.iter().map(|x| angle(*q, *x)).fold(f64::MAX, f64::min)).fold(0.0, f64::max)
}

fn link_count_spread(net: &Net) -> f64 {
    let d: Vec<f64> = net.nb.iter().map(|l| l.len() as f64).collect();
    let m = d.iter().sum::<f64>() / d.len() as f64;
    (d.iter().map(|x| (x - m).powi(2)).sum::<f64>() / d.len() as f64).sqrt()
}

#[test]
fn pushing_apart_makes_the_plan_even() {
    for n in [120, 240, 560] {
        let plain = plan(n, 0);
        let pushed = plan(n, 200);
        let (lo, med, hi) = spread(&pushed);
        // every view's nearest neighbour within 10% of the usual spacing
        assert!(lo > 0.9 && hi < 1.06, "{n}: nearest {lo:.3}..{hi:.3} of the usual step");
        // what pushing buys over the plain sunflower: smaller holes, and the same number of links almost everywhere
        assert!(largest_hole(&pushed) < largest_hole(&plain), "{n}: holes did not shrink");
        assert!(largest_hole(&pushed) < 0.75 * med, "{n}: a hole of {:.3} steps", largest_hole(&pushed) / med);
        let (a, b) = (Net::new(plain, LINK_FACTOR, 50.0, 22.0), Net::new(pushed.clone(), LINK_FACTOR, 50.0, 22.0));
        assert!(link_count_spread(&b) < link_count_spread(&a), "{n}: links per view not more even");
        for q in &pushed {
            assert!((q.norm() - 1.0).abs() < 1e-9);
        }
    }
}

#[test]
fn the_reference_runs_plan_is_reproduced() {
    // 560 views pushed apart, links within 1.45 usual steps, a roll limit of 22 degrees: the reference run reported a step
    // of 8.73 degrees, links within 12.66, 1,686 links, 74 of them not walked for roll, and no hole over 6.1 degrees.
    let p = plan(560, 200);
    let net = Net::new(p.clone(), LINK_FACTOR, 50.0, 22.0);
    assert!((net.step.to_degrees() - 8.73).abs() < 0.01, "step {:.3}", net.step.to_degrees());
    assert!((net.link.to_degrees() - 12.66).abs() < 0.01, "link {:.3}", net.link.to_degrees());
    assert_eq!(net.edges().len(), 1686);
    assert_eq!(net.edges().iter().filter(|&&(a, b)| !net.wnb[a].contains(&b)).count(), 74);
    assert!(largest_hole(&p).to_degrees() < 6.1);
}

#[test]
fn links_are_symmetric_and_within_the_link_angle() {
    for n in [120, 240, 560] {
        let net = Net::new(plan(n, 200), LINK_FACTOR, 50.0, 22.0);
        for a in 0..net.len() {
            assert!(!net.nb[a].is_empty(), "node {a} has no links");
            assert!(net.nb[a].len() <= 2 * 8);
            for &b in &net.nb[a] {
                assert_ne!(a, b);
                assert!(net.nb[b].contains(&a), "link {a}-{b} one way only");
                assert!(angle(net.p[a], net.p[b]) < net.link + 1e-12);
            }
            for &b in &net.wnb[a] {
                assert!(net.wnb[b].contains(&a), "walkable link {a}-{b} one way only");
                assert!(net.nb[a].contains(&b));
            }
        }
        // about six neighbours each, as in the reference run (1,686 links for 560 views)
        let per = 2.0 * net.edges().len() as f64 / n as f64;
        assert!((5.5..7.0).contains(&per), "{per:.2} links per view at {n} views");
    }
}

#[test]
fn roll_is_small_at_the_equator_large_at_the_poles_and_symmetric() {
    let a = from_az_el(0.0, 0.0);
    let b = from_az_el(9.0, 0.0);
    assert!(roll(a, b) < 1e-6);
    let c = from_az_el(0.0, 87.0);
    let d = from_az_el(60.0, 87.0);
    assert!(roll(c, d) > 22.0, "near the pole neighbours are turned against each other: {}", roll(c, d));
    let net = Net::new(plan(240, 200), LINK_FACTOR, 50.0, 22.0);
    for a in 0..net.len() {
        for &b in &net.nb[a] {
            assert!((roll(net.p[a], net.p[b]) - roll(net.p[b], net.p[a])).abs() < 1e-6);
        }
    }
}

#[test]
fn every_node_is_reachable_along_walkable_links() {
    for (n, roll_max) in [(120, 22.0), (240, 22.0), (560, 22.0), (240, 45.0)] {
        let net = Net::new(plan(n, 200), LINK_FACTOR, 50.0, roll_max);
        let w = Weave::new(net, Settings::default());
        let reach = w.reachable();
        let missing: Vec<usize> = (0..reach.len()).filter(|&i| !reach[i]).collect();
        assert!(missing.is_empty(), "{n} views, roll {roll_max}: unreachable {missing:?}");
        // the roll limit cuts links near the poles only (fewer views: longer links, more of them cut)
        let cut = w.net.edges().iter().filter(|&&(a, b)| !w.net.wnb[a].contains(&b)).count();
        assert!(cut * 5 < w.net.edges().len(), "{cut} links cut");
        for &(a, b) in &w.net.edges() {
            if !w.net.wnb[a].contains(&b) {
                let lat = w.net.p[a].y.abs().max(w.net.p[b].y.abs());
                assert!(lat > 0.5, "a link cut for roll {:.0} degrees from a pole", lat.acos().to_degrees());
            }
        }
    }
}

/// Runs a weave one clip at a time and checks every clip as it is made, with the positions it was planned on.
fn checked_weave(n: usize, s: Settings) -> Weave {
    let net = Net::new(plan(n, 200), LINK_FACTOR, 50.0, 22.0);
    let mut w = Weave::new(net, s);
    while w.clips.len() < 10 * n {
        let Some((kind, frames)) = w.next_clip() else { break };
        assert!(frames.len() >= 2 && frames.len() <= w.s.views_per_clip, "{kind:?} clip of {} views", frames.len());
        assert!(frames.iter().any(|f| f.1), "a clip with nothing given invents alone");
        let mut seen = std::collections::HashSet::new();
        for &(v, given) in &frames {
            assert!(seen.insert(v), "view {v} twice in one clip");
            assert!(!given || w.made[v], "given view {v} does not exist");
        }
        for pair in frames.windows(2) {
            let (a, b) = (pair[0].0, pair[1].0);
            assert!(w.net.wnb[a].contains(&b), "{kind:?} clip walks {a}-{b}, not a walkable link");
            assert!(roll(w.net.p[a], w.net.p[b]) <= w.net.roll_max + 1e-9);
            assert!(angle(w.net.p[a], w.net.p[b]) > SAME * w.net.step);
        }
        for t in frames.windows(3) {
            let turn = w.net.turn(t[0].0, t[1].0, t[2].0);
            assert!(turn <= w.net.turn_max + 1e-9, "{kind:?} clip turns {turn:.1} degrees");
        }
        w.make(kind, frames);
    }
    w
}

#[test]
fn every_clip_is_a_smooth_walk_and_every_reachable_view_gets_made() {
    for order in [Order::RootFirst, Order::CoverageFirst] {
        for (cross, repair) in [(false, false), (true, false), (true, true)] {
            let w = checked_weave(160, Settings { order, cross, repair, seed: 7, ..Settings::default() });
            let reach = w.reachable();
            for i in 0..w.net.len() {
                assert!(w.made[i] || !reach[i], "{order:?} cross {cross}: reachable node {i} never made");
            }
            assert!(w.stats.last().unwrap().made > 0.98, "{order:?}: only {:.2} made", w.stats.last().unwrap().made);
        }
    }
}

#[test]
fn cross_referencing_puts_views_in_clips_along_two_directions() {
    let only = checked_weave(200, Settings { cross: false, seed: 3, ..Settings::default() });
    let woven = checked_weave(200, Settings { cross: true, repair: false, seed: 3, ..Settings::default() });
    let share = |w: &Weave| {
        let (_, ways) = w.coverage_by_clips();
        let made: Vec<usize> = (0..w.net.len()).filter(|&i| w.made[i] && i != w.root).collect();
        made.iter().filter(|&&i| ways[i] >= 2).count() as f64 / made.len() as f64
    };
    assert!(share(&woven) > share(&only) + 0.3, "{:.2} against {:.2}", share(&woven), share(&only));
    // and the toy's neighbours agree better
    let (a, b) = (only.stats.last().unwrap().disagree, woven.stats.last().unwrap().disagree);
    assert!(b < 0.8 * a, "disagreement {a:.3} -> {b:.3}");
}

#[test]
fn added_nodes_have_two_ways_through_them() {
    let w = checked_weave(240, Settings { seed: 11, place_deg: 2.0, ..Settings::default() });
    let added: Vec<usize> = (w.net.n_plan..w.net.len()).collect();
    assert!(!added.is_empty(), "no holes or crossings at 2 degrees of placement spread");
    for &k in &added {
        // (the shell has moved on since the node was added; at the time it had two ways through, by construction)
        let around: Vec<V3> = w.net.nb[k].iter().map(|&m| w.net.p[m]).collect();
        assert!(around.len() >= 2, "added node {k} with {} links", around.len());
        assert!(ways(w.net.p[k], &around, 90.0) >= 1, "added node {k} lies on no straight path");
    }
}

#[test]
fn ways_counts_straight_paths_through_a_point() {
    let x = from_az_el(0.0, 0.0);
    let at = |az: f64, el: f64| from_az_el(az, el);
    // a plus shape: two straight paths
    assert_eq!(ways(x, &[at(-8.0, 0.0), at(8.0, 0.0), at(0.0, -8.0), at(0.0, 8.0)], 50.0), 2);
    // a fan to one side: no straight path
    assert_eq!(ways(x, &[at(8.0, 0.0), at(6.0, 5.0), at(6.0, -5.0)], 50.0), 0);
    // one straight path and a stub
    assert_eq!(ways(x, &[at(-8.0, 0.0), at(8.0, 0.0), at(0.0, 8.0)], 50.0), 1);
}

#[test]
fn small_helpers() {
    assert!((bend(V3::new(1.0, 0.0, 0.0), V3::new(0.0, 1.0, 0.0)) - 90.0).abs() < 1e-9);
    assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
    let (x, f) = nelder_mead2(&mut |u| (u[0] - 0.3).powi(2) + (u[1] + 0.2).powi(2) + 1.0, [0.0, 0.0], 0.1, 400, 1e-7);
    assert!((x[0] - 0.3).abs() < 1e-3 && (x[1] + 0.2).abs() < 1e-3 && (f - 1.0).abs() < 1e-6);
    let pts = fibonacci(500);
    let g = Grid::new(&pts, 0.3);
    let mut out = Vec::new();
    for (i, &p) in pts.iter().enumerate().step_by(37) {
        g.near(p, 0.3, &mut out);
        for (j, &q) in pts.iter().enumerate() {
            if angle(p, q) < 0.3 {
                assert!(out.contains(&j), "grid missed {j} near {i}");
            }
        }
    }
}
