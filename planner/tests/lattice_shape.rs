//! Property tests of the lattice (spacing, voids, the ring's row, the grid, holes, crossings, snapping) and the
//! framing, on small synthetic lattices: no c5 data.

use splatweave_planner::json::Json;
use splatweave_planner::lattice::frame::{self, look_at, Slot};
use splatweave_planner::lattice::orbit::{ClipRec, Pic};
use splatweave_planner::lattice::shape::plan;
use splatweave_planner::lattice::{deg, Config, Net, V3};

const N: usize = 240;

fn hero(el: f64) -> ([[f64; 4]; 4], [[f64; 3]; 3]) {
    let target = V3::new(0.0, 0.6, 0.0);
    let e = el.to_radians();
    (look_at(target + V3::new(0.0, e.sin(), e.cos()) * 9.0, target, V3::new(0.0, 1.0, 0.0)), [[1500.0, 0.0, 640.0], [0.0, 1500.0, 360.0], [0.0, 0.0, 1.0]])
}

/// A planned lattice of N nodes with the root picture at `el` degrees up, the general prior scaled to its spacing.
fn planned(el: f64) -> (Net, f64) {
    let (hp, hk) = hero(el);
    let (o, _) = plan(&Config::default(), N, 300, hp, hk, 0.6);
    let step = o.nearest_median.unwrap();
    (Net::new(o, Config::default().scaled_to(step)).unwrap(), step)
}

/// The nearest other node (the root picture is not a node: the plan does not space round it, c5's neither).
fn nearest(net: &Net, i: usize) -> f64 {
    net.names.iter().filter(|&&j| j != i).map(|&j| deg(net.p[i], net.p[j])).fold(f64::MAX, f64::min)
}

/// A view made at node i where it was asked for (its camera placed exactly there).
fn make(net: &mut Net, i: usize, t: f64) {
    let v = net.o.views[i].clone();
    let rec = Json::Obj(vec![
        ("dir".into(), Json::from_f64s(&[v.dir.x, v.dir.y, v.dir.z])),
        ("distance".into(), Json::Float(9.0)),
        ("overlap".into(), Json::Float(0.99)),
        ("K".into(), Json::Arr(v.k.iter().map(|r| Json::from_f64s(r)).collect())),
        ("pose".into(), Json::Arr(v.pose.iter().map(|r| Json::from_f64s(r)).collect())),
    ]);
    net.o.set_fitted(i, rec);
    net.o.asked[i] = Some(v.dir);
    net.o.pool[i] = Some(Pic::at(t));
}

#[test]
fn plan_is_even_and_linked() {
    let (net, step) = planned(10.0);
    let near: Vec<f64> = net.names.iter().map(|&i| nearest(&net, i)).collect();
    let (lo, hi) = (near.iter().copied().fold(f64::MAX, f64::min), near.iter().copied().fold(f64::MIN, f64::max));
    let links: Vec<usize> = net.names.iter().map(|&i| net.o.views[i].nb.len()).collect();
    let void = net.voids(Some(0.0)).first().map(|v| v.1).unwrap();
    println!("step {step:.2}: nearest {lo:.2} to {hi:.2}, links {} to {}, largest void {void:.2}", links.iter().min().unwrap(), links.iter().max().unwrap());
    assert!(lo > 0.8 * step && hi < 1.2 * step, "spacing uneven");
    assert!(*links.iter().min().unwrap() >= 4, "a node with fewer than 4 links");
    assert!(void < 0.75 * step, "a void of {void:.2} in the plan");
    for &i in &net.names {
        for &j in &net.o.views[i].nb {
            assert!(deg(net.p[i], net.p[j]) < net.cfg.shell.link);
        }
    }
}

/// Nodes round a direction moved onto their outer neighbours: a void there.
fn hole(net: &mut Net, at: V3, reach: f64) -> usize {
    let inside: Vec<usize> = net.names.iter().copied().filter(|&i| deg(net.p[i], at) < reach).collect();
    for &i in &inside {
        let d = net.p[i];
        let away = (d - at * d.dot(at)).unit();
        let x = (at * (reach * 1.15).to_radians().cos() + away * (reach * 1.15).to_radians().sin()).unit();
        let nb = net.o.views[i].nb.clone();
        net.place(i, x, &nb);
    }
    net.links();
    inside.len()
}

#[test]
fn voids_found_and_relax_closes_them() {
    let (mut net, step) = planned(10.0);
    let at = V3::new(0.6, 0.5, -0.62).unit();
    let moved = hole(&mut net, at, 1.6 * step);
    let before = net.voids(None);
    println!("moved {moved}; voids over {:.2}: {:?}", net.cfg.relax_deg, before.iter().map(|v| (deg(v.0, at), v.1)).collect::<Vec<_>>());
    assert!(!before.is_empty() && deg(before[0].0, at) < step, "the hole is not the largest void");
    let log = net.relax("t");
    let after = net.voids(None);
    let near: f64 = net.names.iter().map(|&i| nearest(&net, i)).fold(f64::MAX, f64::min);
    println!("relax: {} entries; voids after {:?}; nearest pair {near:.2}", log.len(), after.iter().map(|v| v.1).collect::<Vec<_>>());
    assert!(after.is_empty(), "voids left after relax");
    assert!(near > 0.5 * step, "relax crowded two nodes");
}

#[test]
fn ring_row_is_level_and_even() {
    let (mut net, step) = planned(10.0);
    let log = net.level_ring("t");
    let up = net.p[net.hero].y.asin().to_degrees();
    let mut ring: Vec<usize> = std::iter::once(net.hero).chain(net.names.iter().copied().filter(|&i| net.o.views[i].ring)).collect();
    let az = |i: usize| net.p[i].x.atan2(net.p[i].z);
    ring.sort_by(|&a, &b| az(a).total_cmp(&az(b)));
    let gaps: Vec<f64> = (0..ring.len()).map(|k| deg(net.p[ring[k]], net.p[ring[(k + 1) % ring.len()]])).collect();
    let heights: Vec<f64> = ring.iter().map(|&i| net.p[i].y.asin().to_degrees() - up).collect();
    println!("ring of {} ({} log entries): steps {:.2} to {:.2}, heights within {:.3}", ring.len(), log.len(), gaps.iter().copied().fold(f64::MAX, f64::min), gaps.iter().copied().fold(f64::MIN, f64::max), heights.iter().map(|h| h.abs()).fold(0.0, f64::max));
    // (each node is planned where the shell, carried by neighbours placed a moment before, puts it: c5's ring stands
    // 3.4 to 7.4 degrees up round a root at 5, its made views included)
    assert!(heights.iter().all(|h| h.abs() < 1.0), "the ring is not level");
    let mean = 360.0 / ring.len() as f64 * up.to_radians().cos();
    assert!(gaps.iter().all(|g| (g / mean - 1.0).abs() < 0.05), "the ring's steps are uneven");
    assert!((mean / step - 1.0).abs() < 0.2, "the ring's step is not the lattice's");
    let near: f64 = net.names.iter().map(|&i| nearest(&net, i)).fold(f64::MAX, f64::min);
    assert!(near > 0.4 * step, "a node crowded next to the ring ({near:.2})");
    assert!(net.level_ring("t").is_empty(), "the ring is made once");
}

#[test]
fn grid_rows_stand_a_step_apart() {
    let (mut net, _) = planned(10.0);
    net.level_ring("t");
    net.level_grid("t");
    let (up, down, _) = net.cfg.choose.arms.unwrap();
    let e0 = net.p[net.hero].y.asin();
    let ring = 1 + net.names.iter().filter(|&&i| net.o.views[i].ring).count();
    let grid: Vec<usize> = net.names.iter().copied().filter(|&i| net.o.views[i].grid.is_some_and(|g| g.0 != 0)).collect();
    assert_eq!(grid.len(), ring * (up + down) as usize, "one node per row and column");
    let ring_step = {
        let r: Vec<usize> = net.names.iter().copied().filter(|&i| net.o.views[i].grid.is_some_and(|g| g.0 == 0 && g.1 == 1)).collect();
        deg(net.p[r[0]], net.p[net.hero]).to_radians()
    };
    let worst = grid.iter().map(|&i| (net.p[i].y.asin() - (e0 + net.o.views[i].grid.unwrap().0 as f64 * ring_step)).abs().to_degrees()).fold(0.0, f64::max);
    println!("grid of {} nodes off their rows by at most {worst:.3} degrees", grid.len());
    assert!(worst < 1.5, "grid rows off by {worst}"); // (c5's rows: within 1.4 degrees)
    for &i in &grid {
        let mine = net.o.views[i].nb.iter().filter(|&&j| net.o.views[j].grid.is_some()).count();
        assert!((2..=6).contains(&mine), "a grid node with {mine} grid links");
    }
}

#[test]
fn fill_puts_a_node_in_a_settled_hole() {
    let (mut net, step) = planned(10.0);
    let at = V3::new(-0.3, 0.3, -0.9).unit();
    hole(&mut net, at, 1.3 * step);
    for i in net.names.clone() {
        make(&mut net, i, 1.0);
    }
    net.links();
    let before = net.o.views.len();
    let log = net.fill(6, "t");
    println!("fill: {:?}", log.iter().map(|e| e.dump()).collect::<Vec<_>>());
    assert!(net.o.views.len() > before, "no node added");
    let new = before;
    assert!(deg(net.p[new], at) < 1.3 * step, "the node is not in the hole");
    assert!(nearest(&net, new) >= net.cfg.shell.gap - 1.5, "the node crowds a view");
    assert!(net.ways(net.p[new], &net.o.views[new].nb.iter().map(|&j| net.p[j]).collect::<Vec<_>>()) >= 2);
}

#[test]
fn crossings_get_clear_nodes() {
    let (mut net, _) = planned(10.0);
    for i in net.names.clone() {
        make(&mut net, i, 1.0);
    }
    net.links();
    // the plan's links make triangles; a link between the far corners of the two triangles on a link a b crosses it
    let a = net.names[120];
    let mut made = 0;
    for &b in &net.o.views[a].nb.clone() {
        let m = (net.p[a] + net.p[b]).unit();
        let n = net.p[a].cross(net.p[b]);
        let apex = |side: f64| net.o.views[a].nb.iter().copied().filter(|&q| q != b && net.o.views[b].nb.contains(&q) && net.p[q].dot(n) * side > 0.0).min_by(|&x, &y| deg(net.p[x], m).total_cmp(&deg(net.p[y], m)));
        if let (Some(c), Some(d)) = (apex(1.0), apex(-1.0)) {
            if !net.o.views[c].nb.contains(&d) {
                net.o.views[c].nb.push(d);
                net.o.views[d].nb.push(c);
                made += 1;
                break;
            }
        }
    }
    assert_eq!(made, 1, "no link to cross");
    net.links();
    // (here the crossing is 5.1 degrees from the nearest view: no node where more room is asked, one where less)
    let mut tight = net.clone();
    tight.cfg.shell.clear = 0.45 * tight.o.nearest_median.unwrap();
    assert!(tight.cross_nodes(8, "t").is_empty(), "a crossing node without room");
    net.cfg.shell.clear = 0.3 * net.o.nearest_median.unwrap();
    let before = net.o.views.len();
    let log = net.cross_nodes(8, "t");
    let added: Vec<usize> = (before..net.o.views.len()).collect();
    println!("{} crossings got a node", added.len());
    assert!(!added.is_empty(), "the crossing got no node");
    for &i in &added {
        let others = net.names.iter().filter(|&&j| j != i && j < before).map(|&j| deg(net.p[i], net.p[j])).fold(f64::MAX, f64::min);
        assert!(others >= net.cfg.shell.clear - 1e-9, "a crossing node {others:.2} from a view");
        assert_eq!(net.o.views[i].nb.len(), 4);
    }
    assert_eq!(log.iter().filter(|e| e.get("added").is_some()).count(), added.len());
}

#[test]
fn snap_moves_drops_and_keeps() {
    let (mut net, step) = planned(10.0);
    let names = net.names.clone();
    // a: its camera landed on a free node b
    let a = names[100];
    let b = *net.o.views[a].nb.iter().find(|&&j| deg(net.p[a], net.p[j]) > 0.9 * step).unwrap();
    make(&mut net, a, 1.0);
    let bd = net.p[b];
    net.o.fitted_mut(a).unwrap().set("dir", Json::from_f64s(&[bd.x, bd.y, bd.z]));
    // c: a bad fit (overlap low): dropped, and its frame in the clip marked
    let c = names[30];
    make(&mut net, c, 1.0);
    net.o.fitted_mut(c).unwrap().set("overlap", Json::Float(0.5));
    // d: drawn 40% larger than its neighbours (shell by size): dropped
    let d = names[170];
    for &j in &net.o.views[d].nb.clone() {
        make(&mut net, j, 1.0);
    }
    make(&mut net, d, 1.0);
    let k = net.o.views[d].k[0][0] * 1.4;
    net.o.fitted_mut(d).unwrap().set("K", Json::Arr(vec![Json::from_f64s(&[k, 0.0, 640.0]), Json::from_f64s(&[0.0, k, 360.0]), Json::from_f64s(&[0.0, 0.0, 1.0])]));
    net.o.clips.push(ClipRec { name: "grow-000".into(), frames: vec![(net.name(c).into(), false), (net.name(a).into(), false)], done: Some(1.0), extra: Json::Null });
    net.links();
    let s = net.snap("t");
    println!("{s:?}");
    assert_eq!(s.moved, vec![(net.name(a).to_string(), net.name(b).to_string())]);
    assert!(net.here(b) && !net.here(a));
    assert!(s.dropped.contains(&net.name(c).to_string()) && s.dropped.contains(&net.name(d).to_string()));
    assert_eq!(net.o.clips[0].frames[0].0, format!("~{}", net.name(c)));
    assert_eq!(net.o.clips[0].frames[1].0, net.name(b));
    // dropped twice: the third picture stays, doubtful
    for t in 2..4 {
        make(&mut net, c, t as f64);
        net.o.fitted_mut(c).unwrap().set("overlap", Json::Float(0.5));
        net.links();
        let s = net.snap("t");
        if t < 3 {
            assert!(s.dropped.contains(&net.name(c).to_string()), "drop {t}");
        } else {
            assert_eq!(s.kept, vec![net.name(c).to_string()]);
            assert!(net.doubt[c]);
        }
    }
}

#[test]
fn framing_keeps_the_object_inside() {
    let cfg = Config::default();
    let target = V3::new(0.0, 0.6, 0.0);
    let (pose, k) = frame::sphere_view(&cfg, V3::new(0.3, 0.2, 0.9).unit(), target, None, None, 1500.0 / 9.0);
    let mut pts = Vec::new();
    for i in 0..400 {
        let t = i as f64 * 0.37;
        pts.push(V3::new(2.2 * t.sin(), 0.6 + 0.7 * (1.3 * t).cos(), 0.9 * (0.7 * t).sin() + 0.8));
    }
    let (k2, kept) = frame::keep_inside(&cfg, &pose, &k, &[&pts], None, 0.0, 0.0);
    let px: Vec<(f64, f64)> = pts.iter().map(|&x| frame::to_camera(&pose, x)).map(|q| (k2[0][0] * q.x / q.z + k2[0][2], k2[1][1] * q.y / q.z + k2[1][2])).collect();
    let xs: Vec<f64> = px.iter().map(|p| p.0).collect();
    let ys: Vec<f64> = px.iter().map(|p| p.1).collect();
    let (l, r) = (frame::percentile(&xs, 0.1), frame::percentile(&xs, 99.9));
    let (t, b) = (frame::percentile(&ys, 0.1), frame::percentile(&ys, 99.9));
    let m = cfg.framing.margin;
    println!("{kept:?}: box x {l:.1}..{r:.1}, y {t:.1}..{b:.1}");
    assert!(kept.shrink <= 1.0);
    assert!(((l + r) / 2.0 - 640.0).abs() < 1e-6 && ((t + b) / 2.0 - 360.0).abs() < 1e-6, "not in the middle");
    assert!(l >= 1280.0 * m - 1e-6 && t >= 720.0 * m - 1e-6, "margin not kept");
    assert!((l - 1280.0 * m).abs() < 1e-6 || (t - 720.0 * m).abs() < 1e-6 || kept.shrink == 1.0, "shrunk more than needed");
    // the climb margin: a camera above its given pictures gets more room at the top
    let low = frame::sphere_view(&cfg, V3::new(0.0, 0.1, 1.0).unit(), target, None, None, 1500.0 / 9.0).0;
    let high = frame::sphere_view(&cfg, V3::new(0.0, 0.6, 0.8).unit(), target, None, None, 1500.0 / 9.0).0;
    let (top, bottom) = frame::climb_margin(&cfg, &high, target, &[low]);
    assert!(top > 0.0 && bottom == 0.0);
    // the edge check
    let (w, h) = (64, 36);
    let mut mask = vec![false; w * h];
    for y in 10..20 {
        for x in 2..30 {
            mask[y * w + x] = true;
        }
    }
    let e = frame::edge_of(&mask, w, h);
    assert_eq!(e.margin, 2);
    assert_eq!(e.c, Some(100.0 * (16.0 - 32.0) / 64.0));
}

#[test]
fn climb_ask_reaches_further_from_one_picture() {
    let cfg = Config::default();
    let pos = [V3::new(0.0, 0.0, 9.0), V3::new(0.0, 1.5, 8.9), V3::new(0.0, 3.0, 8.5)];
    let at = |v: usize, _: bool| pos[v];
    let (slots, climbed) = frame::slots(&cfg, &[(0, true), (1, false), (2, false)], &at);
    assert_eq!(slots.len(), 1 + 2 * (cfg.frame.between + 1));
    let c = climbed.expect("a climb from one picture is asked further");
    let Slot::At(last) = slots.last().unwrap() else { panic!() };
    let up = (last.y / last.norm()).asin().to_degrees();
    assert!((up - c.guides_to_deg).abs() < 1e-9 && up > c.to_deg);
    let (_, none) = frame::slots(&cfg, &[(0, true), (1, false), (2, true)], &at);
    assert!(none.is_none(), "between two held pictures the guides are left alone");
}

/// Every link held by both its ends (a link one end lists and the other not: c5 crashed in cross on three, Dec 8).
fn one_sided(net: &Net) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for &a in &net.names {
        for &b in &net.o.views[a].nb {
            if b != net.hero && !net.o.views[b].nb.contains(&a) {
                out.push((net.name(a).to_string(), net.name(b).to_string()));
            }
        }
    }
    out
}

#[test]
fn links_stay_two_sided() {
    // relinking where more than 8 nodes are in reach (the plan's rule takes each node's 8 nearest, which is not
    // symmetric: c5's grid top row had 9-10 in reach, so a node above listed it as its 7th, and it did not list the node)
    let (mut net, _) = planned(10.0);
    assert_eq!(one_sided(&net), vec![], "the plan");
    let link = net.cfg.shell.link;
    net.cfg.shell.link = 1.6 * link;
    let all = net.names.iter().copied().collect();
    net.relink(&all);
    let crowded = net.names.iter().filter(|&&i| net.names.iter().filter(|&&j| j != i && deg(net.p[i], net.p[j]) < net.cfg.shell.link).count() > 8).count();
    println!("{crowded} nodes with more than 8 in reach");
    assert!(crowded > 0);
    assert_eq!(one_sided(&net), vec![], "relink where more than 8 are in reach");
    net.cfg.shell.link = link;
    net.relink(&all);
    // and through the shell's own steps
    net.level_ring("t");
    assert_eq!(one_sided(&net), vec![], "level_ring");
    net.level_grid("t");
    assert_eq!(one_sided(&net), vec![], "level_grid");
    net.relax("t");
    assert_eq!(one_sided(&net), vec![], "relax");
    net.fill(6, "t");
    net.cross_nodes(8, "t");
    assert_eq!(one_sided(&net), vec![], "fill and cross");
}
