//! Plain exports for the browser (no bindings generator): one call runs a weave, then the page reads a JSON summary
//! and typed buffers straight out of linear memory.
//!
//! Buffers (index: contents), with `steps` snapshots of `stride` nodes and `edges` links when recorded:
//!   0 positions, f32 x y z per node per step       1 flags, u8 per node per step (weave::FLAG_*)
//!   2 clips from the root, u8 (255: none)            3 the toy's mark per made view, f32 (NaN: not made)
//!   4 links, u32 pairs                               5 link state per step, u8 (0 absent, 1 not walkable,
//!   6 stats per step, f32 made, far, disagree, drift    2 not walked, 3 walked growing, 4 walked cross-referencing)
//!   7 clips: u32 kind, length, then nodes (high bit: given)

use crate::geom::median;
use crate::net::{nearest, plan, Net};
use crate::weave::{Kind, Order, Settings, Start, Weave};
use std::cell::RefCell;
use std::fmt::Write;

#[derive(Default)]
struct Out {
    summary: Vec<u8>,
    bufs: [Vec<u8>; 8],
}

thread_local! {
    static PLAN: RefCell<Option<(u32, u32, Vec<crate::geom::V3>)>> = const { RefCell::new(None) };
    static OUT: RefCell<Out> = RefCell::new(Out::default());
}

fn bytes_f32(v: impl Iterator<Item = f32>) -> Vec<u8> {
    v.flat_map(|x| x.to_le_bytes()).collect()
}

fn bytes_u32(v: impl Iterator<Item = u32>) -> Vec<u8> {
    v.flat_map(|x| x.to_le_bytes()).collect()
}

fn num(x: f64) -> String {
    if x.is_finite() {
        format!("{}", (x * 1e4).round() / 1e4)
    } else {
        "null".into()
    }
}

/// Run one weave. Returns the number of clips.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn weave(n: u32, push: u32, link_factor: f64, turn: f64, roll: f64, order: u32, cross: u32, start: u32, seed: u32, place: f64, record: u32) -> u32 {
    let n = n.clamp(20, 2000);
    let p = PLAN.with(|c| {
        let mut c = c.borrow_mut();
        match c.as_ref() {
            Some((cn, cp, p)) if *cn == n && *cp == push => p.clone(),
            _ => {
                let p = plan(n as usize, push as usize);
                *c = Some((n, push, p.clone()));
                p
            }
        }
    });
    let near: Vec<f64> = nearest(&p).iter().map(|a| a.to_degrees()).collect();
    let net = Net::new(p, link_factor, turn, roll);
    let s = Settings {
        order: if order == 1 { Order::CoverageFirst } else { Order::RootFirst },
        cross: cross != 0,
        repair: cross == 2,
        start: match start {
            0 => Start::Noise,
            2 => Start::Render,
            _ => Start::Existing,
        },
        seed: seed as u64,
        place_deg: place,
        record: record != 0,
        ..Settings::default()
    };
    let mut w = Weave::new(net, s);
    w.run();
    OUT.with(|o| *o.borrow_mut() = output(&w, &near));
    w.clips.len() as u32
}

fn output(w: &Weave, near: &[f64]) -> Out {
    let net = &w.net;
    let m = net.len();
    let steps = w.stats.len();
    let (count, ways) = w.coverage_by_clips();
    let made: Vec<usize> = (0..m).filter(|&i| w.made[i]).collect();
    let views: Vec<usize> = made.iter().copied().filter(|&i| i != w.root).collect();
    let per_view: Vec<f64> = views.iter().map(|&i| count[i] as f64).collect();
    let two_ways = views.iter().filter(|&&i| ways[i] >= 2).count() as f64 / views.len().max(1) as f64;
    let given: Vec<f64> = w.clips.iter().map(|c| c.frames.iter().filter(|f| f.1).count() as f64).collect();
    let given_grow: Vec<f64> = w.clips.iter().filter(|c| c.kind == Kind::Grow).map(|c| c.frames.iter().filter(|f| f.1).count() as f64).collect();
    let mean = |v: &[f64]| if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 };
    let kinds = |k: Kind| w.clips.iter().filter(|c| c.kind == k).count();
    let edges = net.edges();
    let unwalkable = edges.iter().filter(|&&(a, b)| !net.wnb[a].contains(&b)).count();
    let walked = edges.iter().filter(|&&(a, b)| w.walked.contains_key(&(a, b))).count();
    let reach = w.reachable();
    let first = |f: &dyn Fn(&crate::weave::Stats) -> bool| w.stats.iter().position(f).map(|k| k.to_string()).unwrap_or_else(|| "null".into());
    let last = w.stats.last().copied().unwrap_or_default();
    let mut j = String::new();
    let _ = write!(
        j,
        "{{\"views\":{},\"nodes\":{},\"root\":{},\"added_holes\":{},\"added_crossings\":{},\"refused\":{},\"snapped\":{},\
\"step_deg\":{},\"link_deg\":{},\"nearest_deg\":[{},{},{}],\"links\":{},\"links_unwalkable\":{},\"links_walked\":{},\
\"unreachable\":{},\"unmade\":{},\"clips\":{{\"grow\":{},\"cross\":{},\"repair\":{}}},\"clips_per_view\":[{},{},{}],\
\"given_per_clip\":{},\"given_per_grow\":{},\"two_ways\":{},\"far_half\":{},\"far_all\":{},\"all_made\":{},\
\"final\":{{\"disagree\":{},\"drift\":{}}},\"steps\":{},\"stride\":{},\"edges\":{},\"far_deg\":{}}}",
        net.n_plan,
        m,
        w.root,
        w.filled,
        w.crossed,
        w.refused,
        w.snapped,
        num(net.step.to_degrees()),
        num(net.link.to_degrees()),
        num(near.iter().copied().fold(f64::MAX, f64::min)),
        num(median(near)),
        num(near.iter().copied().fold(0.0, f64::max)),
        edges.len(),
        unwalkable,
        walked,
        reach.iter().filter(|&&r| !r).count(),
        m - made.len(),
        kinds(Kind::Grow),
        kinds(Kind::Cross),
        kinds(Kind::Repair),
        num(mean(&per_view)),
        num(per_view.iter().copied().fold(f64::MAX, f64::min).min(1e9)),
        num(per_view.iter().copied().fold(0.0, f64::max)),
        num(mean(&given)),
        num(mean(&given_grow)),
        num(two_ways),
        first(&|s| s.far >= 0.5),
        first(&|s| s.far >= 1.0),
        first(&|s| s.made >= 1.0),
        num(last.disagree),
        num(last.drift),
        if w.s.record { steps } else { 0 },
        m,
        w.history.edges.len(),
        crate::weave::FAR_DEG,
    );
    let mut out = Out { summary: j.into_bytes(), ..Out::default() };
    out.bufs[6] = bytes_f32(w.stats.iter().flat_map(|s| [s.made as f32, s.far as f32, s.disagree as f32, s.drift as f32]));
    // the clips as they were made (when recorded, named as the views stood at the time)
    let list: Vec<(Kind, &Vec<(usize, bool)>)> = if w.s.record { w.history.clip.iter().flatten().map(|(k, f)| (*k, f)).collect() } else { w.clips.iter().map(|c| (c.kind, &c.frames)).collect() };
    let mut clips = Vec::new();
    for (kind, frames) in list {
        clips.push(match kind {
            Kind::Grow => 0,
            Kind::Cross => 1,
            Kind::Repair => 2,
        });
        clips.push(frames.len() as u32);
        clips.extend(frames.iter().map(|&(v, g)| v as u32 | if g { 1 << 31 } else { 0 }));
    }
    out.bufs[7] = bytes_u32(clips.into_iter());
    if w.s.record {
        let h = &w.history;
        let e = h.edges.len();
        let mut pos = vec![0f32; steps * m * 3];
        let mut flags = vec![0u8; steps * m];
        let mut depth = vec![255u8; steps * m];
        let mut mark = vec![f32::NAN; steps * m];
        let mut state = vec![0u8; steps * e];
        for k in 0..steps {
            let n = h.flags[k].len();
            pos[k * m * 3..k * m * 3 + n * 3].copy_from_slice(&h.pos[k]);
            flags[k * m..k * m + n].copy_from_slice(&h.flags[k]);
            depth[k * m..k * m + n].copy_from_slice(&h.depth[k]);
            mark[k * m..k * m + n].copy_from_slice(&h.mark[k]);
            state[k * e..k * e + h.edge_state[k].len()].copy_from_slice(&h.edge_state[k]);
        }
        out.bufs[0] = bytes_f32(pos.into_iter());
        out.bufs[1] = flags;
        out.bufs[2] = depth;
        out.bufs[3] = bytes_f32(mark.into_iter());
        out.bufs[4] = bytes_u32(h.edges.iter().flat_map(|&(a, b)| [a as u32, b as u32]));
        out.bufs[5] = state;
    }
    out
}

#[no_mangle]
pub extern "C" fn summary_ptr() -> *const u8 {
    OUT.with(|o| o.borrow().summary.as_ptr())
}

#[no_mangle]
pub extern "C" fn summary_len() -> u32 {
    OUT.with(|o| o.borrow().summary.len() as u32)
}

#[no_mangle]
pub extern "C" fn buf_ptr(i: u32) -> *const u8 {
    OUT.with(|o| o.borrow().bufs.get(i as usize).map(|b| b.as_ptr()).unwrap_or(std::ptr::null()))
}

#[no_mangle]
pub extern "C" fn buf_len(i: u32) -> u32 {
    OUT.with(|o| o.borrow().bufs.get(i as usize).map(|b| b.len() as u32).unwrap_or(0))
}

/// The summary of the last run as a string (for native callers and tests).
pub fn last_summary() -> String {
    OUT.with(|o| String::from_utf8_lossy(&o.borrow().summary).into_owned())
}
