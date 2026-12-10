//! Plain exports for the run's page (web/run/): the state lives in linear memory between calls; JSON goes in through
//! `run_in` and comes out through `run_out_*`; the GPU's pictures go in through `run_pic`.
//!
//!   run_setup()      IN: {settings, stub, seed}             the start event, and the stub's settings kept
//!   run_seq()        the folded state's event count (-1: none), so the page knows when to load its state
//!   run_load()       IN: a state (state.json's), or null
//!   run_reduce()     IN: an event; OUT: the state after it (0) or the error (-1)
//!   run_next()       OUT: {step, event | cams, ...}: what to do next; an event to commit as it is, or cameras to draw
//!   run_pic(i, n)    room for picture i (RGBA), n bytes
//!   run_observe()    OUT: the clip's event from the pictures drawn
//!   run_agree(i)     outline overlap of picture i with the CPU's drawing of the same camera
//!   run_out_views()  OUT: out/views.json

use super::object;
use super::stub::{Drawn, Stub};
use super::{plan_event, reduce, start_event, stop_event, store, Planned, RunState, Settings, Step};
use crate::json::Json;
use std::cell::RefCell;

#[derive(Default)]
struct Run {
    state: Option<RunState>,
    stub: Stub,
    settings: Settings,
    seed: u64,
    pending: Option<(Planned, Vec<Drawn>)>,
    pics: Vec<Vec<u8>>,
    input: Vec<u8>,
    out: Vec<u8>,
}

thread_local! {
    static RUN: RefCell<Run> = RefCell::new(Run::default());
}

fn input() -> Result<Json, String> {
    RUN.with(|r| Json::parse(std::str::from_utf8(&r.borrow().input).map_err(|e| e.to_string())?))
}

fn out(s: String) {
    RUN.with(|r| r.borrow_mut().out = s.into_bytes());
}

fn done(res: Result<String, String>) -> i32 {
    match res {
        Ok(s) => {
            out(s);
            0
        }
        Err(e) => {
            out(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn run_in(n: u32) -> *mut u8 {
    RUN.with(|r| {
        let mut r = r.borrow_mut();
        r.input = vec![0; n as usize];
        r.input.as_mut_ptr()
    })
}

#[no_mangle]
pub extern "C" fn run_out_ptr() -> *const u8 {
    RUN.with(|r| r.borrow().out.as_ptr())
}

#[no_mangle]
pub extern "C" fn run_out_len() -> u32 {
    RUN.with(|r| r.borrow().out.len() as u32)
}

fn stub_from(j: &Json) -> Stub {
    let mut s = Stub::default();
    let f = |k: &str| j.get(k).and_then(|x| x.f64());
    s.w = f("w").map_or(s.w, |x| x as usize);
    s.h = f("h").map_or(s.h, |x| x as usize);
    s.noise = f("noise").unwrap_or(s.noise);
    s.drift_deg = f("drift_deg").unwrap_or(s.drift_deg);
    s.bad_rate = f("bad_rate").unwrap_or(s.bad_rate);
    s.fail = j.get("fail").map(|a| a.arr()).unwrap_or(&[]).iter().map(|e| (e.arr()[0].i64().unwrap_or(0) as usize, e.arr()[1].i64().unwrap_or(0) as usize)).collect();
    s
}

#[no_mangle]
pub extern "C" fn run_setup() -> i32 {
    done((|| {
        let j = input()?;
        let settings = Settings::from_json(j.get("settings").unwrap_or(&Json::Null));
        let seed = j.get("seed").and_then(|x| x.i64()).unwrap_or(7) as u64;
        let stub = stub_from(j.get("stub").unwrap_or(&Json::Null));
        let ev = start_event(&settings, seed);
        RUN.with(|r| {
            let mut r = r.borrow_mut();
            r.settings = settings;
            r.stub = stub;
            r.seed = seed;
        });
        Ok(ev.dump())
    })())
}

#[no_mangle]
pub extern "C" fn run_seq() -> f64 {
    RUN.with(|r| r.borrow().state.as_ref().map_or(-1.0, |s| s.seq as f64))
}

#[no_mangle]
pub extern "C" fn run_load() -> i32 {
    done((|| {
        let j = input()?;
        let st = if j.get("format").is_some() { Some(RunState::from_json(&j)?) } else { None };
        RUN.with(|r| r.borrow_mut().state = st);
        Ok("ok".into())
    })())
}

#[no_mangle]
pub extern "C" fn run_reduce() -> i32 {
    done((|| {
        let ev = input()?;
        let st = RUN.with(|r| r.borrow_mut().state.take());
        let next = reduce(st, &ev)?;
        let j = next.to_json().dump();
        RUN.with(|r| {
            let mut r = r.borrow_mut();
            r.state = Some(next);
            r.pending = None;
        });
        Ok(j)
    })())
}

fn cams_json(d: &[Drawn]) -> Json {
    Json::Arr(
        d.iter()
            .map(|c| {
                Json::Obj(vec![
                    ("view".into(), Json::Str(c.view.clone())),
                    ("pose".into(), Json::from_f64s(&c.pose[..3].iter().flatten().copied().collect::<Vec<_>>())),
                    ("k".into(), Json::from_f64s(&[c.k[0][0], c.k[1][1], c.k[0][2], c.k[1][2]])),
                    ("seed".into(), Json::Int(c.seed as i64)),
                ])
            })
            .collect(),
    )
}

#[no_mangle]
pub extern "C" fn run_next() -> i32 {
    done(RUN.with(|r| {
        let mut r = r.borrow_mut();
        let r = &mut *r;
        let Some(st) = &r.state else { return Err("no state: commit the start event first".into()) };
        let step = st.next();
        let (kind, ev): (&str, Option<Json>) = match &step {
            Step::Done => ("done", None),
            Step::Paused(_) => ("paused", None),
            Step::Start => ("start", Some(start_event(&r.settings, r.seed))),
            Step::Plan(p) => ("plan", Some(plan_event(p))),
            Step::Stop(why) => ("stop", Some(stop_event(why))),
            Step::Fit { fresh, last } => ("fit", Some(r.stub.fit(st, *fresh, *last))),
            Step::KFold => ("kfold", Some(r.stub.kfold(st))),
            Step::Clip(p) => match r.stub.fails(st) {
                Some(why) => ("clip", Some(r.stub.failed(p, &why))),
                None => ("clip", None),
            },
        };
        let mut o = vec![("step".to_string(), Json::Str(kind.into())), ("seq".into(), Json::Int(st.seq as i64)), ("clips".into(), Json::Int(st.clips as i64))];
        if let Step::Paused(why) = &step {
            o.push(("why".into(), Json::Str(why.clone())));
        }
        if let Some(ev) = ev {
            o.push(("event".into(), ev));
        } else if let Step::Clip(p) = &step {
            let drawn = r.stub.cameras(st, p);
            o.push(("clip".into(), Json::Str(p.name.clone())));
            o.push(("w".into(), Json::Int(r.stub.w as i64)));
            o.push(("h".into(), Json::Int(r.stub.h as i64)));
            o.push(("noise".into(), Json::Float(r.stub.noise)));
            o.push(("cams".into(), cams_json(&drawn)));
            o.push(("object".into(), Json::Arr(r.stub.object(st).iter().map(|b| Json::from_f64s(&[b.c.x, b.c.y, b.c.z, b.r.x, b.r.y, b.r.z, b.rgb[0], b.rgb[1], b.rgb[2]])).collect())));
            r.pics = vec![Vec::new(); drawn.len()];
            r.pending = Some((p.clone(), drawn));
        }
        let (cov, far) = st.coverage();
        o.push(("coverage".into(), Json::Float(cov)));
        o.push(("farthest".into(), Json::Float(far)));
        o.push(("stopped".into(), st.stopped.clone().map_or(Json::Null, Json::Str)));
        Ok(Json::Obj(o).dump())
    }))
}

#[no_mangle]
pub extern "C" fn run_pic(i: u32, n: u32) -> *mut u8 {
    RUN.with(|r| {
        let mut r = r.borrow_mut();
        let i = i as usize;
        if r.pics.len() <= i {
            r.pics.resize(i + 1, Vec::new());
        }
        r.pics[i] = vec![0; n as usize];
        r.pics[i].as_mut_ptr()
    })
}

#[no_mangle]
pub extern "C" fn run_observe() -> i32 {
    done(RUN.with(|r| {
        let r = r.borrow();
        let (Some(st), Some((p, drawn))) = (&r.state, &r.pending) else { return Err("no clip to observe".into()) };
        let n = r.stub.w * r.stub.h * 4;
        if r.pics.len() != drawn.len() || r.pics.iter().any(|x| x.len() != n) {
            return Err("pictures missing".into());
        }
        Ok(r.stub.observe(st, p, drawn, &r.pics).dump())
    }))
}

#[no_mangle]
pub extern "C" fn run_agree(i: u32) -> f64 {
    RUN.with(|r| {
        let r = r.borrow();
        let (Some(st), Some((_, drawn))) = (&r.state, &r.pending) else { return -1.0 };
        let Some(d) = drawn.get(i as usize) else { return -1.0 };
        let cpu = r.stub.render(&r.stub.object(st), d);
        object::iou(&object::mask_of(&cpu), &object::mask_of(&r.pics[i as usize]))
    })
}

#[no_mangle]
pub extern "C" fn run_out_views() -> i32 {
    done(RUN.with(|r| r.borrow().state.as_ref().map(|s| store::out_views(s).dump()).ok_or_else(|| "no state".to_string())))
}
