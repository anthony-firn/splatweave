//! The phase 3 test on c5's frames (read-only, from SPLATWEAVE_C5). Features and matches are cached outside the
//! repository (SPLATWEAVE_CAMERAS_CACHE), so a rerun only adds what is new.
//!
//!   c5 features [--frames 574] [--threads 4]
//!   c5 solve    [--frames 574] [--subset K] [--threads 4] [--out FILE]   the joint re-solve from the current cameras
//!   c5 place    [--frames 574] [--every 12] [--threads 4]                hidden known cameras placed again
//!   c5 scratch  [--frames 574] [--subset K] [--threads 4]                the from-scratch mapper (several models)
//!   c5 parity   --dir FOLDER/data --gpu CACHE [--cpu-cache CACHE]       (test) a page's GPU features against the CPU's
//!   c5 subset   --subset K --dir DIR                                     the browser check's frames (links, manifest)
//!   c5 stream   --dir DIR [--batch 4] [--out FILE] [--perturb-seeds 1,2,3 [--jitter .001 --drop 0 --flip 0]]
//!                                                                        that subset through the streamed session, natively
//!   c5 perturb  --dir FOLDER/data --from CACHE --to CACHE --seed N [--jitter --drop --flip]
//!                                                                        (test) cached features changed as stream's
//!
//! With orbit/frames.json in SPLATWEAVE_C5 (a copy of c5's files pinned for a gate), the frames are those it lists.
//!
//! The frames are c5's world.json frames in the order their pictures were written, the first --frames of them (574:
//! the frames of c5's last full solve; the clip placed after it is left out).

use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde_json::{json, Value};
use splatweave_cameras::session;
use splatweave_cameras::geom::Cam;
use splatweave_cameras::mapper;
use splatweave_cameras::math::{self, V3};
use splatweave_cameras::matching::{self, clip_of, MatchOptions};
use splatweave_cameras::pipeline::{self, PairMatches, SolveOptions};
use splatweave_cameras::place;
use splatweave_cameras::shell;
use splatweave_cameras::sift::{Features, SiftOptions};
use splatweave_cameras::twoview::TwoViewOptions;

const FEAT_VERSION: &str = "feat-v1";
const MATCH_VERSION: &str = "match-v1.bin";

struct Args {
    cmd: String,
    kv: HashMap<String, String>,
}

impl Args {
    fn get(&self, k: &str) -> Option<&str> {
        self.kv.get(k).map(|s| s.as_str())
    }
    fn num(&self, k: &str, d: usize) -> usize {
        self.get(k).map_or(d, |v| v.parse().expect("number"))
    }
}

fn args() -> Args {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let cmd = a.first().cloned().unwrap_or_default();
    let mut kv = HashMap::new();
    let mut i = 1;
    while i < a.len() {
        let k = a[i].trim_start_matches("--").to_string();
        let v = a.get(i + 1).cloned().unwrap_or_default();
        kv.insert(k, v);
        i += 2;
    }
    Args { cmd, kv }
}

struct C5 {
    orbit: PathBuf,
    names: Vec<String>,
    world: Vec<Option<Cam>>,
    keep: Vec<Option<f64>>,
    held: Option<f64>,
    target: V3,
    views: Vec<usize>,
    left_out: Vec<String>,
    /// c5's own re-solve of the same frames: its views' move against the world (median, p90, percent), the gate's
    /// bounds (its repeatability; NOTES.md)
    repeat: Option<(f64, f64)>,
}

fn picture(orbit: &Path, n: &str) -> PathBuf {
    if n == "hero" {
        return orbit.join("given/hero.png");
    }
    let (c, f) = n.rsplit_once('_').unwrap();
    orbit.join("clips").join(c).join("frames").join(format!("{f}.png"))
}

fn outline(orbit: &Path, n: &str) -> PathBuf {
    orbit.join("alpha").join(format!("{n}.png"))
}

fn read_json(p: &Path) -> Value {
    serde_json::from_slice(&fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))).unwrap()
}

fn mat<const R: usize, const C: usize>(v: &Value) -> [[f64; C]; R] {
    let mut m = [[0.0; C]; R];
    for r in 0..R {
        for c in 0..C {
            m[r][c] = v[r][c].as_f64().unwrap();
        }
    }
    m
}

fn load(count: usize) -> C5 {
    let root = std::env::var("SPLATWEAVE_C5").unwrap_or_else(|_| format!("{}/data/splatweave-c5", std::env::var("HOME").unwrap_or_default()));
    let orbit = PathBuf::from(root).join("orbit");
    let world = read_json(&orbit.join("world.json"));
    let frames = world["frames"].as_object().unwrap();
    // a pinned copy (orbit/frames.json): its frames, in its order; else the live pictures' order of writing
    let by_time: Vec<String> = match fs::read(orbit.join("frames.json")) {
        Ok(b) => serde_json::from_slice(&b).unwrap(),
        Err(_) => {
            let mut t: Vec<(std::time::SystemTime, String)> = frames
                .keys()
                .filter(|n| picture(&orbit, n).exists())
                .map(|n| (fs::metadata(picture(&orbit, n)).unwrap().modified().unwrap(), n.clone()))
                .collect();
            t.sort();
            t.into_iter().map(|x| x.1).collect()
        }
    };
    let count = count.min(by_time.len());
    let left_out: Vec<String> = by_time[count..].to_vec();
    let mut names: Vec<String> = by_time[..count].to_vec();
    names.sort();
    let cams: Vec<Option<Cam>> = names.iter().map(|n| Some(Cam::from_pose(&mat::<4, 4>(&frames[n]["pose"]), &mat::<3, 3>(&frames[n]["K"])))).collect();
    let solved: Vec<String> = serde_json::from_value(read_json(&orbit.join("resolve/solved.json"))).unwrap();
    let keep = names.iter().enumerate().map(|(i, n)| if solved.contains(n) { Some(cams[i].unwrap().f) } else { None }).collect();
    // the shared focal held: the one the solve of this many frames held (resolve.jsonl), else the last logged
    let log = fs::read_to_string(orbit.join("resolve.jsonl")).unwrap_or_default();
    let entries: Vec<Value> = log.lines().filter(|l| !l.trim().is_empty()).map(|l| serde_json::from_str(l).unwrap()).collect();
    let held = entries
        .iter()
        .find(|e| e["frames"].as_u64() == Some(count as u64))
        .and_then(|e| e["held_at"].as_f64())
        .or_else(|| entries.iter().rev().find_map(|e| e["shared_f"].as_f64()));
    let repeat = entries
        .iter()
        .find(|e| e["frames"].as_u64() == Some(count as u64))
        .and_then(|e| Some((e["views_moved_pct"]["median"].as_f64()?, e["views_moved_pct"]["p90"].as_f64()?)));
    let lattice = read_json(&orbit.join("lattice.json"));
    let ty = lattice["target_y"].as_f64().unwrap_or(0.6);
    let fitted = read_json(&orbit.join("fitted.json"));
    let mut views: Vec<usize> = fitted.as_object().unwrap().values().filter_map(|e| e["frame"].as_str()).filter_map(|f| names.iter().position(|n| n == f)).collect();
    views.sort();
    views.dedup();
    C5 { orbit, names, world: cams, keep, held, target: [0.0, ty, 0.0], views, left_out, repeat }
}

fn perturb(a: &Args) -> session::Perturb {
    let g = |k: &str, d: f64| a.get(k).map_or(d, |v| v.parse().unwrap());
    session::Perturb { px: g("jitter", 0.001) as f32, drop: g("drop", 0.0), flip: g("flip", 0.0) }
}

fn cache_dir() -> PathBuf {
    // (default: a folder of the user's own, not a fixed /tmp path another user of the machine could make first)
    let p = std::env::var_os("SPLATWEAVE_CAMERAS_CACHE").map(PathBuf::from).unwrap_or_else(|| {
        let home = || PathBuf::from(std::env::var_os("HOME").expect("set HOME or SPLATWEAVE_CAMERAS_CACHE")).join(".cache");
        std::env::var_os("XDG_CACHE_HOME").map(PathBuf::from).unwrap_or_else(home).join("splatweave/cameras-cache")
    });
    // (the folders it makes are readable by this user only)
    fs::DirBuilder::new().recursive(true).mode(0o700).create(p.join(FEAT_VERSION)).unwrap();
    p
}

fn rss_mb() -> (f64, f64) {
    let s = fs::read_to_string("/proc/self/status").unwrap_or_default();
    let get = |k: &str| s.lines().find(|l| l.starts_with(k)).and_then(|l| l.split_whitespace().nth(1)).and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0) / 1024.0;
    (get("VmRSS:"), get("VmHWM:"))
}

/// features of the frames, from the cache or computed (pictures read one at a time per thread)
fn features(c5: &C5, idx: &[usize]) -> (Vec<Features>, f64, usize) {
    let dir = cache_dir().join(FEAT_VERSION);
    let t = Instant::now();
    let so = SiftOptions::default();
    let computed = std::sync::atomic::AtomicUsize::new(0);
    let feats: Vec<Features> = splatweave_cameras::par::map(idx, |&i| {
        let n = &c5.names[i];
        let p = dir.join(format!("{n}.bin"));
        if let Ok(b) = fs::read(&p) {
            if let Some(f) = Features::from_bytes(&b) {
                return f;
            }
        }
        let png = fs::read(picture(&c5.orbit, n)).unwrap();
        let out = fs::read(outline(&c5.orbit, n)).unwrap();
        let f = session::frame_features(&png, &out, &so).unwrap();
        let tmp = dir.join(format!("{n}.bin.tmp"));
        fs::write(&tmp, f.to_bytes()).unwrap();
        fs::rename(&tmp, &p).unwrap();
        computed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        f
    });
    (feats, t.elapsed().as_secs_f64(), computed.into_inner())
}

type MatchCache = HashMap<(String, String), Option<Vec<(u32, u32)>>>;

fn read_cache() -> MatchCache {
    let mut out = HashMap::new();
    let b = match fs::read(cache_dir().join(MATCH_VERSION)) {
        Ok(b) => b,
        Err(_) => return out,
    };
    let mut o = 0;
    let u16_ = |o: &mut usize| {
        let v = u16::from_le_bytes(b[*o..*o + 2].try_into().unwrap()) as usize;
        *o += 2;
        v
    };
    while o + 2 <= b.len() {
        let la = u16_(&mut o);
        let a = String::from_utf8(b[o..o + la].to_vec()).unwrap();
        o += la;
        let lb = u16_(&mut o);
        let bb = String::from_utf8(b[o..o + lb].to_vec()).unwrap();
        o += lb;
        let m = u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        o += 4;
        let v = if m == u32::MAX {
            None
        } else {
            let mut v = Vec::with_capacity(m as usize);
            for _ in 0..m {
                let i = u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
                let j = u32::from_le_bytes(b[o + 4..o + 8].try_into().unwrap());
                o += 8;
                v.push((i, j));
            }
            Some(v)
        };
        out.insert((a, bb), v);
    }
    out
}

fn append_cache(rows: &[((String, String), Option<Vec<(u32, u32)>>)]) {
    let mut f = fs::OpenOptions::new().create(true).append(true).open(cache_dir().join(MATCH_VERSION)).unwrap();
    let mut buf = Vec::new();
    for ((a, b), m) in rows {
        buf.extend_from_slice(&(a.len() as u16).to_le_bytes());
        buf.extend_from_slice(a.as_bytes());
        buf.extend_from_slice(&(b.len() as u16).to_le_bytes());
        buf.extend_from_slice(b.as_bytes());
        match m {
            None => buf.extend_from_slice(&u32::MAX.to_le_bytes()),
            Some(v) => {
                buf.extend_from_slice(&(v.len() as u32).to_le_bytes());
                for (i, j) in v {
                    buf.extend_from_slice(&i.to_le_bytes());
                    buf.extend_from_slice(&j.to_le_bytes());
                }
            }
        }
    }
    f.write_all(&buf).unwrap();
}

/// verified matches of the pairs (indices into `names`/`feats`), from the cache or computed
fn matches(names: &[String], feats: &[Features], pairs: &[(usize, usize)]) -> (Vec<PairMatches>, f64, usize) {
    let t = Instant::now();
    let cache = read_cache();
    let todo: Vec<(usize, usize)> = pairs.iter().copied().filter(|&(a, b)| !cache.contains_key(&(names[a].clone(), names[b].clone()))).collect();
    let fresh = pipeline::match_pairs(feats, &todo, &MatchOptions::default(), &TwoViewOptions::default());
    let fresh_map: HashMap<(usize, usize), Vec<(u32, u32)>> = fresh.into_iter().collect();
    let rows: Vec<((String, String), Option<Vec<(u32, u32)>>)> = todo.iter().map(|&(a, b)| ((names[a].clone(), names[b].clone()), fresh_map.get(&(a, b)).cloned())).collect();
    append_cache(&rows);
    let mut out = Vec::new();
    for &(a, b) in pairs {
        let key = (names[a].clone(), names[b].clone());
        let m = cache.get(&key).cloned().unwrap_or_else(|| fresh_map.get(&(a, b)).cloned());
        if let Some(m) = m {
            out.push(((a, b), m));
        }
    }
    (out, t.elapsed().as_secs_f64(), todo.len())
}

/// K frames nearest the hero's direction (a connected patch, for runs at reduced size)
fn subset(c5: &C5, k: usize) -> Vec<usize> {
    let n = c5.names.len();
    if k == 0 || k >= n {
        return (0..n).collect();
    }
    let h = c5.names.iter().position(|x| x == "hero").unwrap_or(0);
    let d = |i: usize| math::unit(math::sub(c5.world[i].unwrap().c, c5.target));
    let dh = d(h);
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| math::dot(d(b), dh).partial_cmp(&math::dot(d(a), dh)).unwrap().then(a.cmp(&b)));
    idx.truncate(k);
    idx.sort();
    idx
}

fn sub<T: Clone>(v: &[T], idx: &[usize]) -> Vec<T> {
    idx.iter().map(|&i| v[i].clone()).collect()
}

fn main() {
    let a = args();
    let threads = a.num("threads", 4);
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().unwrap();
    let c5 = load(a.num("frames", 574));
    let t0 = Instant::now();
    match a.cmd.as_str() {
        "features" => {
            let idx: Vec<usize> = subset(&c5, a.num("subset", 0));
            let (f, s, computed) = features(&c5, &idx);
            let mut cnt: Vec<f64> = f.iter().map(|x| x.len() as f64).collect();
            println!("{}", json!({"frames": idx.len(), "computed": computed, "seconds": s, "per_frame_ms": 1000.0 * s / computed.max(1) as f64,
                "keypoints": {"median": math::median(&mut cnt.clone()), "min": math::percentile(&mut cnt, 0.0), "max": math::percentile(&mut cnt, 100.0)},
                "rss_mb": rss_mb(), "left_out": c5.left_out}));
        }
        "solve" => {
            let idx = subset(&c5, a.num("subset", 0));
            let names = sub(&c5.names, &idx);
            let world = sub(&c5.world, &idx);
            let keep = sub(&c5.keep, &idx);
            let (feats, ft, computed) = features(&c5, &idx);
            let pair_deg: f64 = a.get("pair-deg").map_or(25.0, |v| v.parse().unwrap());
            let pairs = matching::neighbour_pairs(&names, &world.iter().map(|c| c.map(|c| c.c)).collect::<Vec<_>>(), c5.target, pair_deg);
            let (ms, mt, mcomp) = matches(&names, &feats, &pairs);
            let opt = SolveOptions { target: c5.target, held: c5.held, ..Default::default() };
            let ts = Instant::now();
            let solve = pipeline::solve_warm(&names, &feats, &world, &ms, &keep, &opt);
            let st = ts.elapsed().as_secs_f64();
            let views: Vec<usize> = c5.views.iter().filter_map(|v| idx.iter().position(|i| i == v)).collect();
            let laid = pipeline::laid(&solve.cams, &world, &views, &opt);
            let s = &solve.stats;
            let lv = laid.as_ref().map(|l| l.1.clone());
            let vm = lv.as_ref().and_then(|l| l.views_moved_pct.clone());
            let fm = lv.as_ref().map(|l| l.frames_moved_pct.clone());
            let all_reg = s.registered == s.frames;
            let reg_ok = s.registered as f64 >= opt.min_registered * s.frames as f64;
            // the views' move within c5's own re-solve repeatability on these frames (its median and p90; p90 also
            // within 3.5%); on a subset (no c5 solve of it) the plan's first bounds, .6% and 3.5%
            let within = c5.repeat.filter(|_| idx.len() == c5.names.len()).unwrap_or((0.6, 3.5));
            let (gm, gp) = (within.0, within.1.min(3.5));
            let pass = all_reg && s.reproj_px <= 1.6 && vm.as_ref().map_or(false, |m| m.median <= gm && m.p90 <= gp);
            if let Some(out) = a.get("out") {
                let cams: serde_json::Map<String, Value> = laid.as_ref().unwrap().0.iter().enumerate().filter_map(|(i, c)| c.map(|c| (names[i].clone(), json!({"pose": c.pose(), "K": c.k()})))).collect();
                fs::write(out, serde_json::to_vec(&json!({"cams": cams, "clip_f": solve.clip_f})).unwrap()).unwrap();
            }
            println!("{}", json!({
                "test": "phase3 joint re-solve (from the current cameras)",
                "frames": s.frames, "registered": s.registered, "points": s.points, "observations": s.observations,
                "reproj_px": s.reproj_px, "shared_f": s.shared_f, "held_at": s.held_at, "focal_min_med_max": s.focal,
                "kept_focal": s.kept_focal, "iterations": s.iterations, "tracks": s.tracks, "pairs": pairs.len(), "verified_pairs": s.pairs,
                "replaced": s.replaced, "unregistered": s.unregistered, "world_kept_if_under_95pct": !reg_ok,
                "views_moved_pct": vm, "frames_moved_pct": fm, "laid": lv.as_ref().map(|l| json!({"scale": l.scale, "miss_m_median": l.miss_m_median, "miss_m_max": l.miss_m_max, "due": l.due})),
                "seconds": {"features": ft, "features_computed": computed, "match": mt, "match_computed": mcomp, "solve": st, "total": t0.elapsed().as_secs_f64()},
                "rss_mb": rss_mb(), "factor_values": s.factor_values, "dense_m": s.dense_m, "tri_ms": s.tri_ms, "ba_ms_lin_reduce_fsparse_fdense_solve_step": s.ba_ms,
                "checks": {"all_registered": all_reg, "reproj_le_1.6": s.reproj_px <= 1.6,
                           "views_within_c5_repeatability": {"bounds_median_p90": [gm, gp], "from_c5_resolve": c5.repeat.is_some() && idx.len() == c5.names.len(),
                               "median": vm.as_ref().map(|m| m.median <= gm), "p90": vm.as_ref().map(|m| m.p90 <= gp)}},
                "pass": pass,
            }));
        }
        "place" => {
            let every = a.num("every", 12);
            let n = c5.names.len();
            let h = c5.names.iter().position(|x| x == "hero");
            let hidden: Vec<usize> = (0..n).filter(|&i| Some(i) != h && c5.keep[i].is_some() && i % every == every / 2).collect();
            let mut known = c5.world.clone();
            for &i in &hidden {
                known[i] = None;
            }
            let hero_f = h.and_then(|h| c5.world[h]).map_or(2400.0, |c| c.f);
            let lens: Vec<f64> = (0..n).map(|i| place::clip_lens(&c5.names, &known, i, hero_f)).collect();
            // pair choice for a hidden frame: the direction of the nearest known frame of its clip (as a planned camera)
            let guess: Vec<Option<V3>> = (0..n)
                .map(|i| {
                    if let Some(c) = known[i] {
                        return Some(c.c);
                    }
                    let (cl, fi) = clip_of(&c5.names[i]);
                    let fi = fi.unwrap_or(0) as i64;
                    (0..n)
                        .filter(|&k| known[k].is_some() && clip_of(&c5.names[k]).0 == cl)
                        .min_by_key(|&k| (clip_of(&c5.names[k]).1.unwrap_or(0) as i64 - fi).abs())
                        .map(|k| known[k].unwrap().c)
                })
                .collect();
            let all: Vec<usize> = (0..n).collect();
            let (feats, ft, _) = features(&c5, &all);
            let pairs = matching::neighbour_pairs(&c5.names, &guess, c5.target, 25.0);
            let (ms, mt, mcomp) = matches(&c5.names, &feats, &pairs);
            let opt = SolveOptions { target: c5.target, held: c5.held, ..Default::default() };
            let ts = Instant::now();
            let (placed, stats) = place::place(&c5.names, &feats, &known, &hidden, &lens, &ms, &opt);
            let st = ts.elapsed().as_secs_f64();
            let mut rot = Vec::new();
            let mut cen = Vec::new();
            for &i in &hidden {
                if let (Some(p), Some(w)) = (placed[i], c5.world[i]) {
                    rot.push(math::angle_deg(&p.r, &w.r));
                    cen.push(100.0 * math::norm(math::sub(p.c, w.c)) / math::norm(math::sub(w.c, c5.target)));
                }
            }
            let med_rot = math::median(&mut rot.clone());
            let pass = stats.placed == hidden.len() && med_rot <= 0.1;
            if let Some(out) = a.get("out") {
                // the hidden cameras as placed, to compare placements camera by camera
                let cams: serde_json::Map<String, Value> = hidden.iter().filter_map(|&i| placed[i].map(|c| (c5.names[i].clone(), json!({"pose": c.pose(), "K": c.k()})))).collect();
                fs::write(out, serde_json::to_vec(&json!({"cams": cams, "target": c5.target})).unwrap()).unwrap();
            }
            println!("{}", json!({
                "test": "phase3 hidden known cameras placed again",
                "hidden": hidden.len(), "placed": stats.placed, "unplaced": stats.unplaced, "jumped": stats.jumped, "points": stats.points, "reproj_px": stats.reproj_px,
                "rot_deg": {"median": med_rot, "p90": math::percentile(&mut rot.clone(), 90.0), "max": rot.iter().cloned().fold(0.0, f64::max)},
                "centre_pct": {"median": math::median(&mut cen.clone()), "p90": math::percentile(&mut cen.clone(), 90.0), "max": cen.iter().cloned().fold(0.0, f64::max)},
                "without_hero": stats.without_hero,
                "seconds": {"features": ft, "match": mt, "match_computed": mcomp, "place": st, "total": t0.elapsed().as_secs_f64()},
                "rss_mb": rss_mb(),
                "pass": pass,
            }));
        }
        "scratch" => {
            let idx = subset(&c5, a.num("subset", 0));
            let names = sub(&c5.names, &idx);
            let world = sub(&c5.world, &idx);
            let keep = sub(&c5.keep, &idx);
            let (feats, ft, _) = features(&c5, &idx);
            let pairs = matching::neighbour_pairs(&names, &world.iter().map(|c| c.map(|c| c.c)).collect::<Vec<_>>(), c5.target, 25.0);
            let (ms, mt, mcomp) = matches(&names, &feats, &pairs);
            let opt = SolveOptions { target: c5.target, held: c5.held, ..Default::default() };
            let ts = Instant::now();
            let f0 = c5.held.unwrap_or(2400.0);
            let (models, rec) = mapper::map(&names, &feats, &ms, f0, &opt);
            let mt2 = ts.elapsed().as_secs_f64();
            let mut out = json!({"test": "phase3 from-scratch mapper", "frames": names.len(), "models": models, "seconds": {"features": ft, "match": mt, "match_computed": mcomp, "map": mt2}});
            if let Some(rec) = rec {
                let reg = rec.iter().filter(|c| c.is_some()).count();
                let kept_world = (reg as f64) < opt.min_registered * names.len() as f64;
                out["registered"] = json!(reg);
                out["world_kept_if_under_95pct"] = json!(kept_world);
                if !kept_world {
                    // the joint solve from the mapper's cameras, then laid onto the world
                    let solve = pipeline::solve_warm(&names, &feats, &rec, &ms, &keep, &opt);
                    let views: Vec<usize> = c5.views.iter().filter_map(|v| idx.iter().position(|i| i == v)).collect();
                    let laid = pipeline::laid(&solve.cams, &world, &views, &opt);
                    out["solve"] = json!({"registered": solve.stats.registered, "points": solve.stats.points, "reproj_px": solve.stats.reproj_px, "shared_f": solve.stats.shared_f,
                        "views_moved_pct": laid.as_ref().and_then(|l| l.1.views_moved_pct.clone()), "frames_moved_pct": laid.as_ref().map(|l| l.1.frames_moved_pct.clone())});
                }
            }
            out["seconds"]["total"] = json!(t0.elapsed().as_secs_f64());
            out["rss_mb"] = json!(rss_mb());
            println!("{out}");
        }
        "shell" => {
            // the views' off-shell by size against c5's lattice neighbours (two links)
            let lattice = read_json(&c5.orbit.join("lattice.json"));
            let fitted = read_json(&c5.orbit.join("fitted.json"));
            let lv = lattice["views"].as_object().unwrap();
            let fv = fitted.as_object().unwrap();
            let names: Vec<String> = fv.keys().filter(|v| fv[*v].get("K").is_some()).cloned().collect();
            let pos = |v: &str| names.iter().position(|n| n == v);
            let views: Vec<shell::ShellView> = names
                .iter()
                .map(|v| {
                    let e = &fv[v];
                    let nb: Vec<String> = lv.get(v).and_then(|x| x["nb"].as_array()).map(|a| a.iter().filter_map(|s| s.as_str().map(String::from)).collect()).unwrap_or_default();
                    let mut near: Vec<usize> = Vec::new();
                    for k in &nb {
                        if let Some(p) = pos(k) {
                            near.push(p);
                        }
                        for k2 in lv.get(k).and_then(|x| x["nb"].as_array()).cloned().unwrap_or_default() {
                            if let Some(p) = k2.as_str().and_then(pos) {
                                near.push(p);
                            }
                        }
                    }
                    near.sort();
                    near.dedup();
                    shell::ShellView { f: e["K"][0][0].as_f64().unwrap(), distance: e["distance"].as_f64().unwrap(), placed: e.get("placed").and_then(|p| p.as_bool()) != Some(false), near }
                })
                .collect();
            let off = shell::off_shell(&views);
            let mut o: Vec<f64> = off.iter().cloned().filter(|x| x.is_finite()).collect();
            let dropped: Vec<&String> = shell::off(&views, shell::DROP).iter().map(|&i| &names[i]).collect();
            println!("{}", json!({"test": "shell by size on c5's views", "views": names.len(), "off_median": math::median(&mut o.clone()), "off_max": math::percentile(&mut o, 100.0), "off_over_0.15": dropped}));
        }
        "subset" => {
            let k = a.num("subset", 12);
            let dir = PathBuf::from(a.get("dir").expect("--dir"));
            fs::create_dir_all(dir.join("frames")).unwrap();
            let idx = subset(&c5, k);
            let mut frames = Vec::new();
            for &i in &idx {
                let n = &c5.names[i];
                for (kind, src) in [("png", picture(&c5.orbit, n)), ("mask", outline(&c5.orbit, n))] {
                    let link = dir.join("frames").join(format!("{n}.{kind}.png"));
                    let _ = fs::remove_file(&link);
                    std::os::unix::fs::symlink(&src, &link).unwrap();
                }
                let c = c5.world[i].unwrap();
                frames.push(json!({"name": n, "pose": c.pose(), "K": c.k(), "keep": c5.keep[i]}));
            }
            let views: Vec<&String> = c5.views.iter().filter(|v| idx.contains(v)).map(|&v| &c5.names[v]).collect();
            fs::write(dir.join("subset.json"), serde_json::to_vec_pretty(&json!({"frames": frames, "target": c5.target, "held": c5.held, "views": views, "pair_deg": 25.0})).unwrap()).unwrap();
            println!("{}", json!({"subset": idx.len(), "dir": dir}));
        }
        "perturb" => {
            // (test) a cache's features of a subset folder's frames changed as `c5 stream --perturb-seeds` changes
            // them (the same draws, frame after frame in the folder's order), into another cache
            let dir = PathBuf::from(a.get("dir").expect("--dir"));
            let from = PathBuf::from(a.get("from").expect("--from")).join(FEAT_VERSION);
            let to = PathBuf::from(a.get("to").expect("--to")).join(FEAT_VERSION);
            fs::create_dir_all(&to).unwrap();
            let names: Vec<String> = read_json(&dir.join("subset.json"))["frames"].as_array().unwrap().iter().map(|f| f["name"].as_str().unwrap().to_string()).collect();
            let p = perturb(&a);
            let mut rng = math::Rng::new(a.num("seed", 1) as u64);
            let (mut before, mut after) = (0, 0);
            for n in &names {
                let mut f = Features::from_bytes(&fs::read(from.join(format!("{n}.bin"))).unwrap()).unwrap();
                before += f.len();
                p.apply(&mut f, &mut rng);
                after += f.len();
                fs::write(to.join(format!("{n}.bin")), f.to_bytes()).unwrap();
            }
            println!("{}", json!({"test": "features perturbed", "frames": names.len(), "keypoints": [before, after], "perturb": format!("{p:?}")}));
        }
        "parity" => {
            // (test) the GPU's features of a subset folder's pictures (--gpu DIR: a cache the page wrote, feat-v1/NAME.bin)
            // against the CPU's, made here from the same pictures (--dir); with --cpu-cache DIR the CPU's are written
            // there (feat-v1), so `c5 solve` and `c5 place` can run on either (SPLATWEAVE_CAMERAS_CACHE)
            let dir = PathBuf::from(a.get("dir").expect("--dir"));
            let gdir = PathBuf::from(a.get("gpu").expect("--gpu")).join(FEAT_VERSION);
            let cdir = a.get("cpu-cache").map(|p| PathBuf::from(p).join(FEAT_VERSION));
            if let Some(c) = &cdir {
                fs::create_dir_all(c).unwrap();
            }
            let names: Vec<String> = read_json(&dir.join("subset.json"))["frames"].as_array().unwrap().iter().map(|f| f["name"].as_str().unwrap().to_string()).collect();
            let so = SiftOptions::default();
            let ts = Instant::now();
            let rows = splatweave_cameras::par::map(&names, |n| {
                let png = fs::read(dir.join("frames").join(format!("{n}.png.png"))).unwrap();
                let mask = fs::read(dir.join("frames").join(format!("{n}.mask.png"))).unwrap();
                let c = session::frame_features(&png, &mask, &so).unwrap();
                if let Some(d) = &cdir {
                    let tmp = d.join(format!("{n}.bin.tmp"));
                    fs::write(&tmp, c.to_bytes()).unwrap();
                    fs::rename(&tmp, d.join(format!("{n}.bin"))).unwrap();
                }
                let g = fs::read(gdir.join(format!("{n}.bin"))).ok().and_then(|b| Features::from_bytes(&b));
                (c, g)
            });
            let mut par = splatweave_cameras::gpusift::Parity::default();
            let mut missing = Vec::new();
            for (n, (c, g)) in names.iter().zip(&rows) {
                match g {
                    Some(g) => par.add(c, g),
                    None => missing.push(n.clone()),
                }
            }
            println!("{}", json!({"test": "GPU features against the CPU's, the same pictures", "frames": names.len(), "missing": missing,
                                  "parity": par, "seconds": ts.elapsed().as_secs_f64()}));
        }
        "stream" => {
            // the streamed session on a subset folder (c5 subset): frames added in batches of --batch, features
            // computed at each flush and the pictures dropped, then the solve
            let dir = PathBuf::from(a.get("dir").expect("--dir"));
            let batch = a.num("batch", 4).max(1);
            let man = fs::read(dir.join("subset.json")).unwrap();
            let names: Vec<String> = read_json(&dir.join("subset.json"))["frames"].as_array().unwrap().iter().map(|f| f["name"].as_str().unwrap().to_string()).collect();
            let mut s = session::Session::new(&man).unwrap();
            for (i, n) in names.iter().enumerate() {
                let png = fs::read(dir.join("frames").join(format!("{n}.png.png"))).unwrap();
                let mask = fs::read(dir.join("frames").join(format!("{n}.mask.png"))).unwrap();
                s.add(i, png, mask).unwrap();
                if (i + 1) % batch == 0 {
                    s.flush().unwrap();
                }
            }
            // (test: the solve's sensitivity to small feature differences, as a GPU's arithmetic makes) --perturb-seeds
            // 1,2,3: besides the answer, one solve per seed on features changed by `perturb` (--jitter px, --drop and
            // --flip shares), made once, each answer at --out with -perturb-SEED before .json
            if let Some(seeds) = a.get("perturb-seeds") {
                let out = a.get("out").expect("--out with --perturb-seeds");
                let p = perturb(&a);
                for seed in seeds.split(',').map(|x| x.parse::<u64>().unwrap()) {
                    let mut f = s.fork().unwrap();
                    f.perturb(&p, seed).unwrap();
                    let o = f.solve().unwrap();
                    fs::write(format!("{}-perturb-{seed}.json", out.strip_suffix(".json").unwrap_or(out)), serde_json::to_vec(&o).unwrap()).unwrap();
                }
            }
            let out = s.solve().unwrap();
            if let Some(p) = a.get("out") {
                fs::write(p, serde_json::to_vec(&out).unwrap()).unwrap();
            }
            println!("{}", json!({"ms": out["ms"], "stats": {"registered": out["stats"]["registered"], "reproj_px": out["stats"]["reproj_px"], "points": out["stats"]["points"]}, "rss_mb": rss_mb()}));
        }
        _ => {
            eprintln!("commands: features | solve | place | scratch | shell | subset | stream (see the source's header)");
            std::process::exit(2);
        }
    }
}
