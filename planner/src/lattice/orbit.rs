//! The planner's records, as the runner keeps them in a project's `orbit/` folder (and the browser in OPFS):
//!
//!   lattice.json   the nodes: direction, links, planned camera, ring and grid marks
//!   fitted.json    the placed cameras of the views made
//!   asked.json     where each view was asked for
//!   pool/          which views exist, each with its picture's time (stamp)
//!   clips/*/       each clip's frames (clip.json) and when it finished (done.json's time)
//!   judge.jsonl    the judge's verdicts, in order
//!   edge.json, admit.json, head.json, disagree.json   notes that make views doubtful
//!   snaps.json     the log of snaps, drops and nodes added
//!   ../grown/grown.json, ../inconsistency/refine-held.json   the fit's marks and the held-out map's actions
//!
//! A file's time on disk is a stamp here: the planner compares stamps only with each other.

use super::V3;
use crate::json::Json;

#[derive(Clone, Debug)]
pub struct View {
    pub name: String,
    /// The planned direction (unit), P0.
    pub dir: V3,
    /// Links, by index into `Orbit::views` (one-way as the plan made them; the planner keeps them as they are).
    pub nb: Vec<usize>,
    /// The planned camera: camera-to-world, and its lens.
    pub pose: [[f64; 4]; 4],
    pub k: [[f64; 3]; 3],
    pub az: f64,
    pub el: f64,
    pub ring: bool,
    pub grid: Option<(i32, i32)>,
    pub added: bool,
}

/// A picture in the pool: when it was made (seconds, and nanoseconds where a record compares those).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pic {
    pub t: f64,
    pub ns: i64,
}

impl Pic {
    pub fn at(t: f64) -> Pic {
        Pic { t, ns: (t * 1e9) as i64 }
    }
    pub fn from_ns(ns: i64) -> Pic {
        let (s, n) = (ns.div_euclid(1_000_000_000), ns.rem_euclid(1_000_000_000));
        Pic { t: s as f64 + n as f64 * 1e-9, ns }
    }
}

#[derive(Clone, Debug)]
pub struct ClipRec {
    pub name: String,
    /// (view, given); a view whose picture was dropped or set aside since is marked '~'.
    pub frames: Vec<(String, bool)>,
    /// When it finished (None: still being made).
    pub done: Option<f64>,
    /// clip.json as stored (references, settings, guides...).
    pub extra: Json,
}

impl ClipRec {
    pub fn cross(&self) -> bool {
        self.name.starts_with("cross")
    }
    pub fn trial(&self) -> bool {
        self.name.starts_with("trial")
    }
}

#[derive(Clone, Debug)]
pub struct JudgeRec {
    pub at: String,
    /// (view, verdict) for every view entry that is a record.
    pub views: Vec<(String, Option<String>)>,
}

#[derive(Clone, Debug, Default)]
pub struct Mark {
    pub difference: f64,
    pub sharp: Option<f64>,
    pub soft: Option<f64>,
    pub edges: Option<f64>,
    pub rank: Option<f64>,
    pub toward: Option<String>,
    /// (other view, (difference through the fit's depth, share of its object seen))
    pub cross: Vec<(String, (f64, f64))>,
}

#[derive(Clone, Debug)]
pub struct Marks {
    /// grown.json's stamp
    pub t: f64,
    pub marks: Vec<(String, Mark)>,
}

#[derive(Clone, Debug)]
pub struct Held {
    pub actions: Vec<Json>,
    /// the pictures' stamps (ns) the map measured
    pub pictures: Vec<(String, i64)>,
    pub cabin: Vec<String>,
    pub made: Option<String>,
}

#[derive(Clone, Debug, Default)]
pub struct Orbit {
    pub views: Vec<View>,
    pub target_y: f64,
    pub nearest_median: Option<f64>,
    /// lattice.json's other keys, kept
    pub lattice_extra: Vec<(String, Json)>,
    /// fitted.json in its order: (view, record)
    pub fitted: Vec<(usize, Json)>,
    pub asked: Vec<Option<V3>>,
    pub guessed: Vec<bool>,
    pub pool: Vec<Option<Pic>>,
    pub clips: Vec<ClipRec>,
    pub judge: Vec<JudgeRec>,
    pub disagree: Vec<Vec<String>>,
    /// (view, the picture's stamp the note is for)
    pub edge: Vec<(String, Option<f64>)>,
    pub admit: Vec<(String, Option<f64>)>,
    /// (view, sharp, same, stamp)
    pub head: Vec<(String, f64, f64, f64)>,
    pub snaps: Vec<Json>,
    pub marks: Option<Marks>,
    pub held: Option<Held>,
}

fn v3(j: &Json) -> V3 {
    let a = j.nums();
    V3::new(a.first().copied().unwrap_or(0.0), a.get(1).copied().unwrap_or(0.0), a.get(2).copied().unwrap_or(0.0))
}

fn mat<const R: usize, const C: usize>(j: &Json) -> [[f64; C]; R] {
    let mut m = [[0.0; C]; R];
    for (i, row) in j.arr().iter().take(R).enumerate() {
        for (k, x) in row.nums().into_iter().take(C).enumerate() {
            m[i][k] = x;
        }
    }
    m
}

fn mat_json<const R: usize, const C: usize>(m: &[[f64; C]; R]) -> Json {
    Json::Arr(m.iter().map(|r| Json::from_f64s(r)).collect())
}

fn v3_json(v: V3) -> Json {
    Json::from_f64s(&[v.x, v.y, v.z])
}

impl Orbit {
    pub fn index(&self, name: &str) -> Option<usize> {
        self.views.iter().position(|v| v.name == name)
    }

    /// The fitted record of a view.
    pub fn fitted_of(&self, v: usize) -> Option<&Json> {
        self.fitted.iter().find(|(k, _)| *k == v).map(|(_, j)| j)
    }

    pub fn fitted_mut(&mut self, v: usize) -> Option<&mut Json> {
        self.fitted.iter_mut().find(|(k, _)| *k == v).map(|(_, j)| j)
    }

    /// Python's `fitted[v] = rec`: in place where it exists, else at the end.
    pub fn set_fitted(&mut self, v: usize, rec: Json) {
        match self.fitted.iter_mut().find(|(k, _)| *k == v) {
            Some(e) => e.1 = rec,
            None => self.fitted.push((v, rec)),
        }
    }

    pub fn pop_fitted(&mut self, v: usize) -> Option<Json> {
        let i = self.fitted.iter().position(|(k, _)| *k == v)?;
        Some(self.fitted.remove(i).1)
    }

    /// Room for views added to the lattice.
    pub fn grow_to(&mut self, n: usize) {
        self.asked.resize(n, None);
        self.guessed.resize(n, false);
        self.pool.resize(n, None);
    }

    pub fn lattice_from(&mut self, j: &Json) -> Result<(), String> {
        let views = j.get("views").ok_or("lattice.json: no views")?;
        let names: Vec<&str> = views.obj().iter().map(|(k, _)| k.as_str()).collect();
        let at = |n: &str| names.iter().position(|x| *x == n);
        self.views = views
            .obj()
            .iter()
            .map(|(name, v)| {
                let grid = v.get("grid").filter(|g| g.truthy()).map(|g| {
                    let a = g.nums();
                    (a[0] as i32, a[1] as i32)
                });
                View {
                    name: name.clone(),
                    dir: v3(v.get("dir").unwrap_or(&Json::Null)),
                    nb: v.get("nb").map(|l| l.arr().iter().filter_map(|x| x.str().and_then(at)).collect()).unwrap_or_default(),
                    pose: mat(v.get("pose").unwrap_or(&Json::Null)),
                    k: mat(v.get("K").unwrap_or(&Json::Null)),
                    az: v.get("az").and_then(|x| x.f64()).unwrap_or(0.0),
                    el: v.get("el").and_then(|x| x.f64()).unwrap_or(0.0),
                    ring: v.get("ring").is_some_and(|x| x.truthy()),
                    grid,
                    added: v.get("added").is_some_and(|x| x.truthy()),
                }
            })
            .collect();
        self.target_y = j.get("target_y").and_then(|x| x.f64()).unwrap_or(0.6);
        self.nearest_median = j.get("nearest_deg").and_then(|x| x.get("median")).and_then(|x| x.f64());
        self.lattice_extra = j.obj().iter().filter(|(k, _)| k != "views" && k != "target_y").cloned().collect();
        let n = self.views.len();
        self.grow_to(n);
        Ok(())
    }

    pub fn lattice_json(&self) -> Json {
        let views = self
            .views
            .iter()
            .map(|v| {
                let mut o = vec![
                    ("pose".to_string(), mat_json(&v.pose)),
                    ("K".to_string(), mat_json(&v.k)),
                    ("az".to_string(), Json::Float(v.az)),
                    ("el".to_string(), Json::Float(v.el)),
                    ("dir".to_string(), v3_json(v.dir)),
                    ("nb".to_string(), Json::Arr(v.nb.iter().map(|&m| Json::Str(self.views[m].name.clone())).collect())),
                ];
                if v.added {
                    o.push(("added".into(), Json::Bool(true)));
                }
                if v.ring {
                    o.push(("ring".into(), Json::Bool(true)));
                }
                if let Some((a, b)) = v.grid {
                    o.push(("grid".into(), Json::Arr(vec![Json::Int(a as i64), Json::Int(b as i64)])));
                }
                (v.name.clone(), Json::Obj(o))
            })
            .collect();
        let mut o = vec![("views".to_string(), Json::Obj(views)), ("target_y".to_string(), Json::Float(self.target_y))];
        o.extend(self.lattice_extra.iter().cloned());
        Json::Obj(o)
    }

    pub fn fitted_from(&mut self, j: &Json) {
        self.fitted = j.obj().iter().filter_map(|(k, v)| self.index(k).map(|i| (i, v.clone()))).collect();
    }

    pub fn fitted_json(&self) -> Json {
        Json::Obj(self.fitted.iter().map(|(k, v)| (self.views[*k].name.clone(), v.clone())).collect())
    }

    pub fn asked_from(&mut self, j: &Json) {
        for (k, d) in j.get("asked").map(|a| a.obj()).unwrap_or(&[]) {
            if let Some(i) = self.index(k) {
                self.asked[i] = Some(v3(d));
            }
        }
        for k in j.get("estimated").map(|a| a.arr()).unwrap_or(&[]) {
            if let Some(i) = k.str().and_then(|k| self.index(k)) {
                self.guessed[i] = true;
            }
        }
    }

    /// asked.json as car_weave writes it (sorted names, five decimals)
    pub fn asked_json(&self) -> Json {
        let mut a: Vec<(String, V3)> = (0..self.views.len()).filter_map(|i| self.asked[i].map(|d| (self.views[i].name.clone(), d))).collect();
        a.sort_by(|x, y| x.0.cmp(&y.0));
        let r5 = |x: f64| (x * 1e5).round() / 1e5;
        let est: Vec<String> = a.iter().filter(|(n, _)| self.index(n).is_some_and(|i| self.guessed[i])).map(|(n, _)| n.clone()).collect();
        Json::Obj(vec![
            ("asked".into(), Json::Obj(a.into_iter().map(|(n, d)| (n, Json::from_f64s(&[r5(d.x), r5(d.y), r5(d.z)]))).collect())),
            ("estimated".into(), Json::from_strs(&est)),
        ])
    }

    pub fn clip_from(name: &str, clip: &Json, done: Option<f64>) -> ClipRec {
        let frames = clip.get("frames").map(|f| f.arr()).unwrap_or(&[]).iter().map(|f| (f.get("view").and_then(|v| v.str()).unwrap_or("").to_string(), f.get("given").is_some_and(|g| g.truthy()))).collect();
        ClipRec { name: name.to_string(), frames, done, extra: clip.clone() }
    }

    pub fn judge_from(&mut self, text: &str) -> Result<(), String> {
        for line in text.lines() {
            if line.trim().is_empty() {
                continue;
            }
            let j = Json::parse(line)?;
            let views = j.get("views").map(|v| v.obj()).unwrap_or(&[]).iter().filter(|(_, e)| e.is_obj()).map(|(v, e)| (v.clone(), e.get("verdict").and_then(|x| x.str()).map(String::from))).collect();
            self.judge.push(JudgeRec { at: j.get("at").and_then(|x| x.str()).unwrap_or("").to_string(), views });
        }
        Ok(())
    }

    pub fn notes_from(j: &Json) -> Vec<(String, Option<f64>)> {
        j.obj().iter().map(|(k, e)| (k.clone(), e.get("mtime").and_then(|x| x.f64()))).collect()
    }

    pub fn head_from(&mut self, j: &Json) {
        self.head = j
            .obj()
            .iter()
            .map(|(k, e)| (k.clone(), e.get("sharp").and_then(|x| x.f64()).unwrap_or(1.0), e.get("same").and_then(|x| x.f64()).unwrap_or(1.0), e.get("mtime").and_then(|x| x.f64()).unwrap_or(0.0)))
            .collect();
    }

    pub fn marks_from(j: &Json, t: f64) -> Marks {
        let marks = j
            .get("marks")
            .map(|m| m.obj())
            .unwrap_or(&[])
            .iter()
            .map(|(k, m)| {
                let f = |key: &str| m.get(key).and_then(|x| x.f64());
                let cross = m.get("cross").map(|c| c.obj()).unwrap_or(&[]).iter().map(|(o, p)| (o.clone(), (p.arr()[0].f64().unwrap_or(0.0), p.arr()[1].f64().unwrap_or(0.0)))).collect();
                (k.clone(), Mark { difference: f("difference").unwrap_or(0.0), sharp: f("sharp"), soft: f("soft"), edges: f("edges"), rank: f("rank"), toward: m.get("toward").and_then(|x| x.str()).map(String::from), cross })
            })
            .collect();
        Marks { t, marks }
    }

    pub fn held_from(j: &Json) -> Held {
        Held {
            actions: j.get("actions").map(|a| a.arr().to_vec()).unwrap_or_default(),
            pictures: j.get("pictures").map(|p| p.obj()).unwrap_or(&[]).iter().filter_map(|(k, v)| v.i64().map(|n| (k.clone(), n))).collect(),
            cabin: j.get("regions").map(|r| r.obj()).unwrap_or(&[]).iter().filter(|(_, g)| g.get("cabin").is_some_and(|c| c.truthy())).map(|(k, _)| k.clone()).collect(),
            made: j.get("made").and_then(|x| x.str()).map(String::from),
        }
    }
}

/// Reading a run's folder (native only: the browser reads the same files from its project store).
#[cfg(not(target_arch = "wasm32"))]
pub mod disk {
    use super::*;
    use std::path::Path;

    fn stamp(p: &Path) -> Option<Pic> {
        let m = std::fs::metadata(p).ok()?.modified().ok()?;
        let d = m.duration_since(std::time::UNIX_EPOCH).ok()?;
        // (as Python's st_mtime: seconds + nanoseconds * 1e-9, in that order)
        Some(Pic { t: d.as_secs() as f64 + d.subsec_nanos() as f64 * 1e-9, ns: d.as_nanos() as i64 })
    }

    fn read(p: &Path) -> Result<Option<Json>, String> {
        match std::fs::read_to_string(p) {
            Ok(s) => Json::parse(&s).map(Some).map_err(|e| format!("{}: {e}", p.display())),
            Err(_) => Ok(None),
        }
    }

    /// A run's folder (the one holding orbit/): everything the planner reads.
    pub fn load(run: &Path) -> Result<Orbit, String> {
        let o = run.join("orbit");
        let mut r = Orbit::default();
        r.lattice_from(&read(&o.join("lattice.json"))?.ok_or("no lattice.json")?)?;
        if let Some(f) = read(&o.join("fitted.json"))? {
            r.fitted_from(&f);
        }
        if let Some(a) = read(&o.join("asked.json"))? {
            r.asked_from(&a);
        }
        for i in 0..r.views.len() {
            r.pool[i] = stamp(&o.join("pool").join(format!("{}.png", r.views[i].name)));
        }
        let mut dirs: Vec<String> = std::fs::read_dir(o.join("clips")).map_err(|e| e.to_string())?.filter_map(|e| e.ok()).map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        dirs.sort();
        for d in dirs {
            let cd = o.join("clips").join(&d);
            if let Some(c) = read(&cd.join("clip.json"))? {
                r.clips.push(Orbit::clip_from(&d, &c, stamp(&cd.join("done.json")).map(|p| p.t)));
            }
        }
        if let Ok(t) = std::fs::read_to_string(o.join("judge.jsonl")) {
            r.judge_from(&t)?;
        }
        if let Some(d) = read(&o.join("disagree.json"))? {
            r.disagree = d.arr().iter().map(|p| p.arr().iter().filter_map(|x| x.str().map(String::from)).collect()).collect();
        }
        if let Some(e) = read(&o.join("edge.json"))? {
            r.edge = Orbit::notes_from(&e);
        }
        if let Some(e) = read(&o.join("admit.json"))? {
            r.admit = Orbit::notes_from(&e);
        }
        if let Some(h) = read(&o.join("head.json"))? {
            r.head_from(&h);
        }
        if let Some(s) = read(&o.join("snaps.json"))? {
            r.snaps = s.arr().to_vec();
        }
        let gp = run.join("grown").join("grown.json");
        if let (Some(g), Some(t)) = (read(&gp)?, stamp(&gp)) {
            r.marks = Some(Orbit::marks_from(&g, t.t));
        }
        if let Some(h) = read(&run.join("inconsistency").join("refine-held.json"))? {
            r.held = Some(Orbit::held_from(&h));
        }
        Ok(r)
    }
}
