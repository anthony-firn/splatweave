//! Every number the lattice planner was tuned with on c5, in one place.
//!
//! Each field says what it is, its value on c5 and the general prior: what to use for an object nothing is known
//! about yet, and why. `Config::c5()` is c5's run as it stood on 2026-12-07 (its weave's environment); `Config::default()`
//! is the general prior. Where a c5 number came from one car and one video model it is marked *c5-measured*: such a
//! number is a starting point for the run's own calibration (see `Evidence` in `choose`), not a law.
//!
//! Angles that depend on how dense the lattice is are degrees for c5's lattice (560 planned views, a median spacing
//! of 8.73 degrees); `Config::scaled_to(step)` carries them to a lattice of another density.

/// The video model's frame.
#[derive(Clone, Debug, PartialEq)]
pub struct Frame {
    pub width: f64,
    pub height: f64,
    /// Frames in a clip (17: 4n + 1 for the video model's compressed timeline).
    pub frames: usize,
    /// In-between frames from one view to the next, made by the video model and never kept (3: a camera swing of 9
    /// degrees in one frame was drawn as motion blur, c5 2026-12-02). Prior: 3.
    pub between: usize,
}

impl Frame {
    /// Views in a clip.
    pub fn views(&self) -> usize {
        (self.frames - 1) / (self.between + 1) + 1
    }
}

/// The shell: the cameras where they were placed, the nodes still to make carried along with them.
#[derive(Clone, Debug, PartialEq)]
pub struct Shell {
    /// Metres from the object's middle to a planned camera (9). Only a scale. Prior: any.
    pub radius: f64,
    /// Degrees: views nearer than this are linked (12.66 = 1.45 times the median spacing). Prior: 1.45 spacings.
    pub link: f64,
    /// Degrees: a node at a crossing of two links needs this much room (3.5). Prior: 0.4 spacings.
    pub clear: f64,
    /// Degrees: two links are checked for a crossing when their middles are this near (c5: 13, about one link).
    pub cross_mid: f64,
    /// Degrees: a place this far from every view is a hole and gets a node (6.6). Prior: 0.76 spacings.
    pub gap: f64,
    /// Degrees: a picture farther than this from its node that cannot move to a free node is dropped (6). Prior:
    /// 0.69 spacings.
    pub drop: f64,
    /// Degrees (KEEP=placed): a well placed picture far from its node keeps its own place if nothing stands within
    /// this (6). Prior: 0.69 spacings.
    pub keep_apart: f64,
    /// Degrees: a picture lands nearer another free node by at least this before it moves there (1.5).
    pub snap_margin: f64,
    /// Degrees: the most the picture may turn about its middle from one view of a clip to the next (22). Prior: 22,
    /// a property of footage, not of the object.
    pub roll_max: f64,
    /// Degrees: the sharpest turn a clip's walk may take from one step to the next (50). Prior: 50.
    pub turn_max: f64,
    /// Degrees: two views nearer than this are one place; no clip walks between them (2). Prior: 0.23 spacings.
    pub same: f64,
    /// Degrees up below which a node is "below the horizon": grown last, only once everything above exists (-10).
    /// *c5-measured* (all ten bad clips of an audit of 28 went below the horizon: the model draws undersides badly).
    /// Prior: -10 for an object that rests on something; an object seen from every side may lower it.
    pub horizon: f64,
    /// Grow below the horizon like anywhere else (false).
    pub allow_below: bool,
    /// A camera fit is trusted to hold the shell when its outline overlap is at least this (.93) and it stands
    /// within `fit_off` degrees of where it was asked for (13).
    pub overlap_min: f64,
    pub fit_off: f64,
    /// A placed camera whose picture had to be shifted by more than this share of the frame width (100 px of 1280)
    /// or whose lens is outside `lens` of the planned one is doubtful. Prior: as c5 (camera-fit properties).
    pub shift: f64,
    pub lens: (f64, f64),
    /// Off the shell by size, not distance (WEAVE_SHELL=scale): an orbit cannot tell zoom from distance. Prior: on.
    pub by_size: bool,
    /// A camera more than this share in front of or behind the shell around it is dropped (.15 by size; .07 by
    /// distance before). Prior: .15.
    pub drop_depth: f64,
    /// Sweeps and share with which the free nodes are carried along by their neighbours (40, .8).
    pub carry_sweeps: usize,
    pub carry_share: f64,
    /// The head's yes-shares below which a view is doubtful (0, 0: the head has no say; it caught 1 of 11 bad views
    /// on c5 and accused 5 good ones).
    pub head_sharp: f64,
    pub head_same: f64,
    /// A picture dropped this many times keeps its next one, marked doubtful (2).
    pub drops_before_keep: usize,
    /// KEEP=placed: a well placed picture far from its node is kept where a place is free (c5: the video model turns
    /// 0.79 to 0.91 of what is asked, so correct views land short). Prior: on.
    pub keep_placed: bool,
    /// Holes are filled and crossings get nodes only outside the grid's cells (between its lowest and highest rows,
    /// `choose.arms`): a node in a cell cuts the cell's own links (a column's, a row's or a diagonal), and an arm or a
    /// row cannot walk a cut link. c5: false (car_weave fills and crosses everywhere). Found by the stub run (phase 9:
    /// on a 300-node lattice a fill node and a crossing node cut a column link and its arm stopped). On c5 so far fill
    /// and cross only added nodes above the top row (v614, v615, Dec 7), but on its state of Dec 7 22:55 car_weave's
    /// own next snap, fill and cross add three inside cells and cut a ring-row link (examples/c5_cells.rs; the
    /// owner decides for c5). Prior: true.
    pub grid_cells_kept: bool,
}

/// How clips are chosen.
#[derive(Clone, Debug, PartialEq)]
pub struct Choose {
    /// WEAVE_LEVEL (E, A): a clip keeps its height within E degrees, or only climbs (within A degrees round); none
    /// both turns far and climbs. *c5-measured* (climbing turns drew proportions .62/.45 against .80/.75 level).
    /// Prior: (5, 12); the reason (the video model distorts a turn that also climbs) is the model's, not the car's.
    pub level: Option<(f64, f64)>,
    /// WEAVE_RING: the band of heights (degrees up) the first ring goes round in when `level` is off (0, 30).
    pub ring: Option<(f64, f64)>,
    /// WEAVE_CROSS_ANGLE: cross-linking clips run at least this many degrees across the clips that made their views
    /// (60). Prior: 60 (the owner's "literally making crosses").
    pub cross_angle: f64,
    /// WEAVE_ARMS (up, down, new): rows above and below the ring, arms that climb columns, at most `new` views a
    /// clip. *c5-measured*: new 2 (far views from one picture went wrong past ~20 degrees); down 1 (undersides).
    pub arms: Option<(i32, i32, usize)>,
    /// WEAVE_ONCE: a clip made twice is not chosen a third time. Prior: on.
    pub once: bool,
    /// The ring-retry fix: no view made twice is asked for again by the ring, and every view the ring holds is one
    /// that holds (not doubted, not retired). Built, off until it proves out (plan 2.2).
    pub ring_retry: bool,
    /// A view asked for this many times is not asked for again by the arms, rows and ring (2).
    pub retry_limit: u32,
    /// Degrees: the root starts clips into every node this near it (13).
    pub hero_reach: f64,
    /// Views a growing clip starts on (2).
    pub head_len: usize,
    /// The fit's mark from which a view is redone (.4) and how often at most (2).
    pub mark: f64,
    pub redo: u32,
    pub w: Weights,
}

/// Score weights of the choosers (c5's, unchanged; most encode an order of priorities).
#[derive(Clone, Debug, PartialEq)]
pub struct Weights {
    /// grow: below the horizon, clips from the root, new views, held views, ending held, toward a mark's side
    pub grow: [f64; 6],
    /// cross walk: doubtful views redone, nearest the root
    pub cross: [f64; 2],
    /// repair: held by doubt, most wanted, wanted sum, from the mark's side, fresh links, sharp turn, held wanted, depth
    pub repair: [f64; 8],
    /// ring: clips from the root, meeting the other end (links), stalling (links), off the band's middle
    pub ring: [f64; 4],
    /// arm: going down, clips from the root, seed doubted, seed's camera off (per degree)
    pub arm: [f64; 4],
    /// row: per row from the ring, below the ring, clips from the root, per held view
    pub row: [f64; 4],
}

/// The yield planner (WEAVE_YIELD): growing clips chosen for the new views they are likely to keep. Built, off until
/// it proves out (plan 2.2).
#[derive(Clone, Debug, PartialEq)]
pub struct Yield {
    pub on: bool,
    /// A view the judge has failed this many times is parked until a view within `park_deg` is kept (2, 15).
    pub park: usize,
    pub park_deg: f64,
    /// P(keep) = 1 / (1 + exp(-(a + b min(deg, deg_cap) / 10 + c min(fails, fails_cap) / 2))). *c5-measured* on 122
    /// views judged by Claude (leave-one-clip-out AUC .72): a prior for the run's own calibration.
    pub coef: (f64, f64, f64),
    pub deg_cap: f64,
    pub fails_cap: f64,
}

/// Refinement from the fit's measurements and the held-out map (car_refine).
#[derive(Clone, Debug, PartialEq)]
pub struct Refine {
    pub on: bool,
    /// Growing clips before any refinement (8); one clip in `every` while growing is possible (3).
    pub after: usize,
    pub every: usize,
    /// The least score worth a clip (1), the weight of cover actions (1), the score from which a view of the first
    /// clip is redone (2).
    pub min: f64,
    pub cover: f64,
    pub root: f64,
    /// Degrees: the views around a view (15); a node nearer than `gap` to a view is no hole (4).
    pub near: f64,
    pub gap: f64,
    /// A pair counts where one view shows at least this share of the other's object (.15).
    pub share: f64,
    /// The held-out map's actions first (WEAVE_REFINE_HELD); on the glass (a region that shows what is around it) the
    /// need counts `held_glass` of itself (.3). *c5-measured*: the cabin; a region flag the map sets, any object.
    pub held: bool,
    pub held_glass: f64,
}

/// The guides' framing (WEAVE_AIM=object, WEAVE_MARGIN_UP, WEAVE_CLIMB_ASK, WEAVE_EDGE).
#[derive(Clone, Debug, PartialEq)]
pub struct Framing {
    /// The object's middle in the middle of every guide, with this share of the frame free on each side (.06).
    pub margin: f64,
    /// More margin on the side a camera climbed past its given pictures: this share of the frame height per unit of
    /// sine climbed (.1). *c5-measured*: the video model drew the far end higher than the relief from above.
    pub margin_up: Option<f64>,
    /// A clip holding one picture that climbs more than `climb_min` degrees has its guides drawn `climb_ask` times as
    /// far up (1.35, 4; clamped to `climb_cap`, 80). *c5-measured*: a one-picture relief climbs ~0.6 of the way.
    pub climb_ask: f64,
    pub climb_min: f64,
    pub climb_cap: f64,
    /// A new view whose object comes nearer than this share of the frame height to an edge is set aside (24 px of 720).
    pub edge: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub frame: Frame,
    pub shell: Shell,
    pub choose: Choose,
    pub yld: Yield,
    pub refine: Refine,
    pub framing: Framing,
    /// WEAVE_RELAX: voids closed by moving nodes not made yet, where one is larger than `relax_deg` (7).
    pub relax: bool,
    pub relax_deg: f64,
    /// The admission and edge notes make views doubtful (WEAVE_ADMIT, WEAVE_EDGE).
    pub admit_notes: bool,
    pub edge_notes: bool,
}

impl Config {
    /// c5's weave as it ran on 2026-12-07 (start_c5.sh): every rule of plan 2.1 on, the ring-retry fix on (it is in
    /// the live code), the yield planner on (WEAVE_YIELD=1 from its restart).
    pub fn c5() -> Config {
        Config {
            frame: Frame { width: 1280.0, height: 720.0, frames: 17, between: 3 },
            shell: Shell {
                radius: 9.0,
                link: 12.66,
                clear: 3.5,
                cross_mid: 13.0,
                gap: 6.6,
                drop: 6.0,
                keep_apart: 6.0,
                snap_margin: 1.5,
                roll_max: 22.0,
                turn_max: 50.0,
                same: 2.0,
                horizon: -10.0,
                allow_below: false,
                overlap_min: 0.93,
                fit_off: 13.0,
                shift: 100.0 / 1280.0,
                lens: (0.8, 1.2),
                by_size: true,
                drop_depth: 0.15,
                carry_sweeps: 40,
                carry_share: 0.8,
                head_sharp: 0.0,
                head_same: 0.0,
                drops_before_keep: 2,
                keep_placed: true,
                grid_cells_kept: false,
            },
            choose: Choose {
                level: Some((5.0, 12.0)),
                ring: Some((0.0, 30.0)),
                cross_angle: 60.0,
                arms: Some((4, 1, 2)),
                once: true,
                ring_retry: true,
                retry_limit: 2,
                hero_reach: 13.0,
                head_len: 2,
                mark: 0.4,
                redo: 2,
                w: Weights {
                    grow: [-10000.0, -100.0, 1.0, 0.25, 0.8, 3.0],
                    cross: [2.0, -0.3],
                    repair: [-3.0, 1.0, 0.5, 1.5, 0.3, -0.5, -0.5, -0.5],
                    ring: [-8.0, 2.0, -2.0, -1.0],
                    arm: [-6.0, -2.0, -3.0, -0.2],
                    row: [-10.0, -5.0, -2.0, 1.0],
                },
            },
            yld: Yield { on: true, park: 2, park_deg: 15.0, coef: (1.769, -1.219, -0.892), deg_cap: 40.0, fails_cap: 4.0 },
            refine: Refine { on: true, after: 8, every: 3, min: 1.0, cover: 1.0, root: 2.0, near: 15.0, gap: 4.0, share: 0.15, held: true, held_glass: 0.3 },
            framing: Framing { margin: 0.06, margin_up: Some(0.1), climb_ask: 1.35, climb_min: 4.0, climb_cap: 80.0, edge: 24.0 / 720.0 },
            relax: true,
            relax_deg: 7.0,
            admit_notes: true,
            edge_notes: true,
        }
    }

    /// c5 before the ring-retry fix and the yield planner (car_weave 55d156a4).
    pub fn c5_before_fixes() -> Config {
        let mut c = Config::c5();
        c.choose.ring_retry = false;
        c.yld.on = false;
        c
    }

    /// The same numbers carried to a lattice whose median spacing is `step` degrees (c5: 8.73): every angle that is a
    /// share of the spacing (links, gaps, clearances, snapping, the root's reach, the fit's tolerance, refinement's
    /// neighbourhood). Angles about the picture (roll, turn) and the ring's band stay.
    pub fn scaled_to(mut self, step: f64) -> Config {
        let s = step / 8.73;
        let sh = &mut self.shell;
        for x in [&mut sh.link, &mut sh.clear, &mut sh.cross_mid, &mut sh.gap, &mut sh.drop, &mut sh.keep_apart, &mut sh.snap_margin, &mut sh.same] {
            *x *= s;
        }
        self.relax_deg *= s;
        self.refine.gap *= s;
        self.refine.near *= s;
        self.choose.hero_reach *= s;
        self.shell.fit_off *= s;
        self
    }
}

impl Default for Config {
    /// The general prior: c5's rules of plan 2.1, with the two in progress (ring-retry fix, yield planner) off.
    fn default() -> Config {
        let mut c = Config::c5();
        c.choose.ring_retry = false;
        c.yld.on = false;
        c.shell.grid_cells_kept = true;
        c
    }
}
