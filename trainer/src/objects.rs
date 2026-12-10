//! The made-up subjects: small objects built from signed-distance shapes and coloured by rules. Each stands on
//! the floor (y = 0, y up) and fits in a sphere of about 1.3 around the middle of its box, so one camera rig
//! frames them all.

use crate::geom::*;
use crate::num::F;

/// The objects on offer, in the page's order. The first is the default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Object {
    Robot,
    Chair,
    Mug,
    Lamp,
    Cactus,
    Vehicle,
}

pub const OBJECTS: [Object; 6] = [Object::Robot, Object::Chair, Object::Mug, Object::Lamp, Object::Cactus, Object::Vehicle];

/// A surface's look: base colour, shine, and whether it gives its own light.
pub type Look = (V3, F, bool);

#[inline(always)]
fn sd_round_box(p: V3, b: V3, r: F) -> F {
    let qx = p.x.abs() - b.x;
    let qy = p.y.abs() - b.y;
    let qz = p.z.abs() - b.z;
    let (ox, oy, oz) = (qx.max(0.0), qy.max(0.0), qz.max(0.0));
    (ox * ox + oy * oy + oz * oz).sqrt() + qx.max(qy.max(qz)).min(0.0) - r
}

/// A cylinder along z (radius r, half-length h) with its edges rounded by e.
#[inline(always)]
fn sd_cyl_z(p: V3, r: F, h: F, e: F) -> F {
    let dx = (p.x * p.x + p.y * p.y).sqrt() - r + e;
    let dz = p.z.abs() - h + e;
    let (ox, oz) = (dx.max(0.0), dz.max(0.0));
    (ox * ox + oz * oz).sqrt() + dx.max(dz).min(0.0) - e
}

/// A cylinder along y.
#[inline(always)]
fn sd_cyl_y(p: V3, r: F, h: F, e: F) -> F {
    sd_cyl_z(v3(p.x, p.z, p.y), r, h, e)
}

#[inline(always)]
fn sd_capsule(p: V3, a: V3, b: V3, r: F) -> F {
    let pa = p - a;
    let ba = b - a;
    let h = (pa.dot(ba) / ba.dot(ba)).clamp(0.0, 1.0);
    (pa - ba * h).len() - r
}

/// A cone along y cut flat at both ends: half-height h, radius r1 at the bottom and r2 at the top.
#[inline(always)]
fn sd_capped_cone(p: V3, h: F, r1: F, r2: F) -> F {
    let qx = (p.x * p.x + p.z * p.z).sqrt();
    let qy = p.y;
    let (k1x, k1y) = (r2, h);
    let (k2x, k2y) = (r2 - r1, 2.0 * h);
    let cax = qx - qx.min(if qy < 0.0 { r1 } else { r2 });
    let cay = qy.abs() - h;
    let t = (((k1x - qx) * k2x + (k1y - qy) * k2y) / (k2x * k2x + k2y * k2y)).clamp(0.0, 1.0);
    let (cbx, cby) = (qx - k1x + k2x * t, qy - k1y + k2y * t);
    let s = if cbx < 0.0 && cay < 0.0 { -1.0 } else { 1.0 };
    s * (cax * cax + cay * cay).min(cbx * cbx + cby * cby).sqrt()
}

/// An ellipsoid (a close bound, not exact).
#[inline(always)]
fn sd_ellipsoid(p: V3, r: V3) -> F {
    let k0 = v3(p.x / r.x, p.y / r.y, p.z / r.z).len();
    let k1 = v3(p.x / (r.x * r.x), p.y / (r.y * r.y), p.z / (r.z * r.z)).len();
    k0 * (k0 - 1.0) / k1.max(1e-9)
}

#[inline(always)]
fn smin(a: F, b: F, k: F) -> F {
    let h = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0);
    b + (a - b) * h - k * h * (1.0 - h)
}

#[inline(always)]
fn smax(a: F, b: F, k: F) -> F {
    -smin(-a, -b, k)
}

/// Keeps the nearer of two parts.
#[inline(always)]
fn near(best: &mut (F, u8), d: F, m: u8) {
    if d < best.0 {
        *best = (d, m);
    }
}

const fn c(r: F, g: F, b: F) -> V3 {
    v3(r, g, b)
}

impl Object {
    pub fn from_index(i: u32) -> Object {
        OBJECTS[(i as usize).min(OBJECTS.len() - 1)]
    }

    pub fn name(self) -> &'static str {
        match self {
            Object::Robot => "robot",
            Object::Chair => "chair",
            Object::Mug => "mug",
            Object::Lamp => "lamp",
            Object::Cactus => "cactus",
            Object::Vehicle => "vehicle",
        }
    }

    /// A box the object lies inside, with room to spare.
    pub fn bounds(self) -> (V3, V3) {
        match self {
            Object::Robot => (v3(-0.78, -0.01, -0.35), v3(0.78, 2.17, 0.38)),
            Object::Chair => (v3(-0.52, -0.01, -0.52), v3(0.52, 1.97, 0.52)),
            Object::Mug => (v3(-0.64, -0.01, -0.64), v3(1.01, 1.37, 0.64)),
            Object::Lamp => (v3(-0.68, -0.01, -0.68), v3(0.68, 1.90, 0.68)),
            Object::Cactus => (v3(-0.65, -0.01, -0.55), v3(0.60, 2.02, 0.55)),
            Object::Vehicle => (v3(-1.14, 0.05, -0.58), v3(1.14, 0.93, 0.58)),
        }
    }

    /// The point the planned cameras look at: the middle of the box.
    pub fn centre(self) -> V3 {
        let (a, b) = self.bounds();
        (a + b) * 0.5
    }

    /// Distance to the object and the part nearest.
    pub fn map(self, p: V3) -> (F, u8) {
        match self {
            Object::Robot => robot(p),
            Object::Chair => chair(p),
            Object::Mug => mug(p),
            Object::Lamp => lamp(p),
            Object::Cactus => cactus(p),
            Object::Vehicle => vehicle(p),
        }
    }

    /// The colour at a surface point of part m.
    pub fn look(self, p: V3, n: V3, m: u8) -> Look {
        match self {
            Object::Robot => robot_look(p, n, m),
            Object::Chair => chair_look(p, n, m),
            Object::Mug => mug_look(p, n, m),
            Object::Lamp => lamp_look(p, n, m),
            Object::Cactus => cactus_look(p, n, m),
            Object::Vehicle => vehicle_look(p, n, m),
        }
    }
}

// A toy robot facing +z: feet, legs, a body with a panel, a head with two lit eyes and an antenna, arms.
const R_BODY: u8 = 0;
const R_PANEL: u8 = 1;
const R_METAL: u8 = 2;
const R_EYE: u8 = 3;
const R_TIP: u8 = 4;
const R_DARK: u8 = 5;
const R_HEAD: u8 = 6;

fn robot(p: V3) -> (F, u8) {
    let sx = p.x.abs();
    let q = v3(sx, p.y, p.z);
    let mut b = (sd_round_box(p - v3(0.0, 1.0, 0.0), v3(0.40, 0.36, 0.25), 0.08), R_BODY);
    near(&mut b, sd_round_box(p - v3(0.0, 1.05, 0.31), v3(0.24, 0.17, 0.03), 0.02), R_PANEL);
    near(&mut b, sd_round_box(q - v3(0.22, 0.09, 0.05), v3(0.13, 0.06, 0.20), 0.03), R_DARK);
    near(&mut b, sd_cyl_y(q - v3(0.22, 0.40, 0.0), 0.085, 0.26, 0.02), R_METAL);
    near(&mut b, sd_cyl_y(p - v3(0.0, 1.45, 0.0), 0.08, 0.08, 0.01), R_METAL);
    near(&mut b, sd_round_box(p - v3(0.0, 1.68, 0.0), v3(0.27, 0.17, 0.21), 0.07), R_HEAD);
    near(&mut b, (q - v3(0.12, 1.72, 0.27)).len() - 0.065, R_EYE);
    near(&mut b, sd_cyl_y(p - v3(0.0, 1.95, 0.0), 0.022, 0.09, 0.0), R_METAL);
    near(&mut b, (p - v3(0.0, 2.08, 0.0)).len() - 0.06, R_TIP);
    near(&mut b, sd_capsule(q, v3(0.50, 1.26, 0.0), v3(0.60, 0.86, 0.06), 0.075), R_METAL);
    near(&mut b, (q - v3(0.62, 0.74, 0.07)).len() - 0.10, R_DARK);
    b
}

fn robot_look(p: V3, n: V3, m: u8) -> Look {
    match m {
        R_BODY => {
            if (p.y - 0.74).abs() < 0.035 || (p.y - 1.27).abs() < 0.03 {
                return (c(0.85, 0.85, 0.82), 0.3, false); // light seams round the body
            }
            (c(0.16, 0.36, 0.78), 0.35, false)
        }
        R_PANEL => {
            if n.z > 0.7 {
                // three buttons and a slot
                for (bx, col) in [(-0.13, c(0.90, 0.15, 0.10)), (0.0, c(0.15, 0.75, 0.25)), (0.13, c(0.95, 0.85, 0.15))] {
                    if (p.x - bx) * (p.x - bx) + (p.y - 1.12) * (p.y - 1.12) < 0.045 * 0.045 {
                        return (col, 0.2, true);
                    }
                }
                if (p.y - 0.97).abs() < 0.025 && p.x.abs() < 0.16 {
                    return (c(0.08, 0.08, 0.09), 0.1, false);
                }
            }
            (c(0.92, 0.72, 0.12), 0.3, false)
        }
        R_HEAD => {
            if n.z > 0.7 && (p.y - 1.57).abs() < 0.03 && p.x.abs() < 0.15 {
                return (c(0.08, 0.08, 0.09), 0.1, false); // mouth
            }
            (c(0.80, 0.81, 0.84), 0.5, false)
        }
        R_EYE => (c(0.35, 0.95, 1.0), 0.0, true),
        R_TIP => (c(1.0, 0.25, 0.18), 0.0, true),
        R_DARK => (c(0.12, 0.12, 0.14), 0.15, false),
        _ => (c(0.55, 0.56, 0.60), 0.6, false),
    }
}

// A wooden chair with a checked cushion; its back faces -z.
const C_WOOD: u8 = 0;
const C_CUSHION: u8 = 1;

fn chair(p: V3) -> (F, u8) {
    let sx = p.x.abs();
    let sz = p.z.abs();
    let mut w = sd_round_box(v3(sx - 0.40, p.y - 0.45, sz - 0.40), v3(0.045, 0.438, 0.045), 0.012);
    w = w.min(sd_round_box(v3(sx - 0.40, p.y - 0.975, p.z + 0.40), v3(0.045, 0.963, 0.045), 0.012));
    w = w.min(sd_round_box(p - v3(0.0, 0.93, 0.0), v3(0.48, 0.045, 0.48), 0.02));
    w = w.min(sd_round_box(p - v3(0.0, 1.82, -0.40), v3(0.44, 0.09, 0.035), 0.02));
    w = w.min(sd_round_box(p - v3(0.0, 1.38, -0.40), v3(0.44, 0.035, 0.03), 0.01));
    for sx0 in [-0.2, 0.0, 0.2] {
        w = w.min(sd_round_box(p - v3(sx0, 1.58, -0.40), v3(0.035, 0.22, 0.022), 0.01));
    }
    w = w.min(sd_round_box(v3(sx - 0.40, p.y - 0.25, p.z), v3(0.022, 0.022, 0.40), 0.005));
    w = w.min(sd_round_box(v3(p.x, p.y - 0.25, sz - 0.40), v3(0.40, 0.022, 0.022), 0.005));
    let mut b = (w, C_WOOD);
    near(&mut b, sd_round_box(p - v3(0.0, 1.02, 0.03), v3(0.38, 0.03, 0.38), 0.06), C_CUSHION);
    b
}

fn chair_look(p: V3, _n: V3, m: u8) -> Look {
    if m == C_CUSHION {
        let cell = ((p.x / 0.13 + 10.0).floor() + (p.z / 0.13 + 10.0).floor()) as i32;
        if cell % 2 == 0 {
            return (c(0.78, 0.16, 0.12), 0.1, false);
        }
        return (c(0.90, 0.86, 0.76), 0.1, false);
    }
    let grain = 0.92 + 0.08 * (p.y * 38.0 + (p.x * 6.0 + p.z * 5.0).sin() * 2.0).sin();
    (c(0.56, 0.33, 0.16) * grain, 0.25, false)
}

// A mug with coffee in it; the handle points to +x.
const M_GLAZE: u8 = 0;
const M_COFFEE: u8 = 1;

fn mug(p: V3) -> (F, u8) {
    let outer = sd_cyl_y(p - v3(0.0, 0.675, 0.0), 0.62, 0.675, 0.06);
    let inner = sd_cyl_y(p - v3(0.0, 0.80, 0.0), 0.54, 0.70, 0.05);
    let cup = smax(outer, -inner, 0.02);
    let (hx, hy) = (p.x - 0.62, p.y - 0.70);
    let ring = v3((hx * hx + hy * hy).sqrt() - 0.29, p.z, 0.0).len() - 0.07;
    let handle = smax(ring, 0.60 - p.x, 0.02);
    let mut b = (smin(cup, handle, 0.04), M_GLAZE);
    near(&mut b, sd_cyl_y(p - v3(0.0, 0.62, 0.0), 0.545, 0.43, 0.0), M_COFFEE);
    b
}

fn mug_look(p: V3, _n: V3, m: u8) -> Look {
    if m == M_COFFEE {
        return (c(0.22, 0.12, 0.06), 0.7, false);
    }
    let r = (p.x * p.x + p.z * p.z).sqrt();
    if r < 0.575 && p.y > 0.1 {
        return (c(0.93, 0.91, 0.86), 0.4, false); // inside
    }
    if p.y < 0.07 {
        return (c(0.70, 0.64, 0.55), 0.0, false); // unglazed foot
    }
    if (p.y - 1.0).abs() < 0.07 {
        return (c(0.10, 0.16, 0.42), 0.5, false); // band
    }
    if p.x < 0.6 && p.y > 0.18 && p.y < 0.88 {
        // white dots in rows round the side
        let a = p.z.atan2(p.x);
        let row = ((p.y - 0.18) / 0.23).floor();
        let u = a / std::f64::consts::TAU as F * 14.0 + 0.5 * row;
        let du = (u - u.round()) * std::f64::consts::TAU as F * 0.62 / 14.0;
        let dv = (p.y - 0.18) - (row + 0.5) * 0.23;
        if du * du + dv * dv < 0.06 * 0.06 {
            return (c(0.95, 0.94, 0.90), 0.5, false);
        }
    }
    (c(0.93, 0.66, 0.10), 0.5, false)
}

// A table lamp: a brass foot and stem, a pleated shade, a lit bulb.
const L_BRASS: u8 = 0;
const L_SHADE: u8 = 1;
const L_BULB: u8 = 2;

fn lamp(p: V3) -> (F, u8) {
    let foot = sd_cyl_y(p - v3(0.0, 0.05, 0.0), 0.45, 0.05, 0.03);
    let dome = sd_ellipsoid(p - v3(0.0, 0.10, 0.0), v3(0.28, 0.10, 0.28));
    let stem = sd_cyl_y(p - v3(0.0, 0.72, 0.0), 0.045, 0.62, 0.0);
    let knob = (p - v3(0.0, 0.62, 0.0)).len() - 0.08;
    let socket = sd_cyl_y(p - v3(0.0, 1.30, 0.0), 0.07, 0.06, 0.01);
    let mut b = (smin(foot, dome, 0.04).min(stem).min(knob).min(socket), L_BRASS);
    let cone = sd_capped_cone(p - v3(0.0, 1.56, 0.0), 0.32, 0.64, 0.36);
    let shade = smax(cone.abs() - 0.015, (p.y - 1.56).abs() - 0.30, 0.005);
    near(&mut b, shade, L_SHADE);
    near(&mut b, (p - v3(0.0, 1.44, 0.0)).len() - 0.12, L_BULB);
    b
}

fn lamp_look(p: V3, n: V3, m: u8) -> Look {
    match m {
        L_SHADE => {
            let inward = n.x * p.x + n.z * p.z < 0.0;
            if inward {
                return (c(1.0, 0.86, 0.62), 0.0, true); // lit from inside
            }
            if (p.y - 1.27).abs() < 0.03 || (p.y - 1.85).abs() < 0.03 {
                return (c(0.95, 0.90, 0.80), 0.1, false); // trim
            }
            let pleat = 0.9 + 0.1 * (p.z.atan2(p.x) * 24.0).cos();
            (c(0.12, 0.42, 0.44) * pleat, 0.05, false)
        }
        L_BULB => (c(1.0, 0.95, 0.80), 0.0, true),
        _ => (c(0.78, 0.60, 0.28), 0.7, false),
    }
}

// A potted cactus with two arms and a flower.
const K_POT: u8 = 0;
const K_SOIL: u8 = 1;
const K_PLANT: u8 = 2;
const K_FLOWER: u8 = 3;

fn cactus(p: V3) -> (F, u8) {
    let pot = sd_capped_cone(p - v3(0.0, 0.31, 0.0), 0.31, 0.36, 0.46);
    let rim = sd_cyl_y(p - v3(0.0, 0.62, 0.0), 0.51, 0.07, 0.02);
    let hollow = sd_cyl_y(p - v3(0.0, 0.80, 0.0), 0.42, 0.40, 0.0);
    let mut b = (smax(smin(pot, rim, 0.02), -hollow, 0.01), K_POT);
    near(&mut b, sd_cyl_y(p - v3(0.0, 0.52, 0.0), 0.44, 0.04, 0.0), K_SOIL);
    let a = p.z.atan2(p.x);
    let rib = 0.015 * (a * 12.0).cos();
    let mut plant = sd_capsule(p, v3(0.0, 0.50, 0.0), v3(0.0, 1.62, 0.0), 0.24 + rib);
    let left = sd_capsule(p, v3(-0.18, 1.00, 0.0), v3(-0.48, 1.04, 0.0), 0.12).min(sd_capsule(p, v3(-0.48, 1.04, 0.0), v3(-0.48, 1.42, 0.0), 0.12));
    let right = sd_capsule(p, v3(0.18, 1.20, 0.0), v3(0.44, 1.22, 0.0), 0.11).min(sd_capsule(p, v3(0.44, 1.22, 0.0), v3(0.44, 1.60, 0.0), 0.11));
    plant = smin(plant, left.min(right), 0.05);
    near(&mut b, plant * 0.9, K_PLANT);
    near(&mut b, sd_ellipsoid(p - v3(0.0, 1.88, 0.0), v3(0.15, 0.07, 0.15)), K_FLOWER);
    b
}

fn cactus_look(p: V3, n: V3, m: u8) -> Look {
    match m {
        K_POT => {
            if p.y > 0.55 && n.y > -0.5 {
                return (c(0.80, 0.45, 0.28), 0.1, false); // rim
            }
            if (p.y - 0.30).abs() < 0.04 {
                return (c(0.92, 0.88, 0.80), 0.1, false); // painted band
            }
            (c(0.70, 0.34, 0.19), 0.1, false)
        }
        K_SOIL => (c(0.17, 0.11, 0.07), 0.0, false),
        K_FLOWER => {
            let r = ((p.x * p.x + p.z * p.z).sqrt()) / 0.15;
            if r < 0.35 && n.y > 0.3 {
                return (c(0.98, 0.82, 0.20), 0.1, false);
            }
            (c(0.95, 0.32, 0.58), 0.2, false)
        }
        _ => {
            let groove = 0.5 + 0.5 * (p.z.atan2(p.x) * 12.0).cos();
            let base = c(0.12, 0.33, 0.14) * (1.0 - groove) + c(0.27, 0.58, 0.27) * groove;
            (base, 0.2, false)
        }
    }
}

// A small vehicle: x is forward, y up, z across; symmetric in z, and its wheels in x.
const V_SHELL: u8 = 0;
const V_WHEEL: u8 = 1;
const V_HEAD: u8 = 2;
const V_TAIL: u8 = 3;
const V_WING: u8 = 4;

fn vehicle(p: V3) -> (F, u8) {
    let sx = p.x.abs();
    let sz = p.z.abs();
    let mut body = sd_round_box(p - v3(0.0, 0.40, 0.0), v3(0.98, 0.15, 0.42), 0.08);
    let arch = sd_cyl_z(v3(sx - 0.62, p.y - 0.27, sz - 0.50), 0.25, 0.16, 0.0);
    body = smax(body, -arch, 0.03);
    let mut cabin = sd_round_box(p - v3(-0.12, 0.70, 0.0), v3(0.52, 0.10, 0.33), 0.08);
    let front = (p.x + p.y - 1.03) * 0.707_106_8;
    let back = -0.768 * p.x + 0.640 * p.y - 0.909;
    cabin = smax(cabin, front.max(back), 0.04);
    let mut b = (smin(body, cabin, 0.07), V_SHELL);
    near(&mut b, sd_cyl_z(v3(sx - 0.62, p.y - 0.27, sz - 0.43), 0.19, 0.085, 0.035), V_WHEEL);
    near(&mut b, v3(p.x - 1.03, p.y - 0.43, sz - 0.27).len() - 0.065, V_HEAD);
    near(&mut b, sd_round_box(v3(p.x + 1.058, p.y - 0.47, sz - 0.28), v3(0.012, 0.03, 0.085), 0.01), V_TAIL);
    let wing = sd_round_box(p - v3(-0.90, 0.74, 0.0), v3(0.11, 0.012, 0.40), 0.01);
    let post = sd_round_box(v3(p.x + 0.88, p.y - 0.66, sz - 0.24), v3(0.025, 0.07, 0.015), 0.005);
    near(&mut b, wing.min(post), V_WING);
    b
}

fn vehicle_look(p: V3, n: V3, m: u8) -> Look {
    match m {
        V_SHELL => {
            if n.y < -0.65 {
                return (c(0.07, 0.07, 0.08), 0.0, false); // underside
            }
            if p.y > 0.635 && p.y < 0.80 {
                return (c(0.10, 0.13, 0.19), 0.6, false); // glass
            }
            if p.y < 0.29 {
                return (c(0.16, 0.16, 0.18), 0.05, false); // side skirts
            }
            if n.y > 0.5 && p.z.abs() < 0.075 {
                return (c(0.92, 0.92, 0.90), 0.3, false); // stripe
            }
            if n.z.abs() > 0.7 && p.y < 0.6 {
                let r = ((p.x - 0.02) * (p.x - 0.02) + (p.y - 0.43) * (p.y - 0.43)).sqrt();
                if r < 0.045 {
                    return (c(0.08, 0.08, 0.09), 0.2, false); // roundel on each door
                }
                if r < 0.10 {
                    return (c(0.92, 0.92, 0.90), 0.3, false);
                }
            }
            if p.x > 1.0 && p.z.abs() < 0.17 && p.y > 0.30 && p.y < 0.42 {
                return (c(0.06, 0.06, 0.07), 0.1, false); // grille
            }
            (c(0.80, 0.09, 0.07), 0.35, false) // paint
        }
        V_WHEEL => {
            let qx = p.x.abs() - 0.62;
            let qy = p.y - 0.27;
            let r = (qx * qx + qy * qy).sqrt();
            if p.z.abs() > 0.49 && r < 0.12 {
                let spoke = r < 0.035 || (5.0 * qy.atan2(qx)).cos() > 0.2;
                if spoke {
                    return (c(0.78, 0.78, 0.80), 0.4, false);
                }
                return (c(0.15, 0.15, 0.16), 0.1, false);
            }
            (c(0.06, 0.06, 0.07), 0.05, false)
        }
        V_HEAD => (c(1.0, 0.95, 0.78), 0.0, true),
        V_TAIL => (c(0.90, 0.06, 0.05), 0.0, true),
        _ => (c(0.08, 0.08, 0.09), 0.25, false),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_object_is_inside_its_box_and_stands_on_the_floor() {
        for obj in OBJECTS {
            let (lo, hi) = obj.bounds();
            let n = 64;
            let mut inside = 0;
            for i in 0..n {
                for j in 0..n {
                    for k in 0..n {
                        let f = |a: F, b: F, t: usize| a - 0.3 + (b - a + 0.6) * t as F / n as F;
                        let p = v3(f(lo.x, hi.x, i), f(lo.y, hi.y, j), f(lo.z, hi.z, k));
                        if obj.map(p).0 < 0.0 {
                            inside += 1;
                            assert!(p.x > lo.x && p.x < hi.x && p.y > lo.y && p.y < hi.y && p.z > lo.z && p.z < hi.z, "{obj:?} {p:?}");
                            assert!(p.y > -0.001, "{obj:?} below the floor at {p:?}");
                        }
                    }
                }
            }
            assert!(inside > 2000, "{obj:?}: {inside}");
            // the box fits the cameras' frame: its corners stay within 1.42 of its middle
            assert!(((hi - lo) * 0.5).len() < 1.42, "{obj:?}");
        }
    }
}
