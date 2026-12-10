//! Small vector maths on the unit sphere, and a seeded random source.

use std::ops::{Add, Mul, Neg, Sub};

#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct V3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl V3 {
    pub const fn new(x: f64, y: f64, z: f64) -> V3 {
        V3 { x, y, z }
    }
    pub fn dot(self, o: V3) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    pub fn cross(self, o: V3) -> V3 {
        V3::new(self.y * o.z - self.z * o.y, self.z * o.x - self.x * o.z, self.x * o.y - self.y * o.x)
    }
    pub fn norm(self) -> f64 {
        self.dot(self).sqrt()
    }
    pub fn unit(self) -> V3 {
        let n = self.norm();
        if n > 0.0 {
            self * (1.0 / n)
        } else {
            self
        }
    }
    /// The part of self that lies in the tangent plane at the unit vector p.
    pub fn tangent(self, p: V3) -> V3 {
        self - p * self.dot(p)
    }
}

impl Add for V3 {
    type Output = V3;
    fn add(self, o: V3) -> V3 {
        V3::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}
impl Sub for V3 {
    type Output = V3;
    fn sub(self, o: V3) -> V3 {
        V3::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}
impl Mul<f64> for V3 {
    type Output = V3;
    fn mul(self, s: f64) -> V3 {
        V3::new(self.x * s, self.y * s, self.z * s)
    }
}
impl Neg for V3 {
    type Output = V3;
    fn neg(self) -> V3 {
        V3::new(-self.x, -self.y, -self.z)
    }
}

/// Angle between two unit vectors, radians.
pub fn angle(a: V3, b: V3) -> f64 {
    a.dot(b).clamp(-1.0, 1.0).acos()
}

/// Angle between two direction vectors of any length, degrees (0 when either is zero).
pub fn bend(u: V3, v: V3) -> f64 {
    let d = u.norm() * v.norm();
    if d <= 1e-15 {
        return 0.0;
    }
    (u.dot(v) / d).clamp(-1.0, 1.0).acos().to_degrees()
}

/// A unit vector from azimuth (round the object, from +z towards +x) and elevation, both degrees.
pub fn from_az_el(az: f64, el: f64) -> V3 {
    let (a, e) = (az.to_radians(), el.to_radians());
    V3::new(e.cos() * a.sin(), e.sin(), e.cos() * a.cos())
}

/// Points spread over the whole sphere the way seeds spread in a sunflower: even steps in height, the golden angle
/// round.
pub fn fibonacci(n: usize) -> Vec<V3> {
    let golden = std::f64::consts::PI * (3.0 - 5f64.sqrt());
    (0..n)
        .map(|i| {
            let y = -1.0 + 2.0 * (i as f64 + 0.5) / n as f64;
            let r = (1.0 - y * y).max(0.0).sqrt();
            let a = i as f64 * golden;
            V3::new(r * a.sin(), y, r * a.cos())
        })
        .collect()
}

/// SplitMix64: small, fast, the same numbers on every platform for a given seed.
#[derive(Clone)]
pub struct Rng {
    state: u64,
    spare: Option<f64>,
}

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng { state: seed ^ 0x9E37_79B9_7F4A_7C15, spare: None }
    }
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in (0, 1).
    pub fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    /// Standard normal (Box-Muller).
    pub fn normal(&mut self) -> f64 {
        if let Some(s) = self.spare.take() {
            return s;
        }
        let (u, v) = (self.uniform(), self.uniform());
        let r = (-2.0 * u.ln()).sqrt();
        let t = 2.0 * std::f64::consts::PI * v;
        self.spare = Some(r * t.sin());
        r * t.cos()
    }
    pub fn normal3(&mut self) -> V3 {
        V3::new(self.normal(), self.normal(), self.normal())
    }
}

/// A uniform 3D grid over the cube round the unit sphere: nodes near a direction without looking at every node.
/// Stored flat (cell start offsets and one index list), so building one costs two allocations.
pub struct Grid {
    cell: f64,
    dim: usize,
    start: Vec<u32>,
    items: Vec<u32>,
}

impl Grid {
    /// `reach`: the largest angle (radians) that will be asked for; cells are sized from it.
    pub fn new(points: &[V3], reach: f64) -> Grid {
        let chord = 2.0 * (reach / 2.0).sin();
        let dim = ((2.0 / chord.max(1e-3)).floor() as usize).clamp(1, 48);
        let mut g = Grid { cell: 2.0 / dim as f64, dim, start: vec![0; dim * dim * dim + 1], items: vec![0; points.len()] };
        let keys: Vec<usize> = points.iter().map(|&p| g.key(p)).collect();
        for &k in &keys {
            g.start[k + 1] += 1;
        }
        for i in 1..g.start.len() {
            g.start[i] += g.start[i - 1];
        }
        let mut fill = g.start.clone();
        for (i, &k) in keys.iter().enumerate() {
            g.items[fill[k] as usize] = i as u32;
            fill[k] += 1;
        }
        g
    }
    fn coord(&self, v: f64) -> usize {
        (((v + 1.0) / self.cell).floor().max(0.0) as usize).min(self.dim - 1)
    }
    fn key(&self, p: V3) -> usize {
        (self.coord(p.x) * self.dim + self.coord(p.y)) * self.dim + self.coord(p.z)
    }
    /// Every index whose cell lies within `reach` (radians) of p; the caller measures exact angles.
    pub fn near(&self, p: V3, reach: f64, out: &mut Vec<usize>) {
        out.clear();
        let chord = 2.0 * (reach / 2.0).sin();
        let lo = |v: f64| self.coord(v - chord);
        let hi = |v: f64| self.coord(v + chord);
        for i in lo(p.x)..=hi(p.x) {
            for j in lo(p.y)..=hi(p.y) {
                let row = (i * self.dim + j) * self.dim;
                let (a, b) = (self.start[row + lo(p.z)] as usize, self.start[row + hi(p.z) + 1] as usize);
                out.extend(self.items[a..b].iter().map(|&x| x as usize));
            }
        }
    }
}

/// The median of a list (0 when empty).
pub fn median(v: &[f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let m = s.len() / 2;
    if s.len() % 2 == 1 {
        s[m]
    } else {
        0.5 * (s[m - 1] + s[m])
    }
}

/// Nelder-Mead in two dimensions: the minimum of f near x0, starting from a simplex of the given size.
pub fn nelder_mead2(f: &mut dyn FnMut([f64; 2]) -> f64, x0: [f64; 2], size: f64, max_eval: usize, xtol: f64) -> ([f64; 2], f64) {
    let mut s = [x0, [x0[0] + size, x0[1]], [x0[0], x0[1] + size]];
    let mut fs = [f(s[0]), f(s[1]), f(s[2])];
    let mut evals = 3;
    let lerp = |a: [f64; 2], b: [f64; 2], t: f64| [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
    while evals < max_eval {
        let mut idx = [0usize, 1, 2];
        idx.sort_by(|&a, &b| fs[a].total_cmp(&fs[b]));
        s = [s[idx[0]], s[idx[1]], s[idx[2]]];
        fs = [fs[idx[0]], fs[idx[1]], fs[idx[2]]];
        let spread = (s[1][0] - s[0][0]).abs().max((s[1][1] - s[0][1]).abs()).max((s[2][0] - s[0][0]).abs()).max((s[2][1] - s[0][1]).abs());
        if spread < xtol {
            break;
        }
        let c = [(s[0][0] + s[1][0]) / 2.0, (s[0][1] + s[1][1]) / 2.0];
        let r = lerp(c, s[2], -1.0);
        let fr = f(r);
        evals += 1;
        if fr < fs[0] {
            let e = lerp(c, s[2], -2.0);
            let fe = f(e);
            evals += 1;
            if fe < fr {
                s[2] = e;
                fs[2] = fe;
            } else {
                s[2] = r;
                fs[2] = fr;
            }
        } else if fr < fs[1] {
            s[2] = r;
            fs[2] = fr;
        } else {
            let k = if fr < fs[2] { lerp(c, r, 0.5) } else { lerp(c, s[2], 0.5) };
            let fk = f(k);
            evals += 1;
            if fk < fs[2].min(fr) {
                s[2] = k;
                fs[2] = fk;
            } else {
                for i in 1..3 {
                    s[i] = lerp(s[0], s[i], 0.5);
                    fs[i] = f(s[i]);
                    evals += 1;
                }
            }
        }
    }
    let best = (0..3).min_by(|&a, &b| fs[a].total_cmp(&fs[b])).unwrap();
    (s[best], fs[best])
}
