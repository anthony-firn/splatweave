//! Vectors, 3x3 matrices, rotations and the pinhole camera.

use crate::num::F;
use std::ops::{Add, AddAssign, Mul, Neg, Sub};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct V3 {
    pub x: F,
    pub y: F,
    pub z: F,
}

pub const fn v3(x: F, y: F, z: F) -> V3 {
    V3 { x, y, z }
}

impl V3 {
    #[inline(always)]
    pub fn dot(self, o: V3) -> F {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    #[inline(always)]
    pub fn cross(self, o: V3) -> V3 {
        v3(self.y * o.z - self.z * o.y, self.z * o.x - self.x * o.z, self.x * o.y - self.y * o.x)
    }
    #[inline(always)]
    pub fn len(self) -> F {
        self.dot(self).sqrt()
    }
    #[inline(always)]
    pub fn norm(self) -> V3 {
        self * (1.0 / self.len().max(1e-20))
    }
    #[inline(always)]
    pub fn get(self, i: usize) -> F {
        [self.x, self.y, self.z][i]
    }
    pub fn from_slice(s: &[F]) -> V3 {
        v3(s[0], s[1], s[2])
    }
    #[inline(always)]
    pub fn mul_elem(self, o: V3) -> V3 {
        v3(self.x * o.x, self.y * o.y, self.z * o.z)
    }
}

impl Add for V3 {
    type Output = V3;
    #[inline(always)]
    fn add(self, o: V3) -> V3 {
        v3(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}
impl AddAssign for V3 {
    #[inline(always)]
    fn add_assign(&mut self, o: V3) {
        self.x += o.x;
        self.y += o.y;
        self.z += o.z;
    }
}
impl Sub for V3 {
    type Output = V3;
    #[inline(always)]
    fn sub(self, o: V3) -> V3 {
        v3(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}
impl Mul<F> for V3 {
    type Output = V3;
    #[inline(always)]
    fn mul(self, s: F) -> V3 {
        v3(self.x * s, self.y * s, self.z * s)
    }
}
impl Neg for V3 {
    type Output = V3;
    #[inline(always)]
    fn neg(self) -> V3 {
        v3(-self.x, -self.y, -self.z)
    }
}

pub type M3 = [[F; 3]; 3];

pub const IDENT: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

#[inline(always)]
pub fn mv(m: &M3, v: V3) -> V3 {
    v3(
        m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
        m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
        m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z,
    )
}

/// m^T v
#[inline(always)]
pub fn mtv(m: &M3, v: V3) -> V3 {
    v3(
        m[0][0] * v.x + m[1][0] * v.y + m[2][0] * v.z,
        m[0][1] * v.x + m[1][1] * v.y + m[2][1] * v.z,
        m[0][2] * v.x + m[1][2] * v.y + m[2][2] * v.z,
    )
}

#[inline(always)]
pub fn mm(a: &M3, b: &M3) -> M3 {
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    r
}

#[inline(always)]
pub fn tr(a: &M3) -> M3 {
    [[a[0][0], a[1][0], a[2][0]], [a[0][1], a[1][1], a[2][1]], [a[0][2], a[1][2], a[2][2]]]
}

/// The rotation exp([w]x) (Rodrigues).
pub fn rodrigues(w: V3) -> M3 {
    let th = w.len();
    if th < 1e-12 {
        return [[1.0, -w.z, w.y], [w.z, 1.0, -w.x], [-w.y, w.x, 1.0]];
    }
    let k = w * (1.0 / th);
    let (s, c) = (th.sin(), th.cos());
    let v = 1.0 - c;
    [
        [c + k.x * k.x * v, k.x * k.y * v - k.z * s, k.x * k.z * v + k.y * s],
        [k.y * k.x * v + k.z * s, c + k.y * k.y * v, k.y * k.z * v - k.x * s],
        [k.z * k.x * v - k.y * s, k.z * k.y * v + k.x * s, c + k.z * k.z * v],
    ]
}

/// The angle of a rotation matrix, in radians.
pub fn rot_angle(r: &M3) -> F {
    (((r[0][0] + r[1][1] + r[2][2]) - 1.0) * 0.5).clamp(-1.0, 1.0).acos()
}

/// The rotation vector (axis times angle) of a rotation matrix; for the small angles it is used on.
pub fn rot_log(r: &M3) -> V3 {
    let th = rot_angle(r);
    let w = v3(r[2][1] - r[1][2], r[0][2] - r[2][0], r[1][0] - r[0][1]);
    if th < 1e-6 {
        return w * 0.5;
    }
    w * (th / (2.0 * th.sin()))
}

/// Rotation matrix of a unit quaternion (w, x, y, z).
#[inline(always)]
pub fn quat_mat(q: [F; 4]) -> M3 {
    let [w, x, y, z] = q;
    [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ]
}

/// The gradient of a loss with respect to a unit quaternion, given its gradient with respect to the matrix.
#[inline(always)]
pub fn quat_mat_back(q: [F; 4], g: &M3) -> [F; 4] {
    let [w, x, y, z] = q;
    let dw = 2.0 * (-z * g[0][1] + y * g[0][2] + z * g[1][0] - x * g[1][2] - y * g[2][0] + x * g[2][1]);
    let dx = 2.0 * (y * g[0][1] + z * g[0][2] + y * g[1][0] - 2.0 * x * g[1][1] - w * g[1][2] + z * g[2][0] + w * g[2][1] - 2.0 * x * g[2][2]);
    let dy = 2.0 * (-2.0 * y * g[0][0] + x * g[0][1] + w * g[0][2] + x * g[1][0] + z * g[1][2] - w * g[2][0] + z * g[2][1] - 2.0 * y * g[2][2]);
    let dz = 2.0 * (-2.0 * z * g[0][0] - w * g[0][1] + x * g[0][2] + w * g[1][0] - 2.0 * z * g[1][1] + y * g[1][2] + x * g[2][0] + y * g[2][1]);
    [dw, dx, dy, dz]
}

/// A quaternion that turns the z axis onto the unit vector n (a flat Gaussian's thin axis onto a normal).
pub fn quat_z_to(n: V3) -> [F; 4] {
    let z = v3(0.0, 0.0, 1.0);
    let d = z.dot(n);
    if d < -0.999_999 {
        return [0.0, 1.0, 0.0, 0.0];
    }
    let a = z.cross(n);
    let q = [1.0 + d, a.x, a.y, a.z];
    let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    [q[0] / l, q[1] / l, q[2] / l, q[3] / l]
}

/// A pinhole camera: x right, y down, z forward (the OpenCV convention). A world point p is at R p + t in the
/// camera, and at (fx x/z + cx, fy y/z + cy) in the picture, whose pixel (i, j) has its centre at (i + .5, j + .5).
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub r: M3,
    pub t: V3,
    pub fx: F,
    pub fy: F,
    pub cx: F,
    pub cy: F,
    pub w: usize,
    pub h: usize,
}

impl Camera {
    /// From eye to target with the world's y axis up; fov is the vertical field of view in degrees.
    pub fn look_at(eye: V3, target: V3, fov_deg: F, w: usize, h: usize) -> Camera {
        let f = (target - eye).norm();
        let up = v3(0.0, 1.0, 0.0);
        let mut right = f.cross(up);
        if right.len() < 1e-6 {
            right = v3(1.0, 0.0, 0.0);
        }
        let right = right.norm();
        let down = f.cross(right);
        let r = [[right.x, right.y, right.z], [down.x, down.y, down.z], [f.x, f.y, f.z]];
        let t = -mv(&r, eye);
        let fy = (h as F) * 0.5 / (fov_deg.to_radians() * 0.5).tan();
        Camera { r, t, fx: fy, fy, cx: w as F * 0.5, cy: h as F * 0.5, w, h }
    }
    /// The camera's position in the world.
    pub fn center(&self) -> V3 {
        -mtv(&self.r, self.t)
    }
    /// The world ray through a point of the picture.
    pub fn ray(&self, px: F, py: F) -> (V3, V3) {
        let d = v3((px - self.cx) / self.fx, (py - self.cy) / self.fy, 1.0);
        (self.center(), mtv(&self.r, d).norm())
    }
    pub fn project(&self, p: V3) -> (F, F, F) {
        let c = mv(&self.r, p) + self.t;
        (self.fx * c.x / c.z + self.cx, self.fy * c.y / c.z + self.cy, c.z)
    }
    /// The camera moved by a small motion given in its own frame: a point at c in the camera is then at
    /// exp([w]x) c + v. This is the motion the line-up's gradient is taken for.
    pub fn moved(&self, w: V3, v: V3) -> Camera {
        let e = rodrigues(w);
        Camera { r: mm(&e, &self.r), t: mv(&e, self.t) + v, ..*self }
    }
    /// The rotation angle between two cameras' orientations, in degrees.
    pub fn angle_to(&self, o: &Camera) -> F {
        rot_angle(&mm(&tr(&self.r), &o.r)).to_degrees()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: F, b: F, tol: F) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn quaternion_matrix_is_a_rotation() {
        let q = [0.3 as F, -0.5, 0.7, 0.2];
        let l = (q.iter().map(|x| x * x).sum::<F>()).sqrt();
        let q = [q[0] / l, q[1] / l, q[2] / l, q[3] / l];
        let r = quat_mat(q);
        let i = mm(&r, &tr(&r));
        for a in 0..3 {
            for b in 0..3 {
                assert!(close(i[a][b], if a == b { 1.0 } else { 0.0 }, 1e-5));
            }
        }
        // determinant +1
        let d = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1]) - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
            + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
        assert!(close(d, 1.0, 1e-5));
    }

    #[test]
    fn quat_z_to_turns_z_onto_normal() {
        for n in [v3(0.0, 1.0, 0.0), v3(1.0, 2.0, -3.0).norm(), v3(0.0, 0.0, -1.0), v3(0.0, 0.0, 1.0)] {
            let r = quat_mat(quat_z_to(n));
            let z = mv(&r, v3(0.0, 0.0, 1.0));
            assert!((z - n).len() < 1e-5, "{z:?} {n:?}");
        }
    }

    #[test]
    fn rodrigues_and_log_agree() {
        let w = v3(0.02, -0.03, 0.01);
        let r = rodrigues(w);
        let w2 = rot_log(&r);
        assert!((w - w2).len() < 1e-5);
        assert!(close(rot_angle(&r), w.len(), 1e-5));
    }

    #[test]
    fn camera_looks_at_its_target() {
        let cam = Camera::look_at(v3(3.0, 2.0, -1.0), v3(0.0, 0.4, 0.0), 40.0, 96, 96);
        let (u, v, z) = cam.project(v3(0.0, 0.4, 0.0));
        assert!(close(u, 48.0, 1e-3) && close(v, 48.0, 1e-3) && z > 0.0);
        assert!((cam.center() - v3(3.0, 2.0, -1.0)).len() < 1e-4);
        // a point above the target is drawn above it in the picture (y down)
        let (_, v2, _) = cam.project(v3(0.0, 0.9, 0.0));
        assert!(v2 < v);
        // the ray through a pixel passes through what projects there
        let p = v3(0.3, 0.7, -0.2);
        let (pu, pv, _) = cam.project(p);
        let (o, d) = cam.ray(pu, pv);
        let along = (p - o).dot(d);
        assert!(((o + d * along) - p).len() < 1e-4);
    }

    #[test]
    fn moved_camera_moves_points_as_stated() {
        let cam = Camera::look_at(v3(3.0, 2.0, -1.0), v3(0.0, 0.4, 0.0), 40.0, 96, 96);
        let w = v3(0.01, 0.02, -0.015);
        let v = v3(0.05, -0.02, 0.01);
        let m = cam.moved(w, v);
        let p = v3(0.2, 0.5, 0.1);
        let c = mv(&cam.r, p) + cam.t;
        let c2 = mv(&m.r, p) + m.t;
        assert!(((mv(&rodrigues(w), c) + v) - c2).len() < 1e-5);
    }
}
