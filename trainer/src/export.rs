//! The Gaussians as a 3D Gaussian splatting .ply file, in the layout of the original 3DGS code: binary little
//! endian, one vertex per Gaussian with x y z, nx ny nz (zero), f_dc_0..2 (colour, SH degree 0), f_rest_* (SH
//! degree 1: 9 values, all red then all green then all blue; none for one colour per Gaussian), opacity (before
//! the sigmoid), scale_0..2 (logarithms) and rot_0..3 (a unit quaternion, w first). y is up.
//! Gaussians that have faded to nothing (opacity under 1/255) are left out.

use crate::num::{sigmoid, F};
use crate::splat::Gaussians;

pub fn ply(g: &Gaussians, comment: &str) -> Vec<u8> {
    let keep: Vec<usize> = (0..g.n).filter(|&i| sigmoid(g.opac[i]) >= 1.0 / 255.0).collect();
    let rest = if g.sh_deg >= 1 { 9 } else { 0 };
    let mut head = String::from("ply\nformat binary_little_endian 1.0\n");
    for line in comment.lines() {
        head.push_str(&format!("comment {line}\n"));
    }
    head.push_str(&format!("element vertex {}\n", keep.len()));
    let mut names: Vec<String> = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"].iter().map(|s| s.to_string()).collect();
    names.extend((0..rest).map(|k| format!("f_rest_{k}")));
    names.extend(["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"].iter().map(|s| s.to_string()));
    for n in &names {
        head.push_str(&format!("property float {n}\n"));
    }
    head.push_str("end_header\n");
    let mut out = head.into_bytes();
    out.reserve(keep.len() * names.len() * 4);
    let mut put = |v: F| out.extend_from_slice(&(v as f32).to_le_bytes());
    for &i in &keep {
        for k in 0..3 {
            put(g.means[3 * i + k]);
        }
        for _ in 0..3 {
            put(0.0);
        }
        for ch in 0..3 {
            put(g.sh0[3 * i + ch]);
        }
        if rest > 0 {
            // ours: sh1[9i + 3 * basis + channel]; the file's: channel-major, basis within
            for ch in 0..3 {
                for basis in 0..3 {
                    put(g.sh1[9 * i + 3 * basis + ch]);
                }
            }
        }
        put(g.opac[i]);
        for k in 0..3 {
            put(g.log_scales[3 * i + k]);
        }
        let q = &g.quats[4 * i..4 * i + 4];
        let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt().max(1e-12);
        for k in 0..4 {
            put(q[k] / len);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::num::Rng;

    fn read_f32(b: &[u8], at: usize) -> f32 {
        f32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
    }

    #[test]
    fn ply_has_the_standard_layout_and_values() {
        let mut rng = Rng::new(5);
        let n = 50;
        let mut g = Gaussians::new(n, 1);
        for v in [&mut g.means, &mut g.log_scales, &mut g.quats, &mut g.sh0, &mut g.sh1] {
            for x in v.iter_mut() {
                *x = rng.range(-1.0, 1.0);
            }
        }
        for (i, o) in g.opac.iter_mut().enumerate() {
            *o = if i == 7 { -9.0 } else { rng.range(-2.0, 3.0) }; // one faded Gaussian
        }
        let b = ply(&g, "test file\nsecond line");
        let end = b.windows(11).position(|w| w == b"end_header\n").unwrap() + 11;
        let head = std::str::from_utf8(&b[..end]).unwrap();
        assert!(head.starts_with("ply\nformat binary_little_endian 1.0\ncomment test file\ncomment second line\n"));
        assert!(head.contains("element vertex 49\n"));
        let props: Vec<&str> = head.lines().filter_map(|l| l.strip_prefix("property float ")).collect();
        assert_eq!(props.len(), 26);
        assert_eq!(&props[..9], &["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]);
        assert_eq!(props[9], "f_rest_0");
        assert_eq!(props[17], "f_rest_8");
        assert_eq!(&props[18..], &["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]);
        assert_eq!(b.len(), end + 49 * 26 * 4);
        // the ninth vertex in the file is Gaussian 9 (Gaussian 7 is left out)
        let row = |r: usize, col: usize| read_f32(&b, end + (r * 26 + col) * 4);
        let i = 9;
        assert_eq!(row(8, 0), g.means[3 * i] as f32);
        assert_eq!(row(8, 7), g.sh0[3 * i + 1] as f32);
        // green's coefficient for the second basis function (z)
        assert_eq!(row(8, 9 + 3 + 1), g.sh1[9 * i + 3 + 1] as f32);
        assert_eq!(row(8, 18), g.opac[i] as f32);
        let q: Vec<f32> = (22..26).map(|c| row(8, c)).collect();
        let len = q.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((len - 1.0).abs() < 1e-5);
        assert!((q[0] / q[1] - (g.quats[4 * i] / g.quats[4 * i + 1]) as f32).abs() < 1e-3);
        // one colour per Gaussian: no f_rest
        g.sh_deg = 0;
        let b0 = ply(&g, "x");
        assert!(!std::str::from_utf8(&b0[..200]).unwrap().contains("f_rest"));
    }
}
