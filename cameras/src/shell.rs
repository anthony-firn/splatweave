//! Off the shell by size, not distance (c5's WEAVE_SHELL=scale): an orbit cannot tell zoom from distance, so how far
//! a view stands in front of or behind the shell is read from the object's size in its picture, focal over distance,
//! against the middle of its neighbours' (within two links, at least 3 placed; else all placed views). A view off by
//! more than DROP (the plan: .15) is dropped.

pub const DROP: f64 = 0.15;

#[derive(Clone, Debug)]
pub struct ShellView {
    /// focal (px)
    pub f: f64,
    /// distance from the object's middle
    pub distance: f64,
    /// placed (here) and with a camera
    pub placed: bool,
    /// the views within two links (indices), itself excluded
    pub near: Vec<usize>,
}

/// |median(neighbours' f / distance) / (f / distance) - 1| for each view (NaN for views not placed).
pub fn off_shell(views: &[ShellView]) -> Vec<f64> {
    let sc = |v: &ShellView| v.f / v.distance;
    (0..views.len())
        .map(|i| {
            let v = &views[i];
            if !v.placed {
                return f64::NAN;
            }
            let mut ss: Vec<f64> = v.near.iter().filter(|&&m| m != i && views[m].placed).map(|&m| sc(&views[m])).collect();
            if ss.len() < 3 {
                ss = (0..views.len()).filter(|&m| m != i && views[m].placed).map(|m| sc(&views[m])).collect();
            }
            if ss.is_empty() {
                return 0.0;
            }
            (crate::math::median(&mut ss) / sc(v) - 1.0).abs()
        })
        .collect()
}

/// the views to drop: off the shell by more than `drop`
pub fn off(views: &[ShellView], drop: f64) -> Vec<usize> {
    off_shell(views).iter().enumerate().filter(|(_, &o)| o > drop).map(|(i, _)| i).collect()
}
