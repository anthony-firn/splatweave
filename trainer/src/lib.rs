//! splatweave trainer: 3D Gaussian splatting trained on the CPU, in Rust, for the browser.
//!
//! - `objects`: made-up subjects (a robot, a chair, a mug, a lamp, a cactus, a vehicle) of signed-distance shapes
//! - `scene`: their imperfect views, drawn by a ray marcher
//! - `export`: the Gaussians as a standard 3D Gaussian splatting .ply file
//! - `input`: training from pictures and cameras the caller gives
//! - `splat`: differentiable EWA splatting, forward and backward, written out by hand
//! - `loss`: L1 and SSIM with gradients
//! - `train`: the fit (Adam per group, penalties, relocation, exposure, camera line-up, held-out views)
//! - `wasm`: the WebAssembly interface that the page's worker and the splatweave.js module call
//!
//! Tests: `cargo test --release` (single precision) and `cargo test --release --features f64` (adds the
//! gradient checks against finite differences, which need double precision).

pub mod export;
pub mod geom;
pub mod input;
pub mod loss;
pub mod num;
pub mod objects;
pub mod scene;
pub mod splat;
pub mod train;

#[cfg(target_arch = "wasm32")]
pub mod wasm;

#[cfg(all(test, feature = "f64"))]
mod gradcheck;
