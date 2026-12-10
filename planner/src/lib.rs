//! View planning for generative capture.
//!
//! A video model can make an object's views from one picture, but views made in separate clips disagree in detail.
//! This crate plans the cameras and the clips: views evenly over a sphere, links between neighbours, smooth walks as
//! clips, growth from one root picture, and cross-linking so that every view shares clips with its neighbours in more
//! than one direction. A toy generator stands in for the video model so that schedules can be compared.
//!
//! `net`: the plan and the network. `weave`: the clips and the toy. `api`: plain exports for WebAssembly.
//! `lattice`: the c5 run's lattice planner (car_weave), ported, every tuned number in `lattice::Config`.
//! `run`: the run's loop (plan section 5) as an event log, with stand-ins for the GPU stages.

pub mod api;
pub mod geom;
pub mod json;
pub mod lattice;
pub mod net;
pub mod run;
pub mod weave;
