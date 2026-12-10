//! splatweave-cameras: the browser's replacement for COLMAP in the splatweave pipeline (plan section 3.5). SIFT on
//! the CPU, matching over neighbour pairs, points triangulated from the match graph and known cameras, placement of new frames
//! (PnP with RANSAC), the joint re-solve (bundle adjustment with c5's focal priors, laid onto the world by a
//! similarity), a from-scratch mapper (several models, the largest kept) and the shell by size.

/// serde::Serialize for a struct, field by field (in place of serde's derive, which would bring a build-time
/// dependency under the Unicode licence)
#[macro_export]
macro_rules! serialize_fields {
    ($t:ident { $($f:ident),* $(,)? }) => {
        impl serde::Serialize for $t {
            fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                use serde::ser::SerializeStruct;
                let n = [$(stringify!($f)),*].len();
                let mut st = s.serialize_struct(stringify!($t), n)?;
                $(st.serialize_field(stringify!($f), &self.$f)?;)*
                st.end()
            }
        }
    };
}

pub mod ba;
pub mod geom;
pub mod gpusift;
pub mod image;
pub mod matching;
pub mod math;
pub mod pnp;
pub mod session;
pub mod sift;
pub mod sparse;
pub mod tri;
pub mod twoview;
pub mod clock;
pub mod mapper;
pub mod par;
pub mod pipeline;
pub mod place;
pub mod shell;
#[cfg(target_arch = "wasm32")]
pub mod wasm;
