//! The number type, a fast exponential and a seeded random generator.

#[cfg(feature = "f64")]
pub type F = f64;
#[cfg(not(feature = "f64"))]
pub type F = f32;

/// e^x. In single precision a range-reduced polynomial (Cephes expf, relative error under 2e-7): the
/// WebAssembly build has no exp instruction and the library call is several times slower in the
/// rasteriser's inner loop. In double precision (gradient tests) the standard one.
#[cfg(feature = "f64")]
#[inline(always)]
pub fn fexp(x: F) -> F {
    x.exp()
}

#[cfg(not(feature = "f64"))]
#[inline(always)]
pub fn fexp(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    let n = (x * std::f32::consts::LOG2_E + 0.5).floor();
    let r = x - n * 0.693_359_4 - n * -2.121_944_4e-4;
    let mut p = 1.987_569_1e-4f32;
    p = p * r + 1.398_199_9e-3;
    p = p * r + 8.333_452e-3;
    p = p * r + 4.166_579_6e-2;
    p = p * r + 1.666_666_5e-1;
    p = p * r + 5.000_000_1e-1;
    let e = p * r * r + r + 1.0;
    e * f32::from_bits(((n as i32 + 127) as u32) << 23)
}

#[inline(always)]
pub fn sigmoid(x: F) -> F {
    1.0 / (1.0 + fexp(-x))
}

/// SplitMix64: small, fast, and the same sequence on every platform for a given seed.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut r = Rng(seed ^ 0x5EED_0F5B_1A7E_u64);
        r.next_u64();
        r
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in [0, 1).
    pub fn uniform(&mut self) -> F {
        ((self.next_u64() >> 40) as F) * (1.0 / 16_777_216.0)
    }
    pub fn range(&mut self, lo: F, hi: F) -> F {
        lo + (hi - lo) * self.uniform()
    }
    /// Uniform integer in [0, n).
    pub fn below(&mut self, n: usize) -> usize {
        (((self.next_u64() >> 32) * n as u64) >> 32) as usize
    }
    /// Standard normal (Box-Muller).
    pub fn normal(&mut self) -> F {
        let u1 = self.uniform().max(1e-7);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU as F * u2).cos()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_exp_is_accurate() {
        let mut worst: f64 = 0.0;
        let mut x = -30.0 as F;
        while x < 5.0 {
            let a = fexp(x) as f64;
            let b = (x as f64).exp();
            worst = worst.max(((a - b) / b).abs());
            x += 0.001_7;
        }
        assert!(worst < 5e-7, "relative error {worst}");
    }

    #[test]
    fn rng_is_reproducible_and_uniform() {
        let mut a = Rng::new(7);
        let mut b = Rng::new(7);
        let mut s = 0.0;
        for _ in 0..10_000 {
            let u = a.uniform();
            assert_eq!(u, b.uniform());
            assert!((0.0..1.0).contains(&u));
            s += u as f64;
        }
        assert!((s / 10_000.0 - 0.5).abs() < 0.01);
    }
}
