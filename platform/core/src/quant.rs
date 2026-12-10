//! Quantize on arrival: bf16 or f16 weights to Q8_0 blocks laid out as ggml's (32 weights a block: an f16 scale, then
//! 32 signed bytes; 34 bytes). Bit for bit ggml's `quantize_row_q8_0_ref`: d = amax / 127, q = round(x / d) with halves
//! away from zero, d stored as f16 rounded to nearest even.

pub const QK: usize = 32;
pub const BLOCK_BYTES: usize = 2 + QK;

pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

pub fn f16_to_f32(h: u16) -> f32 {
    let s = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let e = ((h >> 10) & 31) as i32;
    let m = (h & 1023) as f32;
    match e {
        0 => s * m * (2.0f32).powi(-24),
        31 if m != 0.0 => f32::NAN,
        31 => s * f32::INFINITY,
        _ => s * (1.0 + m / 1024.0) * (2.0f32).powi(e - 15),
    }
}

/// f32 to f16 bits, rounding to nearest even (as numpy's astype(float16) and F16C do).
pub fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let (half, rem, mut r) = (1u32 << (shift - 1), m & ((1u32 << shift) - 1), m >> shift);
        if rem > half || (rem == half && r & 1 == 1) {
            r += 1;
        }
        return sign | r as u16;
    }
    let mut r = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && r & 1 == 1) {
        r += 1; // a carry into the exponent is right, up to infinity
    }
    sign | r as u16
}

/// One block of 32 weights to 34 bytes.
pub fn q8_0_block(x: &[f32; QK], out: &mut [u8]) {
    let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let d = amax / 127.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    out[..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
    for (o, v) in out[2..BLOCK_BYTES].iter_mut().zip(x) {
        *o = ((v * id).round() as i8) as u8;
    }
}

/// Little-endian 16-bit weights (`half`: f16, else bf16), 64 bytes a block, to Q8_0; `src.len()` a multiple of 64 and
/// `dst.len()` = blocks x 34.
pub fn q8_0_from_16(src: &[u8], dst: &mut [u8], half: bool) {
    let mut x = [0f32; QK];
    for (s, d) in src.chunks_exact(2 * QK).zip(dst.chunks_exact_mut(BLOCK_BYTES)) {
        for (v, c) in x.iter_mut().zip(s.chunks_exact(2)) {
            let w = u16::from_le_bytes([c[0], c[1]]);
            *v = if half { f16_to_f32(w) } else { bf16_to_f32(w) };
        }
        q8_0_block(&x, d);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_round_trip_and_rounding() {
        for h in 0..=0xffffu16 {
            let x = f16_to_f32(h);
            if x.is_nan() {
                continue;
            }
            assert_eq!(f32_to_f16(x), h, "{h:#x}");
        }
        assert_eq!(f32_to_f16(1.0 + 1.0 / 2048.0), 0x3c00); // a tie goes to even
        assert_eq!(f32_to_f16(1.0 + 3.0 / 2048.0), 0x3c02);
        assert_eq!(f32_to_f16(65520.0), 0x7c00);
        assert_eq!(f32_to_f16(2.0f32.powi(-25)), 0); // a tie with zero
        assert_eq!(f32_to_f16(1.5 * 2.0f32.powi(-25)), 1);
    }

    #[test]
    fn q8_0_block_values() {
        let mut x = [0f32; QK];
        for (i, v) in x.iter_mut().enumerate() {
            *v = (i as f32 - 16.0) / 8.0;
        }
        let mut out = [0u8; BLOCK_BYTES];
        q8_0_block(&x, &mut out);
        let d = f16_to_f32(u16::from_le_bytes([out[0], out[1]]));
        assert!((d - 2.0 / 127.0).abs() < 1e-5);
        assert_eq!(out[2] as i8, -127);
        assert_eq!(out[2 + 16] as i8, 0);
        let zero = [0f32; QK];
        q8_0_block(&zero, &mut out);
        assert!(out.iter().all(|&b| b == 0));
    }
}
