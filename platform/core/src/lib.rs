//! The browser platform's compiled core, as plain WebAssembly exports on linear memory (no bindings generator):
//! streaming SHA-256 whose state saves and resumes, and the quantize-on-arrival kernels. web/core.js wraps them.

pub mod quant;
pub mod sha256;

use sha256::{Sha256, STATE_BYTES};
use std::slice;

#[no_mangle]
pub extern "C" fn alloc(n: usize) -> *mut u8 {
    let mut v = Vec::<u8>::with_capacity(n);
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    p
}

/// # Safety
/// `p` and `n` from one `alloc` call.
#[no_mangle]
pub unsafe extern "C" fn dealloc(p: *mut u8, n: usize) {
    drop(Vec::from_raw_parts(p, 0, n));
}

#[no_mangle]
pub extern "C" fn sha256_new() -> *mut Sha256 {
    Box::into_raw(Box::new(Sha256::new()))
}

/// # Safety
/// `h` from `sha256_new` or `sha256_load`, not yet finished or freed; `p..p+n` readable.
#[no_mangle]
pub unsafe extern "C" fn sha256_update(h: *mut Sha256, p: *const u8, n: usize) {
    (*h).update(slice::from_raw_parts(p, n));
}

/// Writes the digest (32 bytes) to `out` and frees `h`.
/// # Safety
/// As `sha256_update`; `out` has 32 bytes.
#[no_mangle]
pub unsafe extern "C" fn sha256_finish(h: *mut Sha256, out: *mut u8) {
    let d = Box::from_raw(h).finish();
    slice::from_raw_parts_mut(out, 32).copy_from_slice(&d);
}

/// Writes the state (`sha256_state_bytes` bytes) to `out`.
/// # Safety
/// As `sha256_update`; `out` has room.
#[no_mangle]
pub unsafe extern "C" fn sha256_save(h: *const Sha256, out: *mut u8) {
    slice::from_raw_parts_mut(out, STATE_BYTES).copy_from_slice(&(*h).save());
}

/// A hasher from a saved state; null if the bytes are not one.
/// # Safety
/// `p` has `sha256_state_bytes` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn sha256_load(p: *const u8) -> *mut Sha256 {
    match Sha256::load(slice::from_raw_parts(p, STATE_BYTES)) {
        Some(s) => Box::into_raw(Box::new(s)),
        None => std::ptr::null_mut(),
    }
}

/// # Safety
/// `h` from `sha256_new` or `sha256_load`, not finished or freed.
#[no_mangle]
pub unsafe extern "C" fn sha256_free(h: *mut Sha256) {
    drop(Box::from_raw(h));
}

#[no_mangle]
pub extern "C" fn sha256_state_bytes() -> usize {
    STATE_BYTES
}

/// `blocks` blocks of 32 16-bit weights (`half` 1: f16, 0: bf16) at `src` to Q8_0 at `dst` (34 bytes a block).
/// # Safety
/// `src` has blocks x 64 readable bytes, `dst` blocks x 34 writable ones.
#[no_mangle]
pub unsafe extern "C" fn q8_0_from_16(src: *const u8, blocks: usize, dst: *mut u8, half: u32) {
    let s = slice::from_raw_parts(src, blocks * 2 * quant::QK);
    let d = slice::from_raw_parts_mut(dst, blocks * quant::BLOCK_BYTES);
    quant::q8_0_from_16(s, d, half != 0);
}
