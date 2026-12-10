//! Milliseconds since some start: std's clock natively and on WASI (its monotonic clock, which the page's shim gives
//! from performance.now()); the page's performance.now() in the single-thread WebAssembly build (imported as
//! env.cam_now by the loader).

#[cfg(not(all(target_arch = "wasm32", not(target_os = "wasi"))))]
pub fn now_ms() -> f64 {
    use std::sync::OnceLock;
    use std::time::Instant;
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64() * 1000.0
}

#[cfg(all(target_arch = "wasm32", not(target_os = "wasi")))]
extern "C" {
    fn cam_now() -> f64;
}

#[cfg(all(target_arch = "wasm32", not(target_os = "wasi")))]
pub fn now_ms() -> f64 {
    unsafe { cam_now() }
}
