//! WebAssembly exports (plain functions, no bindings generator), for the streamed session (session.rs):
//!   cam_begin(manifest)                     a new session (the manifest's bytes, from cam_alloc, are freed here)
//!   cam_add(frame, picture, outline)        queue one frame's PNGs (from cam_alloc; the session owns them)
//!   cam_flush()                             features of the queued frames; their pictures are freed
//!   cam_solve()                             match, re-solve, lay onto the world; the answer is JSON
//!   cam_threads(n)                          (threaded build) the pool of n threads, before the first call above
//!   cam_gpu_next() / cam_gpu_done(records)  instead of cam_flush: the queued frames' features one by one on WebGPU
//!   cam_gpu_check(on)                       (test) each GPU frame done on the CPU too, and the two compared
//!   cam_frame_features(i)                   frame i's features as bytes (the native cache's form)
//! Each returns 0 on success, 1 on error; the answer or {"error": ...} is at cam_out_ptr / cam_out_len.

use std::sync::Mutex;

use crate::session::Session;

static SESSION: Mutex<Option<Session>> = Mutex::new(None);
static OUT: Mutex<Vec<u8>> = Mutex::new(Vec::new());

fn answer(r: Result<Option<String>, String>) -> u32 {
    let (code, text) = match r {
        Ok(t) => (0, t.unwrap_or_else(|| "{}".into())),
        Err(e) => (1, serde_json::json!({ "error": e }).to_string()),
    };
    *OUT.lock().unwrap() = text.into_bytes();
    code
}

/// The module's start on WASI with threads, as wasi-libc's crt1-reactor.o gives it (a cdylib is linked without it):
/// the main thread's pthread state (without it pthread_create, hence std's threads, cannot work), then the
/// constructors. The page calls it once, on the driver, before anything else; never on the pool's instances.
#[cfg(all(target_os = "wasi", feature = "threads"))]
#[export_name = "_initialize"]
pub extern "C" fn initialize() {
    use std::sync::atomic::{AtomicBool, Ordering};
    static DONE: AtomicBool = AtomicBool::new(false);
    extern "C" {
        fn __wasi_init_tp();
        fn __wasm_call_ctors();
    }
    if DONE.swap(true, Ordering::SeqCst) {
        core::arch::wasm32::unreachable();
    }
    unsafe {
        __wasi_init_tp();
        __wasm_call_ctors();
    }
}

/// The thread pool (wasm32-wasip1-threads: its threads come from the page's workers through wasi thread-spawn).
#[cfg(feature = "threads")]
#[no_mangle]
pub extern "C" fn cam_threads(n: u32) -> u32 {
    answer(
        rayon::ThreadPoolBuilder::new()
            .num_threads(n.max(1) as usize)
            .stack_size(4 << 20)
            .build_global()
            .map(|_| Some(format!("{{\"threads\":{n}}}")))
            .map_err(|e| e.to_string()),
    )
}

#[no_mangle]
pub extern "C" fn cam_alloc(len: u32) -> *mut u8 {
    let mut v = vec![0u8; len as usize];
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    p
}

/// # Safety
/// `ptr` must come from cam_alloc with the same `len`.
#[no_mangle]
pub unsafe extern "C" fn cam_free(ptr: *mut u8, len: u32) {
    drop(Vec::from_raw_parts(ptr, len as usize, len as usize));
}

unsafe fn take(ptr: *mut u8, len: u32) -> Vec<u8> {
    Vec::from_raw_parts(ptr, len as usize, len as usize)
}

/// # Safety
/// `ptr` must come from cam_alloc with the same `len`.
#[no_mangle]
pub unsafe extern "C" fn cam_begin(ptr: *mut u8, len: u32) -> u32 {
    let bytes = take(ptr, len);
    answer(Session::new(&bytes).map(|s| {
        let n = s.frames();
        *SESSION.lock().unwrap() = Some(s);
        Some(format!("{{\"frames\":{n}}}"))
    }))
}

/// # Safety
/// Both pointers must come from cam_alloc with the same lengths.
#[no_mangle]
pub unsafe extern "C" fn cam_add(frame: u32, png: *mut u8, png_len: u32, outline: *mut u8, outline_len: u32) -> u32 {
    let (p, o) = (take(png, png_len), take(outline, outline_len));
    answer(match SESSION.lock().unwrap().as_mut() {
        Some(s) => s.add(frame as usize, p, o).map(|_| None),
        None => Err("no session: call cam_begin first".into()),
    })
}

#[no_mangle]
pub extern "C" fn cam_flush() -> u32 {
    answer(match SESSION.lock().unwrap().as_mut() {
        Some(s) => s.flush().map(|_| None),
        None => Err("no session: call cam_begin first".into()),
    })
}

#[no_mangle]
pub extern "C" fn cam_solve() -> u32 {
    let s = SESSION.lock().unwrap().take();
    answer(match s {
        Some(mut s) => s.solve().map(|v| Some(v.to_string())),
        None => Err("no session: call cam_begin first".into()),
    })
}

/// The next queued frame's job for the WebGPU SIFT (gpusift.rs) at cam_out_ptr / cam_out_len: 0, a job; 2, no frame
/// queued; 1, an error.
#[no_mangle]
pub extern "C" fn cam_gpu_next() -> u32 {
    let r = match SESSION.lock().unwrap().as_mut() {
        Some(s) => s.gpu_next(),
        None => Err("no session: call cam_begin first".into()),
    };
    match r {
        Ok(Some(job)) => {
            *OUT.lock().unwrap() = job;
            0
        }
        Ok(None) => answer(Ok(None)) + 2,
        Err(e) => answer(Err(e)),
    }
}

/// # Safety
/// `ptr` must come from cam_alloc with the same `len` (len 0: the GPU could not take the frame; the CPU does it).
#[no_mangle]
pub unsafe extern "C" fn cam_gpu_done(ptr: *mut u8, len: u32) -> u32 {
    let recs = if len == 0 { Vec::new() } else { take(ptr, len) };
    answer(match SESSION.lock().unwrap().as_mut() {
        Some(s) => s.gpu_done(&recs).map(|i| Some(format!("{{\"frame\":{i}}}"))),
        None => Err("no session: call cam_begin first".into()),
    })
}

/// Frame `i`'s features as bytes (the native cache's form) at cam_out_ptr / cam_out_len, once they are made.
#[no_mangle]
pub extern "C" fn cam_frame_features(i: u32) -> u32 {
    let r = match SESSION.lock().unwrap().as_ref() {
        Some(s) => s.frame_bytes(i as usize),
        None => Err("no session: call cam_begin first".into()),
    };
    match r {
        Ok(b) => {
            *OUT.lock().unwrap() = b;
            0
        }
        Err(e) => answer(Err(e)),
    }
}

/// With `on` != 0, frames done on the GPU are also done on the CPU and compared (the solve's answer, "gpu").
#[no_mangle]
pub extern "C" fn cam_gpu_check(on: u32) -> u32 {
    answer(match SESSION.lock().unwrap().as_mut() {
        Some(s) => {
            s.gpu_check(on != 0);
            Ok(None)
        }
        None => Err("no session: call cam_begin first".into()),
    })
}

#[no_mangle]
pub extern "C" fn cam_out_ptr() -> *const u8 {
    OUT.lock().unwrap().as_ptr()
}

#[no_mangle]
pub extern "C" fn cam_out_len() -> u32 {
    OUT.lock().unwrap().len() as u32
}
