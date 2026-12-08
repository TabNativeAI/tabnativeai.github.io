//! TabNative.ai core — zero-dependency local LLM inference + agent loop.
//!
//! Module map (each has one responsibility):
//! - `gguf`      GGUF container parsing
//! - `quant`     quantized formats + int8 dot kernels (WASM SIMD128)
//! - `model`     transformer forward pass (implements `traits::LanguageModel`)
//! - `tokenizer` BPE/SPM tokenizer (implements `traits::TextCodec`)
//! - `chat`      chat templates + sampling
//! - `agent`     autonomous tool-using loop (depends only on `traits`)
//! - `tools`     tools implemented natively in Rust
//! - `json`      JSON value/parser
//! - `inflate`   DEFLATE/zlib decompression
//! - `pdf`       PDF text extraction
//! - `engine`    command API tying it together
//! - FFI (below) raw C ABI for the WASM host

#![cfg_attr(all(target_arch = "wasm32", target_feature = "atomics"), feature(stdarch_wasm_atomic_wait))]

pub mod agent;
pub mod chat;
pub mod engine;
pub mod gguf;
pub mod inflate;
pub mod json;
pub mod model;
pub mod pdf;
pub mod pool;
pub mod quant;
pub mod tokenizer;
pub mod tools;
pub mod traits;

#[cfg(test)]
mod testutil;
#[cfg(test)]
mod tests;

use traits::Clock;

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "env")]
extern "C" {
    fn host_now() -> f64;
}

/// Clock backed by the host (`performance.now()` in WASM, `Instant` natively).
pub struct HostClock;

#[cfg(target_arch = "wasm32")]
impl Clock for HostClock {
    fn now_ms(&self) -> f64 {
        unsafe { host_now() }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Clock for HostClock {
    fn now_ms(&self) -> f64 {
        use std::sync::OnceLock;
        use std::time::Instant;
        static T0: OnceLock<Instant> = OnceLock::new();
        T0.get_or_init(Instant::now).elapsed().as_secs_f64() * 1000.0
    }
}

pub fn host_clock() -> Box<dyn Clock> {
    Box::new(HostClock)
}

// ------------------------------------------------------------------------------------------
// FFI: the host writes UTF-8 arguments into memory from `tn_alloc`, calls a function, and
// reads the JSON result of `len` bytes at `tn_out_ptr()`.
// ------------------------------------------------------------------------------------------

#[cfg(target_arch = "wasm32")]
mod ffi {
    use super::*;
    use engine::Engine;

    static mut ENGINE: Option<Engine> = None;
    static mut OUT: Vec<u8> = Vec::new();

    #[allow(static_mut_refs)]
    fn eng() -> &'static mut Engine {
        unsafe { ENGINE.get_or_insert_with(|| Engine::new(host_clock)) }
    }

    #[allow(static_mut_refs)]
    fn out(j: json::J) -> usize {
        unsafe {
            OUT = j.dump().into_bytes();
            OUT.len()
        }
    }

    unsafe fn arg(ptr: *const u8, len: usize) -> String {
        if ptr.is_null() || len == 0 {
            return String::new();
        }
        String::from_utf8_lossy(core::slice::from_raw_parts(ptr, len)).into_owned()
    }

    #[no_mangle]
    pub extern "C" fn tn_alloc(n: usize) -> *mut u8 {
        let mut v = Vec::<u8>::with_capacity(n.max(1));
        let p = v.as_mut_ptr();
        core::mem::forget(v);
        p
    }

    #[no_mangle]
    pub unsafe extern "C" fn tn_free(p: *mut u8, n: usize) {
        if !p.is_null() {
            drop(Vec::from_raw_parts(p, 0, n.max(1)));
        }
    }

    /// Allocate `n` bytes aligned to `align` (used for worker TLS blocks).
    #[no_mangle]
    pub unsafe extern "C" fn tn_alloc_aligned(n: usize, align: usize) -> *mut u8 {
        let layout = std::alloc::Layout::from_size_align(n.max(1), align.max(1)).unwrap();
        std::alloc::alloc_zeroed(layout)
    }

    #[no_mangle]
    pub extern "C" fn tn_pool_init(num_workers: usize) {
        pool::init(num_workers);
    }

    #[no_mangle]
    pub extern "C" fn tn_pool_worker(tid: usize) {
        pool::worker_loop(tid);
    }

    #[no_mangle]
    #[allow(static_mut_refs)]
    pub extern "C" fn tn_out_ptr() -> *const u8 {
        unsafe { OUT.as_ptr() }
    }

    /// Reserve memory for a model of `n` bytes. Returns 0 if memory is insufficient.
    #[no_mangle]
    pub extern "C" fn tn_model_alloc(n: usize) -> *mut u8 {
        eng().alloc_model(n).unwrap_or(core::ptr::null_mut())
    }

    #[no_mangle]
    pub extern "C" fn tn_model_load(ctx: u32) -> usize {
        out(eng().load(ctx as usize))
    }

    #[no_mangle]
    pub unsafe extern "C" fn tn_model_begin(p: *const u8, n: usize, file_len: usize) -> usize {
        let b = if p.is_null() { &[][..] } else { core::slice::from_raw_parts(p, n) };
        out(eng().begin_model(b, file_len))
    }

    #[no_mangle]
    pub extern "C" fn tn_model_finish(ctx: u32) -> usize {
        out(eng().finish_model(ctx as usize))
    }

    #[no_mangle]
    pub unsafe extern "C" fn tn_model_gpu_begin(p: *const u8, n: usize, file_len: usize) -> usize {
        let b = if p.is_null() { &[][..] } else { core::slice::from_raw_parts(p, n) };
        out(eng().begin_gpu_model(b, file_len))
    }

    #[no_mangle]
    pub unsafe extern "C" fn tn_model_gpu_finish(p: *const u8, n: usize, ctx: u32) -> usize {
        let b = if p.is_null() { &[][..] } else { core::slice::from_raw_parts(p, n) };
        out(eng().finish_gpu_model(b, ctx as usize))
    }

    #[no_mangle]
    pub extern "C" fn tn_gpu_logits_ptr(n: usize) -> *mut f32 {
        eng().gpu_logits_ptr(n)
    }

    #[no_mangle]
    pub extern "C" fn tn_model_unload() {
        eng().unload();
    }

    /// Inspect a GGUF header prefix (see `Engine::inspect`).
    #[no_mangle]
    pub unsafe extern "C" fn tn_inspect(p: *const u8, n: usize, file_len: usize) -> usize {
        let b = if p.is_null() { &[][..] } else { core::slice::from_raw_parts(p, n) };
        out(Engine::inspect(b, file_len))
    }

    /// Extract the text of a PDF file (see `Engine::pdf_text`).
    #[no_mangle]
    pub unsafe extern "C" fn tn_pdf_text(p: *const u8, n: usize) -> usize {
        let b = if p.is_null() { &[][..] } else { core::slice::from_raw_parts(p, n) };
        out(Engine::pdf_text(b))
    }

    /// Generic command: name and JSON argument as UTF-8 strings.
    #[no_mangle]
    pub unsafe extern "C" fn tn_cmd(cp: *const u8, cl: usize, ap: *const u8, al: usize) -> usize {
        let c = arg(cp, cl);
        let a = arg(ap, al);
        out(eng().command(&c, &a))
    }
}
