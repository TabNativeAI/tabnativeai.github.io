//! Lightweight, zero-dependency thread pool for shared-memory WASM.
//!
//! The main engine worker (tid 0) dispatches contiguous `[start..end)` ranges to
//! `num_workers` helper Web Workers (tid `1..=num_workers`) using WASM
//! `memory.atomic.wait32` / `memory.atomic.notify`. On non-WASM targets or when
//! `num_workers == 0`, work runs sequentially on the caller thread.

use core::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

const MIN_PARALLEL_ITEMS: usize = 64;

struct Pool {
    num_workers: AtomicUsize,
    epoch: AtomicU32,
    done: AtomicU32,
    shutdown: AtomicU32,
    total: AtomicUsize,
    func: AtomicUsize,
    ctx: AtomicUsize,
}

static POOL: Pool = Pool {
    num_workers: AtomicUsize::new(0),
    epoch: AtomicU32::new(0),
    done: AtomicU32::new(0),
    shutdown: AtomicU32::new(0),
    total: AtomicUsize::new(0),
    func: AtomicUsize::new(0),
    ctx: AtomicUsize::new(0),
};

#[inline]
pub(crate) fn slice_range(tid: usize, nthreads: usize, n: usize) -> (usize, usize) {
    let base = n / nthreads;
    let rem = n % nthreads;
    let start = tid * base + tid.min(rem);
    let end = start + base + usize::from(tid < rem);
    (start, end)
}

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[inline]
fn wait(atom: &AtomicU32, expected: u32) {
    unsafe {
        core::arch::wasm32::memory_atomic_wait32(atom.as_ptr() as *mut i32, expected as i32, -1);
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "atomics")))]
#[inline]
fn wait(_atom: &AtomicU32, _expected: u32) {}

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[inline]
fn notify(atom: &AtomicU32, count: u32) {
    unsafe {
        core::arch::wasm32::memory_atomic_notify(atom.as_ptr() as *mut i32, count);
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "atomics")))]
#[inline]
fn notify(_atom: &AtomicU32, _count: u32) {}

/// Configure the number of helper workers (0 disables multi-threading).
pub fn init(num_workers: usize) {
    crate::quant::f16_table();
    POOL.shutdown.store(0, Ordering::Release);
    POOL.num_workers.store(num_workers, Ordering::Release);
}

/// Signal helper workers to exit their loop.
pub fn shutdown() {
    POOL.shutdown.store(1, Ordering::Release);
    POOL.epoch.fetch_add(1, Ordering::Release);
    notify(&POOL.epoch, u32::MAX);
    POOL.num_workers.store(0, Ordering::Release);
}

/// Entry point for helper worker `tid` (`1..=num_workers`).
pub fn worker_loop(tid: usize) {
    let mut seen_epoch = POOL.epoch.load(Ordering::Acquire);
    loop {
        while POOL.epoch.load(Ordering::Acquire) == seen_epoch {
            if POOL.shutdown.load(Ordering::Acquire) != 0 {
                return;
            }
            wait(&POOL.epoch, seen_epoch);
        }
        seen_epoch = POOL.epoch.load(Ordering::Acquire);
        if POOL.shutdown.load(Ordering::Acquire) != 0 {
            return;
        }
        let nw = POOL.num_workers.load(Ordering::Acquire);
        let nthreads = nw + 1;
        let n = POOL.total.load(Ordering::Relaxed);
        let func_addr = POOL.func.load(Ordering::Relaxed);
        let ctx_addr = POOL.ctx.load(Ordering::Relaxed);
        let (s, e) = slice_range(tid, nthreads, n);
        if s < e && func_addr != 0 {
            let f: fn(*const (), usize, usize) = unsafe { core::mem::transmute(func_addr) };
            f(ctx_addr as *const (), s, e);
        }
        if POOL.done.fetch_add(1, Ordering::AcqRel) + 1 >= nw as u32 {
            notify(&POOL.done, 1);
        }
    }
}

/// Run `f(start, end)` partitioning `0..n` across the main thread and helper workers.
pub fn parallel_for<F: Fn(usize, usize) + Sync>(n: usize, f: F) {
    if n == 0 {
        return;
    }
    let nw = POOL.num_workers.load(Ordering::Acquire);
    if !cfg!(all(target_arch = "wasm32", target_feature = "atomics")) || nw == 0 || n < MIN_PARALLEL_ITEMS {
        f(0, n);
        return;
    }
    fn trampoline<F: Fn(usize, usize) + Sync>(ctx: *const (), start: usize, end: usize) {
        let f = unsafe { &*(ctx as *const F) };
        f(start, end);
    }
    let nthreads = nw + 1;
    POOL.total.store(n, Ordering::Relaxed);
    POOL.func.store(trampoline::<F> as *const () as usize, Ordering::Relaxed);
    POOL.ctx.store(&f as *const F as usize, Ordering::Relaxed);
    POOL.done.store(0, Ordering::Release);
    POOL.epoch.fetch_add(1, Ordering::Release);
    notify(&POOL.epoch, nw as u32);

    let (s0, e0) = slice_range(0, nthreads, n);
    if s0 < e0 {
        f(s0, e0);
    }
    loop {
        let d = POOL.done.load(Ordering::Acquire);
        if d >= nw as u32 {
            break;
        }
        wait(&POOL.done, d);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slice_range_covers_all_items() {
        for n in [0, 1, 3, 4, 7, 100, 151936] {
            for nt in [1, 2, 3, 4, 8] {
                let mut prev = 0;
                for tid in 0..nt {
                    let (s, e) = slice_range(tid, nt, n);
                    assert_eq!(s, prev);
                    assert!(s <= e);
                    prev = e;
                }
                assert_eq!(prev, n);
            }
        }
    }

    #[test]
    fn parallel_for_sequential_fallback() {
        let mut v = vec![0usize; 128];
        let ptr = v.as_mut_ptr() as usize;
        parallel_for(128, |s, e| {
            for i in s..e {
                unsafe { *(ptr as *mut usize).add(i) = i * 2 };
            }
        });
        for (i, &val) in v.iter().enumerate() {
            assert_eq!(val, i * 2);
        }
    }
}
