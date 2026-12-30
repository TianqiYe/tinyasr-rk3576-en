//! RK3576 backend for TinyASR integer-weight linear projections.
#![allow(unsafe_code)]
use super::Quant;
use std::ffi::c_void;
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

const TILE: usize = 64;
unsafe extern "C" {
    fn tiny_new(m: i32, k: i32, n: i32, w: *const f32) -> *mut c_void;
    fn tiny_free(p: *mut c_void);
    fn tiny_run(p: *mut c_void, a: *const f32, m: i32, b: *const f32, out: *mut f32) -> i32;
}

static CALLS: AtomicUsize = AtomicUsize::new(0);
static MACS: AtomicUsize = AtomicUsize::new(0);
static CREATED: AtomicUsize = AtomicUsize::new(0);
static ERRORS: AtomicUsize = AtomicUsize::new(0);

/// Drain the process-wide counters between serial transcription passes.
pub fn stats() -> [usize; 4] {
    [&CALLS, &MACS, &CREATED, &ERRORS].map(|value| value.swap(0, Relaxed))
}

fn hybrid() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("TINY_RK").as_deref() == Ok("1"))
}

// Avoid subdividing an NPU tile into multiple near-empty dispatches when the
// CPU thread pool is active. Keep normal CPU scheduling for the baseline.
pub(crate) fn block_rows(t: usize, max: usize) -> usize {
    if hybrid() { max.min(TILE) } else { crate::par::block_rows(t, max) }
}

struct Plan(NonNull<c_void>);
// SAFETY: The plan owns its RKNN context and buffers. It is movable across
// workers; the per-projection mutex serializes every use of this context.
unsafe impl Send for Plan {}

impl Drop for Plan {
    fn drop(&mut self) {
        // SAFETY: Ownership came from tiny_new and there are no live borrows.
        unsafe { tiny_free(self.0.as_ptr()) }
    }
}

// A failed allocation is remembered to keep CPU fallback inexpensive.
#[derive(Default)]
pub(super) struct Slot(OnceLock<Option<Mutex<Plan>>>);

impl Slot {
    fn create(q: &Quant) -> Option<Mutex<Plan>> {
        let mut w = Vec::with_capacity(q.n * q.k);
        for i in 0..q.n {
            for j in 0..q.k {
                let (v, scale) = q.at(i, j);
                w.push(v as f32 * scale);
            }
        }
        // SAFETY: w has exactly n*k floats. tiny_new makes an owned, packed
        // copy synchronously and does not retain the borrowed Rust pointer.
        let p = unsafe { tiny_new(TILE as i32, q.k as i32, q.n as i32, w.as_ptr()) };
        let Some(p) = NonNull::new(p) else {
            ERRORS.fetch_add(1, Relaxed);
            return None;
        };
        CREATED.fetch_add(1, Relaxed);
        Some(Mutex::new(Plan(p)))
    }
}

pub(super) fn try_mm(q: &Quant, x: &[f32], m: usize, bias: Option<&[f32]>) -> Option<Vec<f32>> {
    if !hybrid() || m < 8 || q.n > 2048 || q.k > 2048 || q.n * q.k < 65_536
        || q.n % 16 != 0 || q.k % 32 != 0
    {
        return None;
    }
    assert!(x.len() >= m * q.k && bias.is_none_or(|b| b.len() == q.n));
    let plan = q.rk.0.get_or_init(|| Slot::create(q)).as_ref()?.lock().unwrap();
    let mut y = crate::pool::any(m * q.n);
    for offset in (0..m).step_by(TILE) {
        let rows = (m - offset).min(TILE);
        // SAFETY: The plan belongs to q. Each input/output suffix holds at
        // least rows*k / rows*n floats. The optional bias has n entries.
        let rc = unsafe {
            tiny_run(
                plan.0.as_ptr(), x[offset * q.k..].as_ptr(), rows as i32,
                bias.map_or(ptr::null(), |b| b.as_ptr()), y[offset * q.n..].as_mut_ptr(),
            )
        };
        if rc != 0 {
            ERRORS.fetch_add(1, Relaxed);
            return None; // Recompute the entire projection on CPU, not just this tile.
        }
        CALLS.fetch_add(1, Relaxed);
        MACS.fetch_add(rows * q.n * q.k, Relaxed);
    }
    Some(y)
}
