//! Worker threads for the Rust kernels.
//!
//! Work is split only where items are independent and results are gathered in their original order, so the
//! output never depends on the number of threads. Size: env `GENESIS_RS_THREADS` (default: the number of
//! CPUs, at most 4), or `set_threads`; 1 runs everything on the calling thread.

use std::sync::{Arc, Mutex};

use rayon::ThreadPool;

/// Below this many elementary evaluations a call stays on one thread (spawning costs more than it saves).
pub const MIN_PARALLEL_WORK: usize = 20_000;

static POOL: Mutex<Option<(usize, Option<Arc<ThreadPool>>)>> = Mutex::new(None);

fn default_threads() -> usize {
    if let Some(n) = std::env::var("GENESIS_RS_THREADS").ok().and_then(|v| v.trim().parse::<usize>().ok()) {
        return n.max(1);
    }
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(4)
}

fn build(n: usize) -> Option<Arc<ThreadPool>> {
    if n <= 1 {
        return None;
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .thread_name(|i| format!("genesis-rs-{i}"))
        .build()
        .ok()
        .map(Arc::new)
}

/// The pool to use for `work` elementary evaluations, or None (stay on the calling thread).
pub fn pool_for(work: usize) -> Option<Arc<ThreadPool>> {
    if work < MIN_PARALLEL_WORK {
        return None;
    }
    let mut guard = POOL.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        let n = default_threads();
        *guard = Some((n, build(n)));
    }
    guard.as_ref().and_then(|(_, p)| p.clone())
}

pub fn set_threads(n: usize) {
    let n = n.max(1);
    let mut guard = POOL.lock().unwrap_or_else(|e| e.into_inner());
    *guard = Some((n, build(n)));
}

pub fn threads() -> usize {
    let mut guard = POOL.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        let n = default_threads();
        *guard = Some((n, build(n)));
    }
    guard.as_ref().map(|(n, p)| if p.is_some() { *n } else { 1 }).unwrap_or(1)
}
