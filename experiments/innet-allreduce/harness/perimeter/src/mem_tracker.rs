//! Tamper-proof per-aggregator heap + RDMA MR memory tracker.
//!
//! Installed as `#[global_allocator]` in the locked `runner_bin` binary.
//! Whenever `SimFabric` executes any `AggregatorNode` callback (including
//! `create_aggregator`, `on_init`, `on_net_event`, `on_timer`, and `drop`),
//! it brackets the call with `enter_aggregator(agg_id)` / `exit_aggregator()`.
//! Simulator-internal allocations inside `NodeCtx` calls are bracketed with
//! `with_paused(...)` so only memory allocated by the aggregator itself is metered.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicUsize, Ordering};

pub const MAX_TRACKED_AGGS: usize = 64;

static ACTIVE_AGG: AtomicIsize = AtomicIsize::new(-1);
static PAUSED: AtomicBool = AtomicBool::new(false);

const ZERO_ISIZE: AtomicIsize = AtomicIsize::new(0);
const ZERO_USIZE: AtomicUsize = AtomicUsize::new(0);

static AGG_HEAP_LIVE: [AtomicIsize; MAX_TRACKED_AGGS] = [ZERO_ISIZE; MAX_TRACKED_AGGS];
static AGG_HEAP_PEAK: [AtomicUsize; MAX_TRACKED_AGGS] = [ZERO_USIZE; MAX_TRACKED_AGGS];
static AGG_MR_LIVE: [AtomicUsize; MAX_TRACKED_AGGS] = [ZERO_USIZE; MAX_TRACKED_AGGS];
static AGG_TOTAL_PEAK: [AtomicUsize; MAX_TRACKED_AGGS] = [ZERO_USIZE; MAX_TRACKED_AGGS];

#[inline]
fn update_max(slot: &AtomicUsize, val: usize) {
    let mut cur = slot.load(Ordering::Relaxed);
    while val > cur {
        match slot.compare_exchange_weak(cur, val, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(actual) => cur = actual,
        }
    }
}

#[inline]
fn record_heap_delta(agg_id: usize, delta: isize) {
    if agg_id >= MAX_TRACKED_AGGS {
        return;
    }
    let prev = AGG_HEAP_LIVE[agg_id].fetch_add(delta, Ordering::Relaxed);
    let next = prev.saturating_add(delta);
    if next > 0 {
        let live_u = next as usize;
        update_max(&AGG_HEAP_PEAK[agg_id], live_u);
        let mr = AGG_MR_LIVE[agg_id].load(Ordering::Relaxed);
        update_max(&AGG_TOTAL_PEAK[agg_id], live_u.saturating_add(mr));
    }
}

pub struct AggTrackingAlloc;

unsafe impl GlobalAlloc for AggTrackingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = System.alloc(layout);
        if !ptr.is_null() && !PAUSED.load(Ordering::Relaxed) {
            let agg = ACTIVE_AGG.load(Ordering::Relaxed);
            if agg >= 0 {
                record_heap_delta(agg as usize, layout.size() as isize);
            }
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if !PAUSED.load(Ordering::Relaxed) {
            let agg = ACTIVE_AGG.load(Ordering::Relaxed);
            if agg >= 0 {
                record_heap_delta(agg as usize, -(layout.size() as isize));
            }
        }
        System.dealloc(ptr, layout);
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = System.alloc_zeroed(layout);
        if !ptr.is_null() && !PAUSED.load(Ordering::Relaxed) {
            let agg = ACTIVE_AGG.load(Ordering::Relaxed);
            if agg >= 0 {
                record_heap_delta(agg as usize, layout.size() as isize);
            }
        }
        ptr
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new_ptr = System.realloc(ptr, layout, new_size);
        if !new_ptr.is_null() && !PAUSED.load(Ordering::Relaxed) {
            let agg = ACTIVE_AGG.load(Ordering::Relaxed);
            if agg >= 0 {
                let delta = new_size as isize - layout.size() as isize;
                record_heap_delta(agg as usize, delta);
            }
        }
        new_ptr
    }
}

/// Reset all per-aggregator live and peak counters before starting a scenario.
pub fn reset_all() {
    ACTIVE_AGG.store(-1, Ordering::SeqCst);
    PAUSED.store(false, Ordering::SeqCst);
    for i in 0..MAX_TRACKED_AGGS {
        AGG_HEAP_LIVE[i].store(0, Ordering::SeqCst);
        AGG_HEAP_PEAK[i].store(0, Ordering::SeqCst);
        AGG_MR_LIVE[i].store(0, Ordering::SeqCst);
        AGG_TOTAL_PEAK[i].store(0, Ordering::SeqCst);
    }
}

/// Execute `f` while charging all heap allocations/deallocations to aggregator `agg_id`.
#[inline]
pub fn with_aggregator<R>(agg_id: usize, f: impl FnOnce() -> R) -> R {
    let prev = ACTIVE_AGG.swap(agg_id as isize, Ordering::SeqCst);
    let out = f();
    ACTIVE_AGG.store(prev, Ordering::SeqCst);
    out
}

/// Temporarily suspend allocator charging (used inside `SimFabric`'s `NodeCtx` methods).
#[inline]
pub fn with_paused<R>(f: impl FnOnce() -> R) -> R {
    let prev = PAUSED.swap(true, Ordering::SeqCst);
    let out = f();
    PAUSED.store(prev, Ordering::SeqCst);
    out
}

/// Update live RDMA MR bytes registered on aggregator `agg_id`.
pub fn add_mr_bytes(agg_id: usize, bytes: usize) {
    if agg_id >= MAX_TRACKED_AGGS {
        return;
    }
    let mr_now = AGG_MR_LIVE[agg_id].fetch_add(bytes, Ordering::SeqCst) + bytes;
    let heap_now = AGG_HEAP_LIVE[agg_id].load(Ordering::Relaxed).max(0) as usize;
    update_max(&AGG_TOTAL_PEAK[agg_id], heap_now.saturating_add(mr_now));
}

pub fn sub_mr_bytes(agg_id: usize, bytes: usize) {
    if agg_id >= MAX_TRACKED_AGGS {
        return;
    }
    let mut cur = AGG_MR_LIVE[agg_id].load(Ordering::SeqCst);
    loop {
        let next = cur.saturating_sub(bytes);
        match AGG_MR_LIVE[agg_id].compare_exchange_weak(cur, next, Ordering::SeqCst, Ordering::SeqCst)
        {
            Ok(_) => break,
            Err(actual) => cur = actual,
        }
    }
}

pub fn peak_total_bytes(agg_id: usize) -> usize {
    if agg_id >= MAX_TRACKED_AGGS {
        return 0;
    }
    AGG_TOTAL_PEAK[agg_id].load(Ordering::SeqCst)
}

pub fn peak_heap_bytes(agg_id: usize) -> usize {
    if agg_id >= MAX_TRACKED_AGGS {
        return 0;
    }
    AGG_HEAP_PEAK[agg_id].load(Ordering::SeqCst)
}

pub fn live_mr_bytes(agg_id: usize) -> usize {
    if agg_id >= MAX_TRACKED_AGGS {
        return 0;
    }
    AGG_MR_LIVE[agg_id].load(Ordering::SeqCst)
}
