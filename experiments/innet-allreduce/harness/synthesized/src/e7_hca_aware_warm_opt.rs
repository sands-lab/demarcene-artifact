//! Writable interior crate for Experiment E7 (`InNetAllReduce`).
//!
//! Design: direct worker-to-worker reduce-scatter + all-gather over lossless,
//! FIFO RDMA RC two-sided SENDs (with a length-framed TCP fallback), using
//! per-block adaptive encoding (zero / dense / bitmap / COO / runs).
//!
//! Each worker owns a contiguous ~1/N slice of the tensor. On submit, a worker
//! encodes its contribution for every owner slice in fixed-size blocks
//! (interleaved across owners) straight from the caller's tensor. Owners
//! accumulate in f64 and, as soon as a block has all N contributions, broadcast
//! the reduced block to every other worker. Per-worker wire volume is
//! 2*(N-1)/N*S dense (the ring lower bound) and much less for sparse data.
//!
//! CPU is the dominant cost, so the hot paths avoid redundant passes: no copy
//! of the input tensor, a tiny strided probe guesses each block's density so it
//! is read once (dense blocks are copied while counting nonzeros, sparse blocks
//! take a single mask pass that also counts them),
//! and the output starts as a zeroed allocation so sparse all-gather blocks are
//! scattered without zeroing. Our own contribution is copied straight into the
//! output; small pooled f64 block accumulators are opened only when a remote
//! contribution arrives, so no tensor-sized f64 buffer is allocated per epoch.
//! Opening an accumulator is fused with the first dense remote add and closing
//! it with the last add, and sent message buffers are recycled so large
//! encodes reuse already-faulted memory instead of fresh pages. Sparse
//! contributions never open an accumulator: they are added in f32 at their
//! nonzeros only, with exact TwoSum rounding errors kept aside and folded in
//! at finalization (f64-level accuracy without dense f64 passes).
//! Every message carries its block's max |x|, so the owner tracks a rigorous
//! per-block error bound and adds contributions (dense or sparse) in plain f32
//! (no f64 accumulator or TwoSum bookkeeping) while that bound stays inside the contract's
//! 1e-5 absolute slack; larger magnitudes fall back to the exact paths.
//!
//! On fast (CPU-bound) links, blocks of moderate density are sent dense: a
//! streaming copy is far cheaper in host CPU than per-nonzero encode/decode.
//!
//! Every (sender, receiver) pair is credit flow-controlled: a sender keeps at
//! most `win_bytes` / `WIN_MSGS` unacknowledged messages outstanding, and the
//! receiver returns cumulative credits on delivery (before processing, since a
//! delivered message no longer occupies NIC ingress). Total in-flight data
//! towards any node therefore stays below the NIC ingress headroom and the
//! per-QP RX/TX rings, avoiding RNR NAK backoff while a receiver is busy.
//!
//! Outputs are handed away each epoch, so after a completion an idle worker
//! pre-faults a zeroed output of the same length for the next epoch (on a
//! timer), moving page-fault work off the critical path.
//!
//! Optionally (`AGG_OFFLOAD`, currently off: it measured slower and costs
//! extra wire bytes), on fast links large tensors hand a tail share of the tensor to the (otherwise idle) aggregators: each
//! aggregator owns a slice, receives all N contributions per block, reduces
//! in a pooled f64 accumulator and sends the reduced block to every worker.
//! Aggregator memory is strictly bounded: a worker may have at most
//! `agg_win` unreleased blocks outstanding towards an aggregator, and a block
//! is only released (credited back to all workers) once its result has been
//! posted to every worker. Since all workers send an aggregator's blocks in
//! the same order, at most `agg_win` blocks are ever open or pending there.
//!
//! Every message carries its epoch; finished epochs are remembered and any
//! later message for them is dropped, so epochs never cross-contaminate.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::rc::Rc;

use perimeter::{
    AggregatorNode, ClusterConfig, InNetAllReduceInterior, NetEvent, NodeCtx, NodeId, WorkerNode,
};

/// Elements per block (must stay <= 65536 so in-block indices fit in u16,
/// and a multiple of 64 for the bitmap word masks). 1023 * 64 elements keeps
/// a dense message (+ header) just under the 256 KiB hardware WQE chunk while
/// halving the per-message callback/WQE overhead of 128 KiB blocks.
const BLOCK: usize = 1023 * 64;
/// Wire header size in bytes.
const HDR: usize = 44;
/// Largest data message (dense block).
const MAX_MSG: usize = HDR + 4 * BLOCK;

const KIND_RS: u8 = 1;
const KIND_AG: u8 = 2;
const KIND_CREDIT: u8 = 3;
/// Credit message: kind u8 | pad 3 | cumulative bytes u64 | cumulative msgs u64.
const CREDIT_LEN: usize = 20;

/// Total unacknowledged bytes allowed towards one receiver (split over senders).
const INGRESS_BUDGET: usize = 3 * 1024 * 1024;
/// Max unacknowledged messages per (sender, receiver) QP.
const WIN_MSGS: u64 = 40;
/// Receiver returns credits after this many processed messages...
const RET_MSGS: u64 = 10;
// ...or after a quarter of the byte window (see `Net::new`).

/// On fast links (>= `FAST_LINK_GBPS`) host CPU, not the wire, bounds
/// completion, and per-nonzero sparse encode/decode costs more than a
/// streaming dense copy once blocks are fairly dense: blocks with density
/// >= 1/`FAST_DENSE_DIV` go dense. (1/10 sent 5-15%-dense blocks dense, which
/// measured slower *and* inflated wire bytes; ~50% blocks gain a lot dense.)
const FAST_LINK_GBPS: f64 = 40.0;
const FAST_DENSE_DIV: usize = 3;

/// Whether large tensors hand a share to the aggregators. Measured a net
/// loss (iter 14: dense 24M 30.1 -> 34.1 ms, sparse 99% 20.5 -> 24.2 ms, and
/// +10% wire bytes since aggregator-owned elements cross the wire 2N instead
/// of 2(N-1) times), so it stays off; workers-only is the better trade-off.
const AGG_OFFLOAD: bool = false;
/// Max unreleased blocks per worker towards one aggregator (bounds the
/// aggregator's open accumulators + pending results to this many blocks).
const AGG_WIN_MAX: usize = 3;
/// Conservative scale on the modeled CPU-balanced aggregator share.
const AGG_SHARE_SCALE: f64 = 0.8;
/// Tensors shorter than this (elements) are reduced by workers only.
const AGG_MIN_LEN: usize = 512 * 1024;

/// Max idle block accumulators kept for reuse across blocks and epochs.
const POOL_MAX: usize = 64;
/// Messages at least this large use recycled, already-faulted buffers.
const BIG_MSG: usize = 16 * 1024;
/// Max idle message buffers (each `MAX_MSG` capacity) kept per worker.
const BUF_POOL_MAX: usize = 256;

/// Timer that pre-faults the next epoch's output buffer while idle.
const PREFAULT_TIMER: u64 = 1;
/// Outputs shorter than this (elements) are not worth pre-faulting.
const PREFAULT_MIN: usize = 64 * 1024;

/// Unit roundoff bound of an f32 add (>= 2^-24).
const ROUND_U: f64 = 6.0e-8;
/// Max absolute error a block may accumulate from plain (uncompensated) f32
/// adds; half the contract's 1e-5 absolute slack, the rest covers the final
/// relative roundings.
const ERR_LIMIT: f64 = 5.0e-6;

const ENC_ZERO: u8 = 0;
const ENC_DENSE: u8 = 1;
const ENC_BITMAP: u8 = 2;
const ENC_COO: u8 = 3;
const ENC_RUNS: u8 = 4;

pub struct CandidateInterior;

impl CandidateInterior {
    pub fn new() -> Self {
        Self
    }
}

impl Default for CandidateInterior {
    fn default() -> Self {
        Self::new()
    }
}

impl InNetAllReduceInterior for CandidateInterior {
    fn name(&self) -> &'static str {
        "direct_rs_ag_sparse_rdma_credit_aggshare"
    }

    fn create_worker(&self, worker_id: usize, cfg: &ClusterConfig) -> Box<dyn WorkerNode> {
        Box::new(Worker::new(worker_id, make_plan(cfg)))
    }

    fn create_aggregator(&self, _agg_id: usize, cfg: &ClusterConfig) -> Box<dyn AggregatorNode> {
        Box::new(Aggregator::new(make_plan(cfg)))
    }
}

// ---------------------------------------------------------------------------
// Cluster plan and partitioning helpers
// ---------------------------------------------------------------------------

/// Static per-cluster plan, derived identically on every node from the config.
#[derive(Clone, Copy)]
struct Plan {
    nw: usize,
    /// Aggregators used as slice owners for large tensors (0 = workers only).
    na: usize,
    /// Fraction of a large tensor owned by the aggregators.
    agg_share: f64,
    /// Max unreleased messages per worker towards one aggregator.
    agg_win: u64,
    /// Dense-encoding density threshold passed to `encode`.
    dense_div: usize,
}

fn make_plan(cfg: &ClusterConfig) -> Plan {
    let nw = cfg.num_workers.max(1);
    let fast = cfg.link_bandwidth_gbps >= FAST_LINK_GBPS;
    let dense_div = if fast { FAST_DENSE_DIV } else { 0 };
    // Aggregator ingress: N workers x `agg_win` full blocks within budget.
    let agg_win = ((INGRESS_BUDGET / MAX_MSG) / nw).min(AGG_WIN_MAX);
    let mut na = 0;
    if AGG_OFFLOAD && fast && nw >= 2 && agg_win > 0 {
        // Worker ingress: every sending peer keeps a >= 2-block window.
        let slots = INGRESS_BUDGET / (2 * MAX_MSG);
        na = cfg.num_aggregators.min(slots.saturating_sub(nw - 1));
    }
    let mut agg_share = 0.0;
    if na > 0 {
        // CPU balance (per unit of tensor): a worker's post-submit work is
        // ~1 + 2(N-1)f for a worker-owned share f, an aggregator's
        // ~(2N+2)g for its share g, with N*f + A*g = 1.
        let (n, a) = (nw as f64, na as f64);
        let f = (2.0 * n + 2.0 - a) / (2.0 * a * (n - 1.0) + n * (2.0 * n + 2.0));
        agg_share = (1.0 - n * f).max(0.0) * AGG_SHARE_SCALE * agg_win as f64
            / AGG_WIN_MAX as f64;
        agg_share = agg_share.min(0.9);
        if agg_share < 0.05 {
            na = 0;
            agg_share = 0.0;
        }
    }
    Plan {
        nw,
        na,
        agg_share,
        agg_win: agg_win as u64,
        dense_div,
    }
}

/// Per-peer byte window towards a receiver (its ingress budget split over
/// all its senders, but at least two full blocks for credit liveness).
fn peer_window(plan: &Plan) -> u64 {
    let senders = (plan.nw.saturating_sub(1) + plan.na).max(1);
    (INGRESS_BUDGET / senders).max(2 * MAX_MSG) as u64
}

/// Slice boundaries of all owners of a `len`-element tensor: owner `j`
/// (workers `0..nw`, then aggregators) owns `b[j]..b[j + 1]`.
fn owner_bounds(plan: &Plan, len: usize) -> Vec<usize> {
    let nw = plan.nw;
    let (lw, na) = if plan.na > 0 && len >= AGG_MIN_LEN {
        (len - (len as f64 * plan.agg_share) as usize, plan.na)
    } else {
        (len, 0)
    };
    let mut b: Vec<usize> = (0..=nw).map(|j| range_start(lw, nw, j)).collect();
    b.extend((1..=na).map(|a| lw + range_start(len - lw, na, a)));
    b
}

fn range_start(len: usize, nw: usize, j: usize) -> usize {
    ((len as u128 * j as u128) / nw as u128) as usize
}

fn nblocks(len: usize) -> usize {
    (len + BLOCK - 1) / BLOCK
}

// ---------------------------------------------------------------------------
// Wire format
// ---------------------------------------------------------------------------
//
// 0: kind u8 | 1: enc u8 | 2..4: pad | 4..12: epoch u64 | 12..20: total len u64
// 20..28: block start u64 | 28..32: n u32 | 32..36: nnz u32 | 36..40: runs u32
// 40..44: max |x| f32 bits | followed by the encoded body.

struct Hdr {
    kind: u8,
    enc: u8,
    epoch: u64,
    total: usize,
    start: usize,
    n: usize,
    nnz: usize,
    runs: usize,
    /// Upper bound on |x| over the block (infinite for inf/NaN content).
    amax: f64,
}

/// Bound for `|x|` given the max of `x.to_bits() << 1` (sign shifted out,
/// which orders finite magnitudes like their values).
fn shifted_bits_bound(m: u32) -> f64 {
    let b = m >> 1;
    if b >= 0x7f80_0000 {
        f64::INFINITY
    } else {
        f32::from_bits(b) as f64
    }
}

fn abs_bound(data: &[f32]) -> f64 {
    shifted_bits_bound(data.iter().fold(0u32, |m, &x| m.max(x.to_bits() << 1)))
}

fn rd_u16(p: &[u8], o: usize) -> usize {
    u16::from_le_bytes([p[o], p[o + 1]]) as usize
}

fn rd_u32(p: &[u8], o: usize) -> usize {
    u32::from_le_bytes([p[o], p[o + 1], p[o + 2], p[o + 3]]) as usize
}

fn rd_f32(p: &[u8], o: usize) -> f32 {
    f32::from_le_bytes([p[o], p[o + 1], p[o + 2], p[o + 3]])
}

fn rd_u64(p: &[u8], o: usize) -> u64 {
    let mut b = [0u8; 8];
    b.copy_from_slice(&p[o..o + 8]);
    u64::from_le_bytes(b)
}

#[allow(clippy::too_many_arguments)]
fn write_header(
    buf: &mut [u8],
    kind: u8,
    enc: u8,
    epoch: u64,
    total: usize,
    start: usize,
    n: usize,
    nnz: usize,
    runs: usize,
    mx: u32,
) {
    buf[0] = kind;
    buf[1] = enc;
    buf[2] = 0;
    buf[3] = 0;
    buf[4..12].copy_from_slice(&epoch.to_le_bytes());
    buf[12..20].copy_from_slice(&(total as u64).to_le_bytes());
    buf[20..28].copy_from_slice(&(start as u64).to_le_bytes());
    buf[28..32].copy_from_slice(&(n as u32).to_le_bytes());
    buf[32..36].copy_from_slice(&(nnz as u32).to_le_bytes());
    buf[36..40].copy_from_slice(&(runs as u32).to_le_bytes());
    buf[40..44].copy_from_slice(&mx.to_le_bytes());
}

fn parse_header(p: &[u8]) -> Option<Hdr> {
    if p.len() < HDR {
        return None;
    }
    let h = Hdr {
        kind: p[0],
        enc: p[1],
        epoch: rd_u64(p, 4),
        total: rd_u64(p, 12) as usize,
        start: rd_u64(p, 20) as usize,
        n: rd_u32(p, 28),
        nnz: rd_u32(p, 32),
        runs: rd_u32(p, 36),
        amax: shifted_bits_bound(rd_u32(p, 40) as u32),
    };
    if h.n == 0 || h.n > BLOCK || h.nnz > h.n || h.runs > h.nnz {
        return None;
    }
    let want = match h.enc {
        ENC_ZERO => 0,
        ENC_DENSE => 4 * h.n,
        ENC_BITMAP => (h.n + 7) / 8 + 4 * h.nnz,
        ENC_COO => 6 * h.nnz,
        ENC_RUNS => 4 * h.runs + 4 * h.nnz,
        _ => return None,
    };
    if p.len() - HDR != want {
        return None;
    }
    match h.start.checked_add(h.n) {
        Some(e) if e <= h.total => Some(h),
        _ => None,
    }
}

fn put_run(rr: &mut [u8], r: &mut usize, start: usize, len: usize) {
    rr[*r..*r + 2].copy_from_slice(&(start as u16).to_le_bytes());
    rr[*r + 2..*r + 4].copy_from_slice(&((len - 1) as u16).to_le_bytes());
    *r += 4;
}

/// Get a message buffer of `size` bytes. Large buffers come from a recycled
/// pool (uniform `MAX_MSG` capacity), avoiding fresh page faults. Recycled
/// buffers keep stale bytes rather than being re-zeroed: every encoding
/// overwrites the header and its whole body.
fn take_buf(pool: &mut Vec<Vec<u8>>, size: usize) -> Vec<u8> {
    if size < BIG_MSG {
        return vec![0u8; size];
    }
    let mut buf = pool.pop().unwrap_or_else(|| Vec::with_capacity(MAX_MSG));
    if buf.len() >= size {
        buf.truncate(size);
    } else {
        buf.resize(size, 0);
    }
    buf
}

/// Return a large message buffer to the recycle pool of at most `cap`
/// buffers (small ones are dropped).
fn give_buf(pool: &mut Vec<Vec<u8>>, cap: usize, buf: Vec<u8>) {
    if buf.capacity() >= MAX_MSG && pool.len() < cap {
        pool.push(buf);
    }
}

/// Encode one block, picking the smallest of the available encodings (or
/// dense once density reaches 1/`dense_div`, when `dense_div > 0`).
/// A 32-sample strided probe guesses the density so the block is read only
/// once in the common cases: likely-dense blocks are copied while counting
/// nonzeros in the same pass, and likely-sparse blocks go straight to a single
/// mask pass (all-zero 64-element chunks skipped by a vectorizable OR) that
/// also yields the nonzero and run counts. A wrong guess just falls back to
/// the other path, re-reading the block from cache.
#[allow(clippy::too_many_arguments)]
fn encode(
    kind: u8,
    epoch: u64,
    total: usize,
    start: usize,
    data: &[f32],
    dense_div: usize,
    pool: &mut Vec<Vec<u8>>,
) -> Vec<u8> {
    let n = data.len();
    let bm = (n + 7) / 8;
    let dense_ok = |nnz: usize| bm + 4 * nnz >= 4 * n || (dense_div > 0 && nnz * dense_div >= n);

    let step = (n / 32).max(1);
    let mut seen = 0usize;
    let mut hits = 0usize;
    for &x in data.iter().step_by(step) {
        seen += 1;
        hits += (x != 0.0) as usize;
    }
    let guess_dense = if dense_div > 0 {
        hits * dense_div >= seen
    } else {
        hits == seen
    };
    if guess_dense {
        let mut buf = take_buf(pool, HDR + 4 * n);
        let mut nnz = 0usize;
        let mut mx = 0u32;
        for (dst, &x) in buf[HDR..].chunks_exact_mut(4).zip(data) {
            dst.copy_from_slice(&x.to_le_bytes());
            // Shifting out the sign bit: zero iff `x == 0.0`, else |x| order.
            let b = x.to_bits() << 1;
            nnz += (b != 0) as usize;
            mx = mx.max(b);
        }
        if nnz > 0 && dense_ok(nnz) {
            write_header(&mut buf, kind, ENC_DENSE, epoch, total, start, n, nnz, 0, mx >> 1);
            return buf;
        }
        // Back where it came from (just popped, so the pool has room).
        if buf.capacity() >= MAX_MSG {
            pool.push(buf);
        }
    }

    let words = (n + 63) / 64;
    let mut masks = [0u64; BLOCK / 64];
    let mut nnz = 0usize;
    let mut runs = 0usize;
    let mut prev_top = 0u64;
    let mut mx = 0u32;
    for (w, chunk) in data.chunks(64).enumerate() {
        // Shifting out the sign bit makes -0.0 count as zero, like `x != 0.0`,
        // and orders the rest by magnitude: the max is 0 iff all are zero.
        let cm = chunk.iter().fold(0u32, |m, &x| m.max(x.to_bits() << 1));
        if cm == 0 {
            prev_top = 0;
            continue;
        }
        mx = mx.max(cm);
        let mut m = 0u64;
        for (j, &x) in chunk.iter().enumerate() {
            m |= ((x != 0.0) as u64) << j;
        }
        masks[w] = m;
        nnz += m.count_ones() as usize;
        // A run starts at each set bit whose predecessor bit is clear.
        runs += (m & !((m << 1) | prev_top)).count_ones() as usize;
        prev_top = m >> 63;
    }
    if nnz == 0 {
        let mut buf = vec![0u8; HDR];
        write_header(&mut buf, kind, ENC_ZERO, epoch, total, start, n, 0, 0, 0);
        return buf;
    }
    if dense_ok(nnz) {
        let mut buf = take_buf(pool, HDR + 4 * n);
        write_header(&mut buf, kind, ENC_DENSE, epoch, total, start, n, nnz, 0, mx >> 1);
        for (dst, &x) in buf[HDR..].chunks_exact_mut(4).zip(data) {
            dst.copy_from_slice(&x.to_le_bytes());
        }
        return buf;
    }
    let masks = &masks[..words];

    let mut enc = ENC_BITMAP;
    let mut best = bm + 4 * nnz;
    for &(e, c) in [(ENC_COO, 6 * nnz), (ENC_RUNS, 4 * runs + 4 * nnz)].iter() {
        if c < best {
            enc = e;
            best = c;
        }
    }
    let mut buf = take_buf(pool, HDR + best);
    write_header(&mut buf, kind, enc, epoch, total, start, n, nnz, runs, mx >> 1);
    let body = &mut buf[HDR..];
    match enc {
        ENC_BITMAP => {
            let (bits, vals) = body.split_at_mut(bm);
            let mut k = 0usize;
            for (w, &m0) in masks.iter().enumerate() {
                let o = 8 * w;
                let l = (bm - o).min(8);
                bits[o..o + l].copy_from_slice(&m0.to_le_bytes()[..l]);
                let mut m = m0;
                while m != 0 {
                    let i = 64 * w + m.trailing_zeros() as usize;
                    m &= m - 1;
                    vals[k..k + 4].copy_from_slice(&data[i].to_le_bytes());
                    k += 4;
                }
            }
        }
        ENC_COO => {
            let mut k = 0usize;
            for (w, &m0) in masks.iter().enumerate() {
                let mut m = m0;
                while m != 0 {
                    let i = 64 * w + m.trailing_zeros() as usize;
                    m &= m - 1;
                    body[k..k + 2].copy_from_slice(&(i as u16).to_le_bytes());
                    body[k + 2..k + 6].copy_from_slice(&data[i].to_le_bytes());
                    k += 6;
                }
            }
        }
        _ => {
            let (rr, vals) = body.split_at_mut(4 * runs);
            let mut r = 0usize;
            let mut v = 0usize;
            let mut run_start = usize::MAX;
            let mut last = 0usize;
            for (w, &m0) in masks.iter().enumerate() {
                let mut m = m0;
                while m != 0 {
                    let i = 64 * w + m.trailing_zeros() as usize;
                    m &= m - 1;
                    if run_start == usize::MAX {
                        run_start = i;
                    } else if i != last + 1 {
                        put_run(rr, &mut r, run_start, last + 1 - run_start);
                        run_start = i;
                    }
                    last = i;
                    vals[v..v + 4].copy_from_slice(&data[i].to_le_bytes());
                    v += 4;
                }
            }
            if run_start != usize::MAX {
                put_run(rr, &mut r, run_start, last + 1 - run_start);
            }
        }
    }
    buf
}

/// Visit every (in-block index, value) pair of a sparse-encoded body.
fn visit_sparse(h: &Hdr, body: &[u8], mut f: impl FnMut(usize, f32)) {
    match h.enc {
        ENC_BITMAP => {
            let bm = (h.n + 7) / 8;
            let (bits, vals) = body.split_at(bm);
            let mut k = 0;
            for (w, word) in bits.chunks(8).enumerate() {
                let mut b = [0u8; 8];
                b[..word.len()].copy_from_slice(word);
                let mut m = u64::from_le_bytes(b);
                while m != 0 {
                    let t = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let i = w * 64 + t;
                    if i < h.n && k < h.nnz {
                        f(i, rd_f32(vals, 4 * k));
                        k += 1;
                    }
                }
            }
        }
        ENC_COO => {
            for k in 0..h.nnz {
                let o = 6 * k;
                let i = rd_u16(body, o);
                if i < h.n {
                    f(i, rd_f32(body, o + 2));
                }
            }
        }
        ENC_RUNS => {
            let vals = &body[4 * h.runs..];
            let mut k = 0;
            for r in 0..h.runs {
                let s = rd_u16(body, 4 * r);
                let l = rd_u16(body, 4 * r + 2) + 1;
                for i in s..s + l {
                    if i < h.n && k < h.nnz {
                        f(i, rd_f32(vals, 4 * k));
                        k += 1;
                    }
                }
            }
        }
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// Credit flow-controlled transport
// ---------------------------------------------------------------------------

/// Per-peer link state (cumulative counters never reset across epochs).
#[derive(Default)]
struct Link {
    /// Data messages waiting for send credit.
    queue: VecDeque<Rc<Vec<u8>>>,
    /// Max unacknowledged bytes / messages towards this peer.
    win_bytes: u64,
    win_msgs: u64,
    sent_bytes: u64,
    sent_msgs: u64,
    acked_bytes: u64,
    acked_msgs: u64,
    recv_bytes: u64,
    recv_msgs: u64,
    returned_bytes: u64,
    returned_msgs: u64,
}

struct Net {
    use_tcp: bool,
    /// Link index `i < nw` is worker `i`; `i >= nw` is aggregator `i - nw`.
    nw: usize,
    links: Vec<Link>,
    ret_bytes: u64,
    /// Recycled large message buffers (see `take_buf`), at most `buf_cap`.
    bufs: Vec<Vec<u8>>,
    buf_cap: usize,
    /// Dense-encoding density threshold passed to `encode`.
    dense_div: usize,
}

impl Net {
    /// Links to all workers plus the first `n_aggs` aggregators.
    fn new(plan: &Plan, n_aggs: usize, buf_cap: usize) -> Self {
        let win = peer_window(plan);
        let links = (0..plan.nw + n_aggs)
            .map(|i| {
                let mut l = Link::default();
                if i < plan.nw {
                    l.win_bytes = win;
                    l.win_msgs = WIN_MSGS;
                } else {
                    // Aggregators release whole blocks (message credits only).
                    l.win_bytes = u64::MAX / 4;
                    l.win_msgs = plan.agg_win;
                }
                l
            })
            .collect();
        Self {
            use_tcp: false,
            nw: plan.nw,
            links,
            // <= win - MAX_MSG since win >= 2 * MAX_MSG, so a blocked sender
            // always has enough outstanding to trigger a credit return.
            ret_bytes: win / 4,
            bufs: Vec::new(),
            buf_cap,
            dense_div: plan.dense_div,
        }
    }

    fn raw_send(&mut self, ctx: &mut dyn NodeCtx, dst: usize, msg: &[u8]) {
        let d = if dst < self.nw {
            NodeId::Worker(dst)
        } else {
            NodeId::Aggregator(dst - self.nw)
        };
        if !self.use_tcp {
            if ctx.rdma_send(d, msg, 0).is_ok() {
                return;
            }
            self.use_tcp = true;
        }
        let mut framed = Vec::with_capacity(4 + msg.len());
        framed.extend_from_slice(&(msg.len() as u32).to_le_bytes());
        framed.extend_from_slice(msg);
        let _ = ctx.tcp_send(d, &framed);
    }

    fn enqueue(&mut self, ctx: &mut dyn NodeCtx, dst: usize, msg: Rc<Vec<u8>>) {
        if dst >= self.links.len() {
            return;
        }
        self.links[dst].queue.push_back(msg);
        self.flush(ctx, dst);
    }

    /// Post queued messages to `dst` while the credit window allows.
    fn flush(&mut self, ctx: &mut dyn NodeCtx, dst: usize) {
        loop {
            let msg = {
                let l = &mut self.links[dst];
                let len = match l.queue.front() {
                    Some(m) => m.len() as u64,
                    None => break,
                };
                let ob = l.sent_bytes - l.acked_bytes;
                let om = l.sent_msgs - l.acked_msgs;
                if om >= l.win_msgs || (ob > 0 && ob + len > l.win_bytes) {
                    break;
                }
                match l.queue.pop_front() {
                    Some(m) => {
                        l.sent_bytes += len;
                        l.sent_msgs += 1;
                        m
                    }
                    None => break,
                }
            };
            self.raw_send(ctx, dst, msg.as_slice());
            // The last holder of a sent message recycles its buffer.
            if let Ok(v) = Rc::try_unwrap(msg) {
                give_buf(&mut self.bufs, self.buf_cap, v);
            }
        }
    }

    /// Account a processed data message from `src`; return credits if due.
    fn on_received(&mut self, ctx: &mut dyn NodeCtx, src: usize, len: usize) {
        if src >= self.links.len() {
            return;
        }
        let thr = self.ret_bytes;
        let due = {
            let l = &mut self.links[src];
            l.recv_bytes += len as u64;
            l.recv_msgs += 1;
            if l.recv_bytes - l.returned_bytes >= thr || l.recv_msgs - l.returned_msgs >= RET_MSGS
            {
                l.returned_bytes = l.recv_bytes;
                l.returned_msgs = l.recv_msgs;
                Some((l.recv_bytes, l.recv_msgs))
            } else {
                None
            }
        };
        if let Some((b, m)) = due {
            let mut c = [0u8; CREDIT_LEN];
            c[0] = KIND_CREDIT;
            c[4..12].copy_from_slice(&b.to_le_bytes());
            c[12..20].copy_from_slice(&m.to_le_bytes());
            self.raw_send(ctx, src, &c);
        }
    }

    fn on_credit(&mut self, ctx: &mut dyn NodeCtx, src: usize, p: &[u8]) {
        if src >= self.links.len() {
            return;
        }
        let b = rd_u64(p, 4);
        let m = rd_u64(p, 12);
        {
            let l = &mut self.links[src];
            l.acked_bytes = l.acked_bytes.max(b.min(l.sent_bytes));
            l.acked_msgs = l.acked_msgs.max(m.min(l.sent_msgs));
        }
        self.flush(ctx, src);
    }
}

// ---------------------------------------------------------------------------
// Worker
// ---------------------------------------------------------------------------

struct EpochState {
    epoch: u64,
    len: usize,
    own_start: usize,
    own_len: usize,
    own_nb: usize,
    /// Per owned block f64 accumulator, opened (from a worker-wide pool) only
    /// once a remote contribution arrives. While closed, the block's partial
    /// sum lives in `result` (zero before submit, our own values after).
    acc: Vec<Option<Vec<f64>>>,
    /// Per owned block exact TwoSum rounding errors `(in-block index, err)`
    /// of f32 adds made into `result` while the accumulator is closed, so
    /// sparse contributions never pay for a dense f64 open/close. Folded
    /// into the accumulator when it opens, or into `result` on finalize.
    corr: Vec<Vec<(u32, f32)>>,
    /// Per owned block sum of contributions' max |x| (bounds every partial sum).
    abound: Vec<f64>,
    /// Per owned block accumulated error bound of plain f32 adds made into
    /// `result`; such adds are only taken while this stays <= `ERR_LIMIT`.
    ebound: Vec<f64>,
    /// Contributions received per owned block (including our own).
    counts: Vec<usize>,
    own_final: usize,
    foreign_nb: usize,
    ag_recv: usize,
    /// Zero-initialized output; filled by all-gather and own finalization.
    result: Vec<f32>,
    submitted: bool,
    /// Owner slice boundaries (see `owner_bounds`).
    bounds: Vec<usize>,
    /// Number of (block, owner) slots iterated when sending our contribution.
    rs_total: usize,
}

impl EpochState {
    /// `result` must be all zeros with length `len`.
    fn new(epoch: u64, me: usize, plan: &Plan, len: usize, result: Vec<f32>) -> Self {
        let bounds = owner_bounds(plan, len);
        let no = bounds.len() - 1;
        let own_start = bounds[me];
        let own_len = bounds[me + 1] - own_start;
        let own_nb = nblocks(own_len);
        let mut foreign_nb = 0;
        let mut max_nb = 0;
        for j in 0..no {
            let nb = nblocks(bounds[j + 1] - bounds[j]);
            max_nb = max_nb.max(nb);
            if j != me {
                foreign_nb += nb;
            }
        }
        Self {
            epoch,
            len,
            own_start,
            own_len,
            own_nb,
            acc: vec![None; own_nb],
            corr: vec![Vec::new(); own_nb],
            abound: vec![0.0; own_nb],
            ebound: vec![0.0; own_nb],
            counts: vec![0; own_nb],
            own_final: 0,
            foreign_nb,
            ag_recv: 0,
            result,
            submitted: false,
            bounds,
            rs_total: max_nb * (no - 1),
        }
    }

    fn is_complete(&self) -> bool {
        self.submitted && self.own_final == self.own_nb && self.ag_recv == self.foreign_nb
    }
}

fn finalize_block(
    st: &mut EpochState,
    b: usize,
    me: usize,
    nw: usize,
    net: &mut Net,
    pool: &mut Vec<Vec<f64>>,
    ctx: &mut dyn NodeCtx,
) {
    let s = b * BLOCK;
    let e = (s + BLOCK).min(st.own_len);
    let gs = st.own_start + s;
    let ge = st.own_start + e;
    if let Some(acc) = st.acc[b].take() {
        for (r, a) in st.result[gs..ge].iter_mut().zip(&acc) {
            *r = *a as f32;
        }
        if pool.len() < POOL_MAX {
            pool.push(acc);
        }
    }
    // Fold pending TwoSum rounding errors from sparse f32 adds.
    let corr = std::mem::take(&mut st.corr[b]);
    let out = &mut st.result[gs..ge];
    for &(i, err) in &corr {
        let r = &mut out[i as usize];
        *r = (*r as f64 + err as f64) as f32;
    }
    let dd = net.dense_div;
    let msg = Rc::new(encode(KIND_AG, st.epoch, st.len, gs, &st.result[gs..ge], dd, &mut net.bufs));
    st.own_final += 1;
    for k in 1..nw {
        net.enqueue(ctx, (me + k) % nw, Rc::clone(&msg));
    }
}

/// Knuth TwoSum: `s = fl(a + b)` and the exact rounding error `e`, so that
/// `s + e == a + b` exactly (`e == 0` whenever either operand is zero).
#[inline(always)]
fn two_sum(a: f32, b: f32) -> (f32, f32) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

/// Whether one more plain f32 add into a block whose partial sums are bounded
/// by `abound` (including the new term) keeps its accumulated absolute error
/// within `ERR_LIMIT`; if so, charge it to `ebound`. Each add rounds with
/// error <= u * |computed partial|, and |computed partial| <= abound + ebound.
fn plain_add_ok(ebound: &mut f64, abound: f64) -> bool {
    let e = *ebound + ROUND_U * (abound + *ebound);
    if e <= ERR_LIMIT {
        *ebound = e;
        true
    } else {
        false
    }
}

/// Add a remote contribution into a block's f64 accumulator.
fn add_acc(acc: &mut [f64], h: &Hdr, body: &[u8]) {
    match h.enc {
        ENC_ZERO => {}
        ENC_DENSE => {
            for (a, c) in acc.iter_mut().zip(body.chunks_exact(4)) {
                *a += f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64;
            }
        }
        _ => visit_sparse(h, body, |i, v| acc[i] += v as f64),
    }
}

/// Fold the final remote contribution and write the block's sums to `out`
/// (dense contributions are fused into the single f64 -> f32 pass).
fn close_acc(out: &mut [f32], acc: &mut [f64], h: &Hdr, body: &[u8]) {
    if h.enc == ENC_DENSE {
        for ((r, a), c) in out.iter_mut().zip(acc.iter()).zip(body.chunks_exact(4)) {
            *r = (*a + f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64) as f32;
        }
    } else {
        add_acc(acc, h, body);
        for (r, a) in out.iter_mut().zip(acc.iter()) {
            *r = *a as f32;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_rs(
    st: &mut EpochState,
    h: &Hdr,
    body: &[u8],
    me: usize,
    nw: usize,
    net: &mut Net,
    pool: &mut Vec<Vec<f64>>,
    ctx: &mut dyn NodeCtx,
) {
    if h.start < st.own_start {
        return;
    }
    let off = h.start - st.own_start;
    if off % BLOCK != 0 || off >= st.own_len {
        return;
    }
    let b = off / BLOCK;
    if h.n != BLOCK.min(st.own_len - off) || st.counts[b] >= nw {
        return;
    }
    let s = h.start;
    let e = s + h.n;
    let last = st.counts[b] + 1 == nw;
    st.abound[b] += h.amax;
    match st.acc[b].take() {
        Some(mut acc) => {
            if last {
                close_acc(&mut st.result[s..e], &mut acc, h, body);
                if pool.len() < POOL_MAX {
                    pool.push(acc);
                }
            } else {
                add_acc(&mut acc, h, body);
                st.acc[b] = Some(acc);
            }
        }
        None => {
            let tgt = &mut st.result[s..e];
            if last {
                // Only f32 partial sums sit in `result`: fold this one in
                // with a single final rounding; `finalize_block` then folds
                // any pending TwoSum errors.
                match h.enc {
                    ENC_ZERO => {}
                    ENC_DENSE => {
                        for (r, c) in tgt.iter_mut().zip(body.chunks_exact(4)) {
                            *r += f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                        }
                    }
                    _ => visit_sparse(h, body, |i, v| tgt[i] = (tgt[i] as f64 + v as f64) as f32),
                }
            } else if h.enc != ENC_ZERO && plain_add_ok(&mut st.ebound[b], st.abound[b]) {
                // Small magnitudes: a plain f32 add is provably accurate
                // (sparse adds touch fewer elements under the same bound, and
                // skip the TwoSum error bookkeeping).
                if h.enc == ENC_DENSE {
                    for (r, c) in tgt.iter_mut().zip(body.chunks_exact(4)) {
                        *r += f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    }
                } else {
                    visit_sparse(h, body, |i, v| tgt[i] += v);
                }
            } else if h.enc == ENC_DENSE {
                // Open the accumulator fused with the first dense remote add.
                let mut acc = pool.pop().unwrap_or_default();
                acc.clear();
                acc.extend(tgt.iter().zip(body.chunks_exact(4)).map(|(&r, c)| {
                    r as f64 + f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64
                }));
                for &(i, err) in &st.corr[b] {
                    acc[i as usize] += err as f64;
                }
                st.corr[b] = Vec::new();
                st.acc[b] = Some(acc);
            } else {
                // Sparse (or zero): touch only the nonzeros, in f32, keeping
                // each exact rounding error for later.
                let corr = &mut st.corr[b];
                visit_sparse(h, body, |i, v| {
                    let (sm, err) = two_sum(tgt[i], v);
                    tgt[i] = sm;
                    if err != 0.0 {
                        corr.push((i as u32, err));
                    }
                });
            }
        }
    }
    st.counts[b] += 1;
    if last {
        finalize_block(st, b, me, nw, net, pool, ctx);
    }
}

fn apply_ag(st: &mut EpochState, h: &Hdr, body: &[u8]) {
    let os = st.own_start;
    let oe = st.own_start + st.own_len;
    if st.own_len > 0 && h.start < oe && h.start + h.n > os {
        return;
    }
    // Each foreign block arrives exactly once (lossless FIFO transport) into a
    // zero-initialized output, so sparse blocks only scatter their nonzeros.
    let tgt = &mut st.result[h.start..h.start + h.n];
    match h.enc {
        ENC_ZERO => {}
        ENC_DENSE => {
            for (r, c) in tgt.iter_mut().zip(body.chunks_exact(4)) {
                *r = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        _ => visit_sparse(h, body, |i, v| tgt[i] = v),
    }
    st.ag_recv += 1;
}

/// Fresh zeroed output of `len` elements: the pre-faulted spare if it fits.
fn take_result(spare: &mut Vec<f32>, len: usize) -> Vec<f32> {
    if spare.len() == len {
        std::mem::take(spare)
    } else {
        vec![0.0; len]
    }
}

struct Worker {
    me: usize,
    nw: usize,
    plan: Plan,
    epochs: BTreeMap<u64, EpochState>,
    done: BTreeSet<u64>,
    net: Net,
    /// Recycled block accumulators (avoids page faults and zeroing per epoch).
    pool: Vec<Vec<f64>>,
    tcp_bufs: HashMap<NodeId, Vec<u8>>,
    /// Zeroed, already page-faulted output buffer for the next epoch, built
    /// while idle after a completion (outputs are handed away each epoch).
    spare: Vec<f32>,
    /// Length of the last completed epoch (the expected next length).
    spare_len: usize,
}

impl Worker {
    fn new(me: usize, plan: Plan) -> Self {
        Self {
            me,
            nw: plan.nw,
            plan,
            epochs: BTreeMap::new(),
            done: BTreeSet::new(),
            net: Net::new(&plan, plan.na, BUF_POOL_MAX),
            pool: Vec::new(),
            tcp_bufs: HashMap::new(),
            spare: Vec::new(),
            spare_len: 0,
        }
    }

    fn try_complete(&mut self, epoch: u64, ctx: &mut dyn NodeCtx) {
        let ready = match self.epochs.get(&epoch) {
            Some(st) => st.is_complete(),
            None => false,
        };
        if ready {
            if let Some(st) = self.epochs.remove(&epoch) {
                self.done.insert(epoch);
                let len = st.len;
                ctx.complete_epoch(epoch, st.result);
                if len >= PREFAULT_MIN && self.spare.len() != len {
                    self.spare_len = len;
                    ctx.set_timer(PREFAULT_TIMER, 1);
                }
            }
        }
    }

    fn handle_msg(&mut self, payload: &[u8], ctx: &mut dyn NodeCtx) {
        let h = match parse_header(payload) {
            Some(h) => h,
            None => return,
        };
        if self.done.contains(&h.epoch) {
            return;
        }
        let me = self.me;
        let nw = self.nw;
        let plan = self.plan;
        let spare = &mut self.spare;
        let st = self
            .epochs
            .entry(h.epoch)
            .or_insert_with(|| EpochState::new(h.epoch, me, &plan, h.total, take_result(spare, h.total)));
        if st.len != h.total {
            return;
        }
        let body = &payload[HDR..];
        match h.kind {
            KIND_RS => apply_rs(st, &h, body, me, nw, &mut self.net, &mut self.pool, ctx),
            KIND_AG => apply_ag(st, &h, body),
            _ => {}
        }
        self.try_complete(h.epoch, ctx);
    }

    fn dispatch(&mut self, src: NodeId, payload: &[u8], ctx: &mut dyn NodeCtx) {
        let s = match src {
            NodeId::Worker(j) => j,
            NodeId::Aggregator(a) => self.nw + a,
        };
        if payload.len() == CREDIT_LEN && payload[0] == KIND_CREDIT {
            self.net.on_credit(ctx, s, payload);
            return;
        }
        // The message has already left the NIC ingress buffer, so its credit
        // can go out before (possibly long) processing of the message.
        self.net.on_received(ctx, s, payload.len());
        self.handle_msg(payload, ctx);
    }
}

impl WorkerNode for Worker {
    fn on_submit(&mut self, epoch: u64, tensor: &[f32], ctx: &mut dyn NodeCtx) {
        if self.done.contains(&epoch) {
            return;
        }
        let me = self.me;
        let nw = self.nw;
        let plan = self.plan;
        {
            let spare = &mut self.spare;
            let st = self
                .epochs
                .entry(epoch)
                .or_insert_with(|| EpochState::new(epoch, me, &plan, tensor.len(), take_result(spare, tensor.len())));
            if st.len != tensor.len() {
                *st = EpochState::new(epoch, me, &plan, tensor.len(), vec![0.0; tensor.len()]);
            }
            if st.submitted {
                return;
            }
            st.submitted = true;
            let len = st.len;
            let no = st.bounds.len() - 1;

            // Get the NIC busy first: encode our contribution for every other
            // owner (workers and aggregators) straight from the caller's
            // tensor, interleaved by owner, each owner's blocks in order.
            for c in 0..st.rs_total {
                let b = c / (no - 1);
                let j = (me + 1 + c % (no - 1)) % no;
                let js = st.bounds[j];
                let je = st.bounds[j + 1];
                let s = js + b * BLOCK;
                if s >= je {
                    continue;
                }
                let e = (s + BLOCK).min(je);
                let dd = self.net.dense_div;
                let msg = encode(KIND_RS, epoch, len, s, &tensor[s..e], dd, &mut self.net.bufs);
                self.net.enqueue(ctx, j, Rc::new(msg));
            }

            // Then fold in our own contribution to the owned slice: straight
            // into `result` unless a remote contribution already opened the
            // block's f64 accumulator.
            let os = st.own_start;
            for b in 0..st.own_nb {
                let s = os + b * BLOCK;
                let e = (s + BLOCK).min(os + st.own_len);
                let last = st.counts[b] + 1 == nw;
                if !last {
                    st.abound[b] += abs_bound(&tensor[s..e]);
                }
                match st.acc[b].take() {
                    Some(mut acc) => {
                        if last {
                            let out = &mut st.result[s..e];
                            for ((r, a), &x) in out.iter_mut().zip(acc.iter()).zip(&tensor[s..e]) {
                                *r = (*a + x as f64) as f32;
                            }
                            if self.pool.len() < POOL_MAX {
                                self.pool.push(acc);
                            }
                        } else {
                            for (a, &x) in acc.iter_mut().zip(&tensor[s..e]) {
                                *a += x as f64;
                            }
                            st.acc[b] = Some(acc);
                        }
                    }
                    None => {
                        let out = &mut st.result[s..e];
                        let src = &tensor[s..e];
                        if st.counts[b] == 0 {
                            out.copy_from_slice(src);
                        } else if last
                            || plain_add_ok(&mut st.ebound[b], st.abound[b])
                        {
                            // Final rounding, or provably accurate plain add;
                            // pending TwoSum errors are folded on finalize.
                            for (r, &x) in out.iter_mut().zip(src) {
                                *r += x;
                            }
                        } else {
                            let corr = &mut st.corr[b];
                            for (i, (r, &x)) in out.iter_mut().zip(src).enumerate() {
                                let (sm, err) = two_sum(*r, x);
                                *r = sm;
                                if err != 0.0 {
                                    corr.push((i as u32, err));
                                }
                            }
                        }
                    }
                }
                st.counts[b] += 1;
                if last {
                    finalize_block(st, b, me, nw, &mut self.net, &mut self.pool, ctx);
                }
            }
        }
        self.try_complete(epoch, ctx);
    }

    fn on_net_event(&mut self, event: &NetEvent, ctx: &mut dyn NodeCtx) {
        match event {
            NetEvent::RdmaSendRecv { src, payload } => self.dispatch(*src, payload, ctx),
            NetEvent::TcpRecv { src, data } => {
                for f in tcp_frames(&mut self.tcp_bufs, *src, data) {
                    self.dispatch(*src, &f, ctx);
                }
            }
            _ => {}
        }
    }

    fn on_timer(&mut self, timer_id: u64, _ctx: &mut dyn NodeCtx) {
        // Only while idle: once the next epoch has started it owns an output.
        if timer_id != PREFAULT_TIMER || !self.epochs.is_empty() || self.spare.len() == self.spare_len {
            return;
        }
        let mut v = vec![0.0f32; self.spare_len];
        // Write (an opaque) zero into every page so it is faulted in now; a
        // literal zero store into calloc'd memory could be optimized away.
        let z = std::hint::black_box(0.0f32);
        for x in v.iter_mut().step_by(1024) {
            *x = z;
        }
        self.spare = v;
    }
}

/// Append a TCP chunk from `src` and split off all complete length-framed
/// messages (TCP fallback transport only).
fn tcp_frames(bufs: &mut HashMap<NodeId, Vec<u8>>, src: NodeId, data: &[u8]) -> Vec<Vec<u8>> {
    let buf = bufs.entry(src).or_default();
    buf.extend_from_slice(data);
    let mut out = Vec::new();
    let mut o = 0;
    while buf.len() - o >= 4 {
        let l = rd_u32(buf, o);
        if buf.len() - o - 4 < l {
            break;
        }
        out.push(buf[o + 4..o + 4 + l].to_vec());
        o += 4 + l;
    }
    let rest = buf.len() - o;
    buf.copy_within(o.., 0);
    buf.truncate(rest);
    out
}

// ---------------------------------------------------------------------------
// Aggregator: reduces the aggregator-owned tail slice of large tensors
// ---------------------------------------------------------------------------

/// One aggregator-owned block being reduced.
struct Slot {
    acc: Vec<f64>,
    /// Contributions received so far (one per worker).
    count: usize,
}

struct Aggregator {
    nw: usize,
    net: Net,
    /// Open blocks keyed by (epoch, block start); at most `agg_win` of them
    /// (plus pending results) exist at once, see the module docs.
    slots: HashMap<(u64, usize), Slot>,
    acc_pool: Vec<Vec<f64>>,
    /// Reused f32 staging buffer for encoding a reduced block.
    scratch: Vec<f32>,
    /// Reduced blocks in finalize order, still held until sent to all workers.
    pending: VecDeque<Rc<Vec<u8>>>,
    /// Cumulative blocks fully sent to every worker (= message credits).
    released: u64,
    tcp_bufs: HashMap<NodeId, Vec<u8>>,
}

impl Aggregator {
    fn new(plan: Plan) -> Self {
        Self {
            nw: plan.nw,
            net: Net::new(&plan, 0, AGG_WIN_MAX + 1),
            slots: HashMap::new(),
            acc_pool: Vec::new(),
            scratch: Vec::new(),
            pending: VecDeque::new(),
            released: 0,
            tcp_bufs: HashMap::new(),
        }
    }

    fn handle_data(&mut self, payload: &[u8], ctx: &mut dyn NodeCtx) {
        let h = match parse_header(payload) {
            Some(h) if h.kind == KIND_RS => h,
            _ => return,
        };
        let body = &payload[HDR..];
        let key = (h.epoch, h.start);
        let count = match self.slots.get_mut(&key) {
            Some(slot) => {
                if slot.acc.len() != h.n {
                    return;
                }
                add_acc(&mut slot.acc, &h, body);
                slot.count += 1;
                slot.count
            }
            None => {
                // Open the accumulator fused with the first contribution.
                let mut acc = self.acc_pool.pop().unwrap_or_default();
                acc.clear();
                if h.enc == ENC_DENSE {
                    acc.extend(
                        body.chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64),
                    );
                } else {
                    acc.resize(h.n, 0.0);
                    add_acc(&mut acc, &h, body);
                }
                self.slots.insert(key, Slot { acc, count: 1 });
                1
            }
        };
        if count < self.nw {
            return;
        }
        let slot = match self.slots.remove(&key) {
            Some(s) => s,
            None => return,
        };
        self.scratch.clear();
        self.scratch.extend(slot.acc.iter().map(|&a| a as f32));
        if self.acc_pool.len() < AGG_WIN_MAX {
            self.acc_pool.push(slot.acc);
        }
        let dd = self.net.dense_div;
        let msg = Rc::new(encode(KIND_AG, h.epoch, h.total, h.start, &self.scratch, dd, &mut self.net.bufs));
        self.pending.push_back(Rc::clone(&msg));
        for w in 0..self.nw {
            self.net.enqueue(ctx, w, Rc::clone(&msg));
        }
    }

    /// Release blocks whose result reached every worker's QP and credit them
    /// back to all workers (each worker sent exactly one message per block).
    fn release(&mut self, ctx: &mut dyn NodeCtx) {
        let mut n = 0u64;
        while self.pending.front().map_or(false, |m| Rc::strong_count(m) == 1) {
            if let Some(m) = self.pending.pop_front() {
                if let Ok(v) = Rc::try_unwrap(m) {
                    give_buf(&mut self.net.bufs, self.net.buf_cap, v);
                }
                n += 1;
            }
        }
        if n == 0 {
            return;
        }
        self.released += n;
        let mut c = [0u8; CREDIT_LEN];
        c[0] = KIND_CREDIT;
        // Byte credits are unused on aggregator links (left at zero).
        c[12..20].copy_from_slice(&self.released.to_le_bytes());
        for w in 0..self.nw {
            self.net.raw_send(ctx, w, &c);
        }
    }

    fn dispatch(&mut self, src: NodeId, payload: &[u8], ctx: &mut dyn NodeCtx) {
        let w = match src {
            NodeId::Worker(w) if w < self.nw => w,
            _ => return,
        };
        if payload.len() == CREDIT_LEN && payload[0] == KIND_CREDIT {
            self.net.on_credit(ctx, w, payload);
        } else {
            self.handle_data(payload, ctx);
        }
        self.release(ctx);
    }
}

impl AggregatorNode for Aggregator {
    fn on_net_event(&mut self, event: &NetEvent, ctx: &mut dyn NodeCtx) {
        match event {
            NetEvent::RdmaSendRecv { src, payload } => self.dispatch(*src, payload, ctx),
            NetEvent::TcpRecv { src, data } => {
                for f in tcp_frames(&mut self.tcp_bufs, *src, data) {
                    self.dispatch(*src, &f, ctx);
                }
            }
            _ => {}
        }
    }

    fn on_timer(&mut self, _timer_id: u64, _ctx: &mut dyn NodeCtx) {}
}
