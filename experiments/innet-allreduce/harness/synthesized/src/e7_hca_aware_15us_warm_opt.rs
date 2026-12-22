//! Writable interior crate for Experiment E7 (`InNetAllReduce`).
//!
//! Design: direct worker-to-worker reduce-scatter + all-gather over lossless,
//! FIFO RDMA RC two-sided SENDs (with a length-framed TCP fallback), using
//! per-block adaptive encoding (zero / dense / bitmap / COO / runs).
//!
//! The tensor is cut into fixed-size blocks; each worker owns a contiguous
//! range of `per = ceil(blocks / N)` blocks (block g belongs to worker
//! g / per). Workers stream their contribution for every foreign block. Owners accumulate
//! in f64 and, as soon as a block has all N contributions, broadcast the
//! reduced block to every other worker. Per-worker wire volume is
//! 2*(N-1)/N*S dense (the ring lower bound) and much less for sparse data, in a
//! single network hop each way.
//!
//! Flow control: every (sender, receiver) pair runs a credit window (bytes and
//! messages) acknowledged by the receiver's *application* after it has
//! processed the data. A receiver whose CPU is busy therefore never has more
//! than its share of the NIC ingress headroom / RX ring outstanding, which
//! avoids RoCE RNR NAK backoff stalls. All-gather traffic has priority over
//! reduce-scatter traffic on each link.
//!
//! The run is CPU-bound, so the hot paths avoid redundant passes:
//! - encoding probes a strided sample to detect dense blocks (no stats pass);
//!   on fast links medium-density blocks are sent dense too, since sparse
//!   encode/decode costs far more CPU per nonzero than a dense copy;
//!   otherwise it builds 16-element nonzero bitmasks with a branchless,
//!   all-zero-skipping scan, and every sparse encoding then walks only the set
//!   bits (O(nnz) work instead of O(n) branchy loops);
//! - bitmap decoding walks 64-bit words of set bits;
//! - the f64 accumulator is reused across epochs, and the first contribution to
//!   each block assigns instead of adding, so it never needs zero-filling;
//! - the local contribution lives in the output buffer; the first nonzero peer
//!   contribution is fused with it into the accumulator, and the last dense
//!   contribution is fused with the accumulator straight into the output (no
//!   separate finalize pass over the block);
//! - blocks whose peer contributions were all zero never touch the accumulator;
//! - sparse peer contributions scatter into an accumulator block kept clean
//!   (zero) across epochs and mark the touched indices, so finalizing them
//!   visits only those indices (no block-wide copy / fold / re-zero passes);
//!   blocks with many sparse nonzeros skip marking and finalize with a single
//!   fused linear fold + re-zero pass, which is cheaper at that density;
//! - the input tensor is never copied: every outgoing block is encoded straight
//!   from the borrowed tensor at submit time, while the output starts zeroed
//!   (lazily, via calloc) with only our own slice copied in, so a sparse
//!   all-gather only scatters nonzeros;
//! - an all-gather block is encoded once and shared (`Rc`) by all peer queues;
//! - after an epoch completes, a timer callback (off the critical path)
//!   allocates and page-faults a zeroed output buffer of the same length, which
//!   the next submit uses instead of faulting fresh pages while busy.
//!
//! Aggregators are left idle, so their metered memory stays at zero.
//! Every message carries its epoch; finished epochs are remembered and any
//! later message for them is dropped, so epochs never cross-contaminate.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::rc::Rc;

use perimeter::{
    AggregatorNode, ClusterConfig, InNetAllReduceInterior, NetEvent, NodeCtx, NodeId, WorkerNode,
};

/// Elements per block (must stay <= 65536 so in-block indices fit in u16).
const BLOCK: usize = 32 * 1024;
/// Wire header size in bytes.
const HDR: usize = 40;
/// Elements per nonzero-mask chunk.
const CH: usize = 16;

const KIND_RS: u8 = 1;
const KIND_AG: u8 = 2;
const KIND_ACK: u8 = 3;
/// Credit acknowledgement: kind u8 | pad | bytes u64 @8 | msgs u64 @16.
const ACK_LEN: usize = 24;

const ENC_ZERO: u8 = 0;
const ENC_DENSE: u8 = 1;
const ENC_BITMAP: u8 = 2;
const ENC_COO: u8 = 3;
const ENC_RUNS: u8 = 4;

/// Accumulator state of an owned block: untouched (clean).
const ACC_NONE: u8 = 0;
/// Accumulator holds the sum of some sparse peer contributions at the marked
/// indices and zero everywhere else (not our own).
const ACC_SPARSE: u8 = 3;
/// Elements per tile of the final dense fold.
const FOLD_TILE: usize = 512;
/// Touched-index mark words per block.
const MW: usize = BLOCK / 64;
/// Above this many sparse nonzeros per block, walking the touched-index marks
/// costs more than a linear pass, so marking stops and the block is finalized
/// by a fused linear fold + re-zero pass instead.
const LIN_THR: usize = BLOCK / 8;

/// Largest data message (a dense block).
const MAX_MSG: u64 = (HDR + 4 * BLOCK) as u64;
/// Receiver ingress headroom split among all senders.
const INGRESS_SHARE: u64 = 3 * 1024 * 1024;
const MIN_WIN_BYTES: u64 = 3 * MAX_MSG;
const MAX_WIN_BYTES: u64 = 1024 * 1024;
/// Outstanding messages per link (below TX depth and half the RX ring).
const WIN_MSGS: u64 = 48;
const ACK_EVERY_MSGS: u64 = WIN_MSGS / 4;
/// Maximum number of recycled message buffers kept per worker.
const POOL_MAX: usize = 512;
/// Timer that pre-faults the next epoch's output buffer once an epoch is done.
const TIMER_PREFAULT: u64 = 1;
/// Smallest output length (elements) worth pre-faulting.
const PREFAULT_MIN: usize = 64 * 1024;
/// f32 elements per 4 KiB page.
const PAGE_ELEMS: usize = 1024;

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
        "direct_rs_ag_sparse_rdma_credit"
    }

    fn create_worker(&self, worker_id: usize, cfg: &ClusterConfig) -> Box<dyn WorkerNode> {
        Box::new(Worker::new(
            worker_id,
            cfg.num_workers.max(1),
            cfg.link_bandwidth_gbps,
        ))
    }

    fn create_aggregator(&self, _agg_id: usize, _cfg: &ClusterConfig) -> Box<dyn AggregatorNode> {
        Box::new(IdleAggregator)
    }
}

// ---------------------------------------------------------------------------
// Partitioning helpers
// ---------------------------------------------------------------------------

/// Per-epoch block length: `BLOCK`, or smaller for small tensors so that the
/// blocks still spread over all workers (a multiple of 64, deterministic in
/// `len` and `nw` so every worker agrees on it).
fn block_len(len: usize, nw: usize) -> usize {
    let per = (len + nw - 1) / nw;
    (((per + 63) / 64) * 64).max(64).min(BLOCK)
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
// followed by the encoded body.

struct Hdr {
    kind: u8,
    enc: u8,
    epoch: u64,
    total: usize,
    start: usize,
    n: usize,
    nnz: usize,
    runs: usize,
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

/// Fixed-trip-count variant of `chunk_mask` for full chunks (the length check
/// lets the compiler drop bounds checks and fully unroll / vectorize).
#[allow(clippy::needless_range_loop)]
fn chunk_mask_full(c: &[f32]) -> u32 {
    let c = &c[..CH];
    let mut any = 0u32;
    for t in 0..CH {
        any |= c[t].to_bits() << 1;
    }
    if any == 0 {
        return 0;
    }
    let mut m = 0u32;
    for t in 0..CH {
        m |= (((c[t].to_bits() << 1) != 0) as u32) << t;
    }
    m
}

/// Nonzero bitmask of a chunk of at most `CH` elements (-0.0 counts as zero).
/// All-zero chunks are rejected by a cheap OR reduction first.
fn chunk_mask(c: &[f32]) -> u32 {
    if c.len() == CH {
        return chunk_mask_full(c);
    }
    let mut any = 0u32;
    for x in c {
        any |= x.to_bits() << 1;
    }
    if any == 0 {
        return 0;
    }
    let mut m = 0u32;
    for (t, x) in c.iter().enumerate() {
        m |= (((x.to_bits() << 1) != 0) as u32) << t;
    }
    m
}

/// Strided probe: a block with at least `dense_samples` nonzeros among 256
/// samples is sent dense. On fast links the sparse encode/decode CPU cost per
/// nonzero outweighs the extra wire bytes well below 100% density, so the
/// threshold is link-speed dependent. A wrong guess only costs time or bytes,
/// never correctness.
fn looks_dense(data: &[f32], dense_samples: usize) -> bool {
    let n = data.len();
    if n < 1024 {
        return false;
    }
    let step = n / 256;
    let mut cnt = 0usize;
    for i in 0..256 {
        cnt += (data[i * step] != 0.0) as usize;
    }
    cnt >= dense_samples
}

/// Sampled-nonzero threshold (out of 256) above which blocks are sent dense.
/// At 100 Gbps the crossover is ~27% density: below it (e.g. 15%) sparse
/// encoding costs about the same time as dense but saves most wire bytes;
/// above it (e.g. 50%) dense is far faster. On slow links only fully dense
/// blocks skip the exact sparse sizing.
fn dense_samples_for(link_gbps: f64) -> usize {
    let thr = 0.02 + 25.0 / link_gbps.max(1.0);
    ((thr * 256.0).ceil() as usize).clamp(1, 256)
}

fn write_dense(body: &mut [u8], data: &[f32]) {
    for (d, x) in body.chunks_exact_mut(4).zip(data) {
        d.copy_from_slice(&x.to_le_bytes());
    }
}

#[inline]
fn le_f32(c: &[u8]) -> f32 {
    f32::from_le_bytes([c[0], c[1], c[2], c[3]])
}

/// Final fold of an owned block: `out = own + stashed dense bodies + cur +
/// sparse accumulator` summed in f64 and rounded once, tile by tile so every
/// source is streamed exactly once. The accumulator (if any) is re-zeroed.
fn fold_block(out: &mut [f32], srcs: &[Vec<u8>], cur: Option<&[u8]>, mut acc: Option<&mut [f64]>) {
    let n = out.len();
    let mut tmp = [0f64; FOLD_TILE];
    let mut t0 = 0;
    while t0 < n {
        let t1 = (t0 + FOLD_TILE).min(n);
        let tv = &mut tmp[..t1 - t0];
        for (t, r) in tv.iter_mut().zip(&out[t0..t1]) {
            *t = *r as f64;
        }
        for s in srcs.iter().map(|v| &v[..]).chain(cur) {
            for (t, c) in tv.iter_mut().zip(s[4 * t0..4 * t1].chunks_exact(4)) {
                *t += le_f32(c) as f64;
            }
        }
        if let Some(a) = acc.as_mut() {
            for (t, x) in tv.iter_mut().zip(a[t0..t1].iter_mut()) {
                *t += *x;
                *x = 0.0;
            }
        }
        for (r, t) in out[t0..t1].iter_mut().zip(tv.iter()) {
            *r = *t as f32;
        }
        t0 = t1;
    }
}

/// Dense message built without zero-filling the body first: values are
/// converted through a small stack buffer and appended to the (recycled) `buf`.
fn dense_msg(
    mut buf: Vec<u8>,
    kind: u8,
    epoch: u64,
    total: usize,
    start: usize,
    data: &[f32],
) -> Vec<u8> {
    let n = data.len();
    buf.clear();
    buf.reserve(HDR + 4 * n);
    buf.resize(HDR, 0);
    write_header(&mut buf, kind, ENC_DENSE, epoch, total, start, n, n, 0);
    let mut tmp = [0u8; 1024];
    for c in data.chunks(256) {
        let t = &mut tmp[..4 * c.len()];
        write_dense(t, c);
        buf.extend_from_slice(t);
    }
    buf
}

/// Visit the in-block index of every set bit of the chunk masks, in order.
fn for_each_nz(masks: &[u16], mut f: impl FnMut(usize)) {
    for (ci, &m) in masks.iter().enumerate() {
        let mut m = m as u32;
        while m != 0 {
            let t = m.trailing_zeros() as usize;
            m &= m - 1;
            f(ci * CH + t);
        }
    }
}

/// Encode one block into the (recycled) `buf`, picking the smallest of the
/// available encodings.
#[allow(clippy::too_many_arguments)]
fn encode(
    mut buf: Vec<u8>,
    kind: u8,
    epoch: u64,
    total: usize,
    start: usize,
    data: &[f32],
    dense_samples: usize,
) -> Vec<u8> {
    let n = data.len();
    if looks_dense(data, dense_samples) {
        return dense_msg(buf, kind, epoch, total, start, data);
    }
    let mut masks = vec![0u16; (n + CH - 1) / CH];
    let mut nnz = 0usize;
    let mut runs = 0usize;
    let mut prev = 0u32;
    for (mi, c) in masks.iter_mut().zip(data.chunks(CH)) {
        let m = chunk_mask(c);
        *mi = m as u16;
        nnz += m.count_ones() as usize;
        runs += (m & !((m << 1) | prev)).count_ones() as usize;
        prev = (m >> (CH - 1)) & 1;
    }
    let bm = (n + 7) / 8;
    let mut enc = ENC_DENSE;
    let mut best = 4 * n;
    if nnz == 0 {
        enc = ENC_ZERO;
        best = 0;
    } else {
        let cands = [
            (ENC_BITMAP, bm + 4 * nnz),
            (ENC_COO, 6 * nnz),
            (ENC_RUNS, 4 * runs + 4 * nnz),
        ];
        for &(e, c) in cands.iter() {
            if c < best {
                enc = e;
                best = c;
            }
        }
    }
    buf.clear();
    buf.resize(HDR + best, 0);
    {
        let body = &mut buf[HDR..];
        match enc {
            ENC_DENSE => write_dense(body, data),
            ENC_BITMAP => {
                let (bits, vals) = body.split_at_mut(bm);
                for (i, b) in bits.iter_mut().enumerate() {
                    *b = (masks[i >> 1] >> ((i & 1) * 8)) as u8;
                }
                let mut k = 0usize;
                for_each_nz(&masks, |i| {
                    vals[k..k + 4].copy_from_slice(&data[i].to_le_bytes());
                    k += 4;
                });
            }
            ENC_COO => {
                let mut k = 0usize;
                for_each_nz(&masks, |i| {
                    body[k..k + 2].copy_from_slice(&(i as u16).to_le_bytes());
                    body[k + 2..k + 6].copy_from_slice(&data[i].to_le_bytes());
                    k += 6;
                });
            }
            ENC_RUNS => {
                let (rr, vals) = body.split_at_mut(4 * runs);
                let mut r = 0usize;
                let mut k = 0usize;
                let mut run_start = usize::MAX;
                let mut last = 0usize;
                for_each_nz(&masks, |i| {
                    if run_start == usize::MAX {
                        run_start = i;
                    } else if i != last + 1 {
                        put_run(rr, &mut r, run_start, last + 1 - run_start);
                        run_start = i;
                    }
                    last = i;
                    vals[k..k + 4].copy_from_slice(&data[i].to_le_bytes());
                    k += 4;
                });
                if run_start != usize::MAX {
                    put_run(rr, &mut r, run_start, last + 1 - run_start);
                }
            }
            _ => {}
        }
    }
    write_header(&mut buf, kind, enc, epoch, total, start, n, nnz, runs);
    buf
}

/// Visit every (in-block index, value) pair of a sparse-encoded body.
fn visit_sparse(h: &Hdr, body: &[u8], mut f: impl FnMut(usize, f32)) {
    match h.enc {
        ENC_BITMAP => {
            let bm = (h.n + 7) / 8;
            let (bits, vals) = body.split_at(bm);
            let mut k = 0;
            for (wi, w) in bits.chunks(8).enumerate() {
                let mut word = 0u64;
                for (j, &b) in w.iter().enumerate() {
                    word |= (b as u64) << (8 * j);
                }
                while word != 0 {
                    let t = word.trailing_zeros() as usize;
                    word &= word - 1;
                    let i = wi * 64 + t;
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

/// Scatter-add a sparse body into a clean accumulator block, marking every
/// touched index so finalization only visits those.
/// Once the block's sparse nonzero total `sp` exceeds `LIN_THR` the marks are
/// no longer maintained (finalization then uses a linear pass).
fn visit_marked(h: &Hdr, body: &[u8], acc: &mut [f64], mk: &mut [u64], sp: &mut usize) {
    *sp += h.nnz;
    if *sp > LIN_THR {
        visit_sparse(h, body, |i, v| acc[i] += v as f64);
        return;
    }
    visit_sparse(h, body, |i, v| {
        acc[i] += v as f64;
        mk[i >> 6] |= 1u64 << (i & 63);
    });
}

fn send_msg(use_tcp: &mut bool, ctx: &mut dyn NodeCtx, dst: usize, msg: &[u8]) {
    let d = NodeId::Worker(dst);
    if !*use_tcp {
        if ctx.rdma_send(d, msg, 0).is_ok() {
            return;
        }
        *use_tcp = true;
    }
    let mut framed = Vec::with_capacity(4 + msg.len());
    framed.extend_from_slice(&(msg.len() as u32).to_le_bytes());
    framed.extend_from_slice(msg);
    let _ = ctx.tcp_send(d, &framed);
}

// ---------------------------------------------------------------------------
// Credit-based flow control
// ---------------------------------------------------------------------------

type Msg = Rc<Vec<u8>>;

/// Per-peer send queues and cumulative credit counters. Credits are
/// cumulative byte / message counts, so acknowledgements are idempotent and
/// independent of epochs.
struct Net {
    use_tcp: bool,
    /// Encoding policy shared by all outgoing blocks (see `looks_dense`).
    dense_samples: usize,
    win_bytes: u64,
    ack_every_bytes: u64,
    /// All-gather (high priority) and reduce-scatter queues per destination.
    hi: Vec<VecDeque<Msg>>,
    lo: Vec<VecDeque<Msg>>,
    sent_b: Vec<u64>,
    sent_m: Vec<u64>,
    acked_b: Vec<u64>,
    acked_m: Vec<u64>,
    recv_b: Vec<u64>,
    recv_m: Vec<u64>,
    told_b: Vec<u64>,
    told_m: Vec<u64>,
    /// Recycled message buffers: sent messages return here, so steady-state
    /// epochs encode into warm memory instead of fresh (page-faulting) pages.
    pool: Vec<Vec<u8>>,
}

impl Net {
    fn new(nw: usize, link_gbps: f64) -> Self {
        let peers = (nw.max(2) - 1) as u64;
        let win_bytes = (INGRESS_SHARE / peers).clamp(MIN_WIN_BYTES, MAX_WIN_BYTES);
        Self {
            use_tcp: false,
            dense_samples: dense_samples_for(link_gbps),
            win_bytes,
            ack_every_bytes: win_bytes / 4,
            hi: (0..nw).map(|_| VecDeque::new()).collect(),
            lo: (0..nw).map(|_| VecDeque::new()).collect(),
            sent_b: vec![0; nw],
            sent_m: vec![0; nw],
            acked_b: vec![0; nw],
            acked_m: vec![0; nw],
            recv_b: vec![0; nw],
            recv_m: vec![0; nw],
            told_b: vec![0; nw],
            told_m: vec![0; nw],
            pool: Vec::new(),
        }
    }

    fn take_buf(&mut self) -> Vec<u8> {
        self.pool.pop().unwrap_or_default()
    }

    fn give_buf(&mut self, v: Vec<u8>) {
        if self.pool.len() < POOL_MAX {
            self.pool.push(v);
        }
    }

    /// Return a sent message's buffer to the pool once its last holder is done.
    fn recycle(&mut self, msg: Msg) {
        if let Ok(v) = Rc::try_unwrap(msg) {
            self.give_buf(v);
        }
    }

    fn enqueue(&mut self, ctx: &mut dyn NodeCtx, dst: usize, msg: Msg, hi: bool) {
        if hi {
            self.hi[dst].push_back(msg);
        } else {
            self.lo[dst].push_back(msg);
        }
        self.flush(ctx, dst);
    }

    /// Post queued messages to `dst` while its credit window allows.
    fn flush(&mut self, ctx: &mut dyn NodeCtx, dst: usize) {
        loop {
            let ib = self.sent_b[dst].saturating_sub(self.acked_b[dst]);
            let im = self.sent_m[dst].saturating_sub(self.acked_m[dst]);
            if im >= WIN_MSGS {
                return;
            }
            let from_hi = !self.hi[dst].is_empty();
            let front = if from_hi {
                self.hi[dst].front()
            } else {
                self.lo[dst].front()
            };
            let len = match front {
                Some(m) => m.len() as u64,
                None => return,
            };
            if ib > 0 && ib + len > self.win_bytes {
                return;
            }
            let msg = if from_hi {
                self.hi[dst].pop_front()
            } else {
                self.lo[dst].pop_front()
            };
            if let Some(msg) = msg {
                send_msg(&mut self.use_tcp, ctx, dst, &msg);
                self.sent_b[dst] += len;
                self.sent_m[dst] += 1;
                self.recycle(msg);
            }
        }
    }

    fn on_ack(&mut self, ctx: &mut dyn NodeCtx, src: usize, p: &[u8]) {
        let b = rd_u64(p, 8);
        let m = rd_u64(p, 16);
        if b > self.acked_b[src] {
            self.acked_b[src] = b;
        }
        if m > self.acked_m[src] {
            self.acked_m[src] = m;
        }
        self.flush(ctx, src);
    }

    /// Account a processed data message from `src`; return credit when due.
    fn on_data(&mut self, ctx: &mut dyn NodeCtx, src: usize, len: usize) {
        self.recv_b[src] += len as u64;
        self.recv_m[src] += 1;
        if self.recv_b[src] - self.told_b[src] >= self.ack_every_bytes
            || self.recv_m[src] - self.told_m[src] >= ACK_EVERY_MSGS
        {
            self.told_b[src] = self.recv_b[src];
            self.told_m[src] = self.recv_m[src];
            let mut a = [0u8; ACK_LEN];
            a[0] = KIND_ACK;
            a[8..16].copy_from_slice(&self.recv_b[src].to_le_bytes());
            a[16..24].copy_from_slice(&self.recv_m[src].to_le_bytes());
            send_msg(&mut self.use_tcp, ctx, src, &a);
        }
    }
}

// ---------------------------------------------------------------------------
// Worker
// ---------------------------------------------------------------------------

struct EpochState {
    epoch: u64,
    len: usize,
    /// Block length of this epoch (`block_len`) and number of blocks.
    blk: usize,
    nblk: usize,
    /// Blocks per owner (`ceil(nblk / nw)`).
    per: usize,
    /// Owned blocks: global blocks `me * per + b` for `b < own_nb`.
    own_nb: usize,
    /// f64 accumulator for the owned blocks, owned block `b` at
    /// `b * BLOCK..` (may be longer and hold stale data: the first
    /// contribution to a block overwrites it).
    acc: Vec<f64>,
    /// Per accumulator block (`nblocks(acc.len())` entries, carried across
    /// epochs with `acc`): the whole block is known to be zero.
    acc_clean: Vec<bool>,
    /// Touched-index bitmaps (`MW` words per owned block) for `ACC_SPARSE`.
    marks: Vec<u64>,
    /// Sparse nonzeros scattered per owned block while `ACC_SPARSE`.
    sp_nnz: Vec<usize>,
    /// Peer contributions received per owned block (our own is not counted).
    counts: Vec<usize>,
    /// Accumulator state per owned block (`ACC_NONE` / `ACC_SPARSE`).
    acc_state: Vec<u8>,
    /// Copies of the dense peer contribution bodies per owned block, folded
    /// in a single pass once the block is complete.
    stash: Vec<Vec<Vec<u8>>>,
    own_final: usize,
    foreign_nb: usize,
    ag_recv: usize,
    /// Zeroed output holding our own slice; becomes the reduced output.
    result: Option<Vec<f32>>,
    /// All-gather messages that arrived before our own submit.
    pending_ag: Vec<Vec<u8>>,
}

impl EpochState {
    fn new(epoch: u64, me: usize, nw: usize, len: usize, spare: (Vec<f64>, Vec<bool>)) -> Self {
        let blk = block_len(len, nw);
        let nblk = (len + blk - 1) / blk;
        let per = (nblk + nw - 1) / nw;
        let own_nb = per.min(nblk.saturating_sub(me * per));
        let foreign_nb = nblk - own_nb;
        let acc_len = own_nb * BLOCK;
        let (acc, acc_clean) = if spare.0.len() >= acc_len && spare.1.len() == nblocks(spare.0.len())
        {
            spare
        } else {
            (vec![0.0; acc_len], vec![true; own_nb])
        };
        Self {
            epoch,
            len,
            blk,
            nblk,
            per,
            own_nb,
            acc,
            acc_clean,
            marks: vec![0; own_nb * MW],
            sp_nnz: vec![0; own_nb],
            counts: vec![0; own_nb],
            acc_state: vec![ACC_NONE; own_nb],
            stash: (0..own_nb).map(|_| Vec::new()).collect(),
            own_final: 0,
            foreign_nb,
            ag_recv: 0,
            result: None,
            pending_ag: Vec::new(),
        }
    }

    fn is_complete(&self) -> bool {
        self.result.is_some() && self.own_final == self.own_nb && self.ag_recv == self.foreign_nb
    }
}

fn finalize_block(
    st: &mut EpochState,
    b: usize,
    me: usize,
    nw: usize,
    net: &mut Net,
    ctx: &mut dyn NodeCtx,
    cur: Option<&[u8]>,
) {
    let s = b * BLOCK;
    let gs = (me * st.per + b) * st.blk;
    let ge = (gs + st.blk).min(st.len);
    let e = s + (ge - gs);
    let res = match st.result.as_mut() {
        Some(r) => r,
        None => return,
    };
    let state = st.acc_state[b];
    st.acc_state[b] = ACC_NONE;
    st.own_final += 1;
    let stash = std::mem::take(&mut st.stash[b]);
    if nw < 2 {
        return;
    }
    // Fold the stashed dense contributions, the final one (`cur`) and the
    // sparse accumulator into the output (which holds our own contribution).
    if !stash.is_empty() || cur.is_some() {
        let acc = if state == ACC_SPARSE {
            Some(&mut st.acc[s..e])
        } else {
            None
        };
        fold_block(&mut res[gs..ge], &stash, cur, acc);
        if state == ACC_SPARSE {
            st.acc_clean[b] = true;
        }
    } else if state == ACC_SPARSE {
        // Visit only the touched indices, re-zeroing the accumulator as we go
        // so the block is clean for later use.
        let acc = &mut st.acc[s..e];
        let out = &mut res[gs..ge];
        if st.sp_nnz[b] > LIN_THR {
            for (r, a) in out.iter_mut().zip(acc.iter_mut()) {
                *r = (*r as f64 + *a) as f32;
                *a = 0.0;
            }
        } else {
            let mk = &st.marks[b * MW..(b + 1) * MW];
            for (wi, &w0) in mk.iter().enumerate() {
                let mut w = w0;
                while w != 0 {
                    let i = wi * 64 + w.trailing_zeros() as usize;
                    w &= w - 1;
                    out[i] = (out[i] as f64 + acc[i]) as f32;
                    acc[i] = 0.0;
                }
            }
        }
        st.acc_clean[b] = true;
    }
    for v in stash {
        net.give_buf(v);
    }
    let buf = net.take_buf();
    let msg = Rc::new(encode(
        buf,
        KIND_AG,
        st.epoch,
        st.len,
        gs,
        &res[gs..ge],
        net.dense_samples,
    ));
    for k in 1..nw {
        net.enqueue(ctx, (me + k) % nw, Rc::clone(&msg), true);
    }
}

fn apply_rs(
    st: &mut EpochState,
    h: &Hdr,
    body: &[u8],
    me: usize,
    nw: usize,
    net: &mut Net,
    ctx: &mut dyn NodeCtx,
) {
    if h.start % st.blk != 0 {
        return;
    }
    let g = h.start / st.blk;
    if g >= st.nblk || g / st.per != me {
        return;
    }
    let b = g - me * st.per;
    let off = b * BLOCK;
    if h.n != st.blk.min(st.len - h.start) || st.counts[b] + 1 >= nw {
        return;
    }
    // This is the final peer contribution for the block (and our own is
    // already in the output, so the block can be finalized now).
    let fin = st.counts[b] + 2 == nw && st.result.is_some();
    st.counts[b] += 1;
    match h.enc {
        ENC_ZERO => {}
        ENC_DENSE => {
            if fin {
                // Fused straight into the final fold, never copied.
                finalize_block(st, b, me, nw, net, ctx, Some(body));
                return;
            }
            // Stash a copy (into a warm pooled buffer); all dense
            // contributions are summed in one pass at finalization.
            let mut v = net.take_buf();
            v.clear();
            v.extend_from_slice(body);
            st.stash[b].push(v);
        }
        _ => {
            if fin && st.acc_state[b] == ACC_NONE && st.stash[b].is_empty() {
                // A lone sparse contribution scatters straight into the output.
                if let Some(res) = st.result.as_mut() {
                    let own = &mut res[h.start..h.start + h.n];
                    visit_sparse(h, body, |i, v| own[i] = (own[i] as f64 + v as f64) as f32);
                }
            } else {
                if st.acc_state[b] == ACC_NONE && !st.acc_clean[b] {
                    // Sparse contributions scatter into a clean block.
                    let fe = (off + BLOCK).min(st.acc.len());
                    st.acc[off..fe].fill(0.0);
                }
                let acc = &mut st.acc[off..off + h.n];
                let mk = &mut st.marks[b * MW..(b + 1) * MW];
                visit_marked(h, body, acc, mk, &mut st.sp_nnz[b]);
                st.acc_state[b] = ACC_SPARSE;
                st.acc_clean[b] = false;
            }
        }
    }
    if fin {
        finalize_block(st, b, me, nw, net, ctx, None);
    }
}

fn apply_ag(st: &mut EpochState, h: &Hdr, body: &[u8], payload: &[u8], me: usize) {
    // Only whole foreign blocks are accepted.
    if h.start % st.blk != 0
        || (h.start / st.blk) / st.per.max(1) == me
        || h.n != st.blk.min(st.len - h.start)
    {
        return;
    }
    let res = match st.result.as_mut() {
        Some(r) => r,
        None => {
            st.pending_ag.push(payload.to_vec());
            return;
        }
    };
    // Foreign regions of the output start (and stay, until now) all zero.
    let tgt = &mut res[h.start..h.start + h.n];
    match h.enc {
        ENC_DENSE => {
            for (r, c) in tgt.iter_mut().zip(body.chunks_exact(4)) {
                *r = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        ENC_ZERO => {}
        _ => visit_sparse(h, body, |i, v| tgt[i] = v),
    }
    st.ag_recv += 1;
}

struct Worker {
    me: usize,
    nw: usize,
    epochs: BTreeMap<u64, EpochState>,
    done: BTreeSet<u64>,
    net: Net,
    tcp_bufs: HashMap<NodeId, Vec<u8>>,
    /// Accumulator (and its per-block clean flags) recycled from the last
    /// finished epoch (avoids page faults and re-zeroing).
    spare_acc: (Vec<f64>, Vec<bool>),
    /// Length of the last completed epoch (the guess for the next one).
    last_len: usize,
    /// Zeroed, already page-faulted output buffer prepared while idle after
    /// an epoch completes; the next submit of a matching length uses it
    /// instead of faulting a fresh allocation in on its critical path.
    warm: Vec<f32>,
}

impl Worker {
    fn new(me: usize, nw: usize, link_gbps: f64) -> Self {
        Self {
            me,
            nw,
            epochs: BTreeMap::new(),
            done: BTreeSet::new(),
            net: Net::new(nw, link_gbps),
            tcp_bufs: HashMap::new(),
            spare_acc: (Vec::new(), Vec::new()),
            last_len: 0,
            warm: Vec::new(),
        }
    }

    fn ensure_epoch(&mut self, epoch: u64, len: usize) {
        if !self.epochs.contains_key(&epoch) {
            let spare = std::mem::take(&mut self.spare_acc);
            let st = EpochState::new(epoch, self.me, self.nw, len, spare);
            self.epochs.insert(epoch, st);
        }
    }

    fn try_complete(&mut self, epoch: u64, ctx: &mut dyn NodeCtx) {
        let ready = match self.epochs.get(&epoch) {
            Some(st) => st.is_complete(),
            None => false,
        };
        if ready {
            if let Some(mut st) = self.epochs.remove(&epoch) {
                let reduced = st.result.take().unwrap_or_default();
                if st.acc.len() > self.spare_acc.0.len() {
                    self.spare_acc = (
                        std::mem::take(&mut st.acc),
                        std::mem::take(&mut st.acc_clean),
                    );
                }
                self.done.insert(epoch);
                self.last_len = st.len;
                ctx.complete_epoch(epoch, reduced);
                if st.len >= PREFAULT_MIN && self.warm.len() != st.len {
                    ctx.set_timer(TIMER_PREFAULT, 1);
                }
            }
        }
    }

    /// Entry point for every received message (data or credit ack).
    fn recv(&mut self, src: NodeId, payload: &[u8], ctx: &mut dyn NodeCtx) {
        let s = match src {
            NodeId::Worker(j) if j < self.nw => j,
            _ => return,
        };
        if payload.len() == ACK_LEN && payload[0] == KIND_ACK {
            self.net.on_ack(ctx, s, payload);
            return;
        }
        self.handle_msg(payload, ctx);
        self.net.on_data(ctx, s, payload.len());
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
        self.ensure_epoch(h.epoch, h.total);
        let st = match self.epochs.get_mut(&h.epoch) {
            Some(st) => st,
            None => return,
        };
        if st.len != h.total {
            return;
        }
        let body = &payload[HDR..];
        match h.kind {
            KIND_RS => apply_rs(st, &h, body, me, nw, &mut self.net, ctx),
            KIND_AG => apply_ag(st, &h, body, payload, me),
            _ => {}
        }
        self.try_complete(h.epoch, ctx);
    }
}

impl WorkerNode for Worker {
    fn on_submit(&mut self, epoch: u64, tensor: &[f32], ctx: &mut dyn NodeCtx) {
        if self.done.contains(&epoch) {
            return;
        }
        let me = self.me;
        let nw = self.nw;
        let len = tensor.len();
        self.ensure_epoch(epoch, len);
        let warm = std::mem::take(&mut self.warm);
        let (pending, blk, nblk, per) = match self.epochs.get_mut(&epoch) {
            Some(st) => {
                if st.len != len {
                    *st = EpochState::new(epoch, me, nw, len, (Vec::new(), Vec::new()));
                }
                // Zeroed output holding only our own slice (pre-faulted if the
                // length matches the last epoch's, else lazily allocated).
                let mut res = if warm.len() == len {
                    warm
                } else {
                    vec![0.0f32; len]
                };
                let gs = (me * st.per * st.blk).min(len);
                let ge = (gs + st.own_nb * st.blk).min(len);
                res[gs..ge].copy_from_slice(&tensor[gs..ge]);
                st.result = Some(res);
                (std::mem::take(&mut st.pending_ag), st.blk, st.nblk, st.per)
            }
            None => return,
        };

        // Encode every foreign block straight from the input, one owner's
        // range at a time (staggered by `me`, so each owner is fed by a
        // different peer first); each link starts transmitting as soon as its
        // first block is queued and stops at its credit window.
        for k in 1..nw {
            let j = (me + k) % nw;
            for r in 0..per {
                let g = j * per + r;
                if g >= nblk {
                    continue;
                }
                let s = g * blk;
                let e = (s + blk).min(len);
                let buf = self.net.take_buf();
                let ds = self.net.dense_samples;
                let msg = encode(buf, KIND_RS, epoch, len, s, &tensor[s..e], ds);
                self.net.enqueue(ctx, j, Rc::new(msg), false);
            }
        }

        // Finalize owned blocks whose peer contributions all arrived early.
        if let Some(st) = self.epochs.get_mut(&epoch) {
            for b in 0..st.own_nb {
                if st.counts[b] + 1 == nw && st.own_final < st.own_nb {
                    finalize_block(st, b, me, nw, &mut self.net, ctx, None);
                }
            }
        }

        for p in pending {
            self.handle_msg(&p, ctx);
        }
        self.try_complete(epoch, ctx);
    }

    fn on_net_event(&mut self, event: &NetEvent, ctx: &mut dyn NodeCtx) {
        match event {
            NetEvent::RdmaSendRecv { src, payload } => self.recv(*src, payload, ctx),
            NetEvent::TcpRecv { src, data } => {
                let frames = {
                    let buf = self.tcp_bufs.entry(*src).or_default();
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
                };
                for f in frames {
                    self.recv(*src, &f, ctx);
                }
            }
            _ => {}
        }
    }

    fn on_timer(&mut self, timer_id: u64, _ctx: &mut dyn NodeCtx) {
        let len = self.last_len;
        if timer_id != TIMER_PREFAULT || len < PREFAULT_MIN || self.warm.len() == len {
            return;
        }
        // Touch one element per page so the zero pages are faulted in now,
        // off the next epoch's critical path (`black_box` keeps the zero
        // stores from being optimized away on calloc'ed memory).
        let mut v = vec![0.0f32; len];
        let mut i = 0;
        while i < len {
            v[i] = std::hint::black_box(0.0);
            i += PAGE_ELEMS;
        }
        self.warm = v;
    }
}

// ---------------------------------------------------------------------------
// Aggregator (unused: zero metered memory)
// ---------------------------------------------------------------------------

struct IdleAggregator;

impl AggregatorNode for IdleAggregator {
    fn on_net_event(&mut self, _event: &NetEvent, _ctx: &mut dyn NodeCtx) {}

    fn on_timer(&mut self, _timer_id: u64, _ctx: &mut dyn NodeCtx) {}
}
