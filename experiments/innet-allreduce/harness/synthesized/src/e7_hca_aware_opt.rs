//! Writable interior crate for Experiment E7 (`InNetAllReduce`).
//!
//! Design: pipelined peer-to-peer chunked AllReduce over lossless RDMA RC SENDs.
//!
//! * The tensor is cut into fixed chunks of `CHUNK` elements; chunk `k` is owned by
//!   worker `k % N` (interleaved, so clustered sparsity is load-balanced).
//! * Reduce-scatter: at `Submit`, every non-owned chunk is encoded exactly once
//!   (zero / dense / bitmap / u16-index, chosen per chunk) and queued for its owner.
//!   Owned chunks are staged in place in the (zeroed) result buffer; peer contributions
//!   go into small pooled per-chunk `f64` slots that are opened on the first nonzero
//!   contribution and recycled at finalize, so the accumulator working set stays
//!   cache-resident instead of spanning `S / N` of cold memory. Sparse contributions
//!   mark touched 8-element groups so finalize only visits those.
//! * Pipelined all-gather: as soon as an owner holds all `N` contributions for a chunk
//!   it finalizes that chunk alone and broadcasts it, so reduce-scatter and all-gather
//!   overlap at chunk granularity. The broadcast record is encoded once and shared
//!   (`Rc`) by all peer queues.
//! * Dense records carry plain 4-byte f32 (memcpy-like, CPU-cheap). Sparse all-gather
//!   values are already-reduced sums, so they are rounded to 24 bits (relative error
//!   <= 2^-16, far below the 1e-4 tolerance). Reduce-scatter stays full precision.
//! * Encoding is picked from a vectorized bit-test nnz count; per-group masks are only
//!   built for sparse records. Sparse encodings are only used below a link-speed-aware
//!   density threshold (`sparse_threshold_ppk`): on fast links the collective is
//!   host-CPU-bound and per-nonzero coding costs more than memcpy-like dense records. Sparse encoders are branchless and skip all-zero
//!   8-element groups, which are also skipped when folding/finalizing.
//! * Small records are coalesced into ~64 KiB messages; credit-based flow control
//!   (cumulative byte/message acks) keeps in-flight data below the RX ring depth and
//!   NIC ingress headroom.
//! * Epoch state is keyed by epoch id; early records for a future epoch create its
//!   state, finished epochs are tombstoned, so epochs never mix.
//!
//! Aggregators are unused (zero heap, zero MRs), trivially within the 4 MiB budget.

use std::collections::{BTreeMap, BTreeSet};

use perimeter::{
    AggregatorNode, ClusterConfig, InNetAllReduceInterior, NetEvent, NodeCtx, NodeId, WorkerNode,
};

const MSG_DATA: u8 = 1;
const MSG_ACK: u8 = 2;
const ACK_LEN: usize = 24;

const PHASE_RS: u8 = 0;
const PHASE_AG: u8 = 1;

const ENC_ZERO: u8 = 0;
const ENC_DENSE: u8 = 1;
const ENC_BITMAP: u8 = 2;
const ENC_INDEX: u8 = 3;

/// Record header: type, phase, enc, pad, epoch u64, total_len u64, chunk u32, payload_len u32.
const HDR: usize = 28;
/// Elements per chunk (must stay <= 65536 for u16 indices).
const CHUNK: usize = 16384;
/// Consecutive records are sent as one message of at most this many bytes
/// (two full dense records; a single record is always sent whole).
const MSG_MAX: usize = 2 * (HDR + 4 * CHUNK);
/// Partially-sent stream prefixes are only memmoved away beyond this size.
const COMPACT_BYTES: usize = 32 * 1024 * 1024;
/// During submit, flush queued records every this many encoded bytes.
const SUBMIT_PUMP_BYTES: usize = 256 * 1024;
/// Max unacked messages per destination QP (below TX_DEPTH=64, RX_DEPTH=128).
const MAX_INFLIGHT_MSGS: u64 = 48;
/// Total in-flight bytes allowed toward one receiver (below ~4 MiB ingress headroom).
const INGRESS_BUDGET: u64 = 3 * 1024 * 1024;
const MIN_WINDOW: u64 = 256 * 1024;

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
        "p2p_pipelined_chunk_rs_ag"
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
// Helpers
// ---------------------------------------------------------------------------

fn n_chunks(len: usize) -> usize {
    (len + CHUNK - 1) / CHUNK
}

fn chunk_range(len: usize, k: usize) -> (usize, usize) {
    let s = k * CHUNK;
    (s, (s + CHUNK).min(len))
}

fn owned_count(nchunks: usize, n: usize, me: usize) -> usize {
    if nchunks > me {
        (nchunks - me + n - 1) / n
    } else {
        0
    }
}

fn rd_u32(p: &[u8], k: usize) -> u32 {
    u32::from_le_bytes([p[k], p[k + 1], p[k + 2], p[k + 3]])
}

fn rd_u64(p: &[u8], k: usize) -> u64 {
    u64::from_le_bytes([
        p[k],
        p[k + 1],
        p[k + 2],
        p[k + 3],
        p[k + 4],
        p[k + 5],
        p[k + 6],
        p[k + 7],
    ])
}

/// Round an f32 to its top 24 bits (sign, exponent, 15 mantissa bits), nearest.
fn round24(v: f32) -> f32 {
    f32::from_bits(v.to_bits().wrapping_add(0x80) & 0xffff_ff00)
}

/// Write a value at `pos` as a full 4-byte word (only the first `vb` bytes are
/// meaningful; the caller guarantees >= 4 bytes of room so writes stay branchless).
fn put_val_at(buf: &mut [u8], pos: usize, v: f32, vb: usize) {
    let w = if vb == 4 {
        v.to_bits()
    } else {
        round24(v).to_bits() >> 8
    };
    buf[pos..pos + 4].copy_from_slice(&w.to_le_bytes());
}

/// Whether a value is nonzero (`-0.0` counts as zero), via its bits so loops vectorize.
fn nz(v: f32) -> bool {
    (v.to_bits() << 1) != 0
}

/// Nonzero mask of a group of up to 8 values.
fn group_mask(grp: &[f32]) -> u8 {
    let mut m = 0u8;
    for (j, v) in grp.iter().enumerate() {
        m |= (nz(*v) as u8) << j;
    }
    m
}

/// Number of nonzero values (branchless, vectorizable reduction).
fn count_nnz(data: &[f32]) -> usize {
    let mut n = 0u32;
    for v in data {
        n += nz(*v) as u32;
    }
    n as usize
}

/// Per-8-element-group nonzero masks of `data` into `masks[..ceil(len / 8)]`.
fn fill_masks(data: &[f32], masks: &mut [u8]) {
    let mut groups = data.chunks_exact(8);
    let mut g = 0usize;
    for grp in &mut groups {
        let mut m = 0u8;
        for j in 0..8 {
            m |= (nz(grp[j]) as u8) << j;
        }
        masks[g] = m;
        g += 1;
    }
    let rem = groups.remainder();
    if !rem.is_empty() {
        masks[g] = group_mask(rem);
    }
}

fn get_val(p: &[u8], k: usize, vb: usize) -> f32 {
    if vb == 4 {
        f32::from_le_bytes([p[k], p[k + 1], p[k + 2], p[k + 3]])
    } else {
        f32::from_le_bytes([0, p[k], p[k + 1], p[k + 2]])
    }
}

/// Bytes per sparse value on the wire: full precision for partial sums, 24-bit for
/// final sums. Dense records always carry plain 4-byte f32 (cheap memcpy-like path).
fn value_bytes(phase: u8) -> usize {
    if phase == PHASE_AG {
        3
    } else {
        4
    }
}

/// Max chunk density (nonzeros per 1024 elements) for which a sparse encoding pays off.
///
/// Sparse encode/decode costs several ns of host CPU per nonzero, while the dense path
/// is memcpy-like (~1 ns per element including transfer copies). On fast links the
/// collective is CPU-bound, so sparse only wins for quite sparse chunks; on slow links
/// wire time dominates and sparse wins up to much higher densities. Per element:
/// dense ~= cpu_d + 4*beta, sparse ~= cpu_b + beta/8 + rho*(cpu_nz + 4*beta),
/// with beta the (critical-path + objective) cost of one wire byte in ns.
fn sparse_threshold_ppk(gbps: f64, n: usize) -> usize {
    let g = if gbps.is_finite() && gbps > 0.0 { gbps } else { 100.0 };
    let beta = 16.0 / g + 4.3 / (n.max(1) as f64 * g);
    let rho = (0.5 + 3.875 * beta) / (8.0 + 4.0 * beta);
    (rho.clamp(0.05, 0.9) * 1024.0) as usize
}

/// Append one chunk to `buf` as a self-describing record with the cheapest encoding.
fn encode_into(
    buf: &mut Vec<u8>,
    epoch: u64,
    phase: u8,
    total_len: usize,
    chunk: usize,
    data: &[f32],
    sparse_ppk: usize,
) {
    let vb = value_bytes(phase);
    let c = data.len();
    let bm = (c + 7) / 8;
    // Cheap vectorized nnz count picks the encoding; per-group masks are only built
    // (over the now cache-hot chunk) for the sparse encoders.
    let nnz = count_nnz(data);
    let dense = 4 * c;
    let bitmap = bm + vb * nnz;
    let index = (2 + vb) * nnz;
    let too_dense = nnz * 1024 > c * sparse_ppk;
    let (enc, size) = if nnz == 0 {
        (ENC_ZERO, 0)
    } else if too_dense || (dense <= bitmap && dense <= index) {
        (ENC_DENSE, dense)
    } else if bitmap <= index {
        (ENC_BITMAP, bitmap)
    } else {
        (ENC_INDEX, index)
    };

    buf.reserve(HDR + size + 8);
    buf.push(MSG_DATA);
    buf.push(phase);
    buf.push(enc);
    buf.push(0);
    buf.extend_from_slice(&epoch.to_le_bytes());
    buf.extend_from_slice(&(total_len as u64).to_le_bytes());
    buf.extend_from_slice(&(chunk as u32).to_le_bytes());
    buf.extend_from_slice(&(size as u32).to_le_bytes());

    let base = buf.len();
    let mut masks = [0u8; CHUNK / 8];
    if enc == ENC_BITMAP || enc == ENC_INDEX {
        fill_masks(data, &mut masks);
    }
    match enc {
        ENC_DENSE => {
            buf.resize(base + size, 0);
            for (o, v) in buf[base..].chunks_exact_mut(4).zip(data) {
                o.copy_from_slice(&v.to_le_bytes());
            }
        }
        ENC_BITMAP => {
            // Branchless value writes into a slack-padded buffer; all-zero groups skipped.
            buf.extend_from_slice(&masks[..bm]);
            buf.resize(base + size + 4, 0);
            let mut pos = base + bm;
            for (g, m) in masks[..bm].iter().enumerate() {
                if *m == 0 {
                    continue;
                }
                let grp = &data[g * 8..(g * 8 + 8).min(c)];
                for v in grp {
                    put_val_at(buf, pos, *v, vb);
                    pos += (nz(*v) as usize) * vb;
                }
            }
            buf.truncate(base + size);
        }
        ENC_INDEX => {
            buf.resize(base + size + 6, 0);
            let st = 2 + vb;
            let mut pos = base;
            for (g, m) in masks[..bm].iter().enumerate() {
                let mut b = *m;
                while b != 0 {
                    let i = g * 8 + b.trailing_zeros() as usize;
                    b &= b - 1;
                    buf[pos..pos + 2].copy_from_slice(&(i as u16).to_le_bytes());
                    put_val_at(buf, pos + 2, data[i], vb);
                    pos += st;
                }
            }
            buf.truncate(base + size);
        }
        _ => {}
    }
}

/// Visit `(local_index, value)` for each nonzero of a bitmap / index payload.
fn for_each_sparse<F: FnMut(usize, f32)>(enc: u8, c: usize, vb: usize, p: &[u8], mut f: F) {
    match enc {
        ENC_BITMAP => {
            let bm = (c + 7) / 8;
            if p.len() < bm {
                return;
            }
            let mut vi = bm;
            for g in 0..bm {
                let mut byte = p[g];
                while byte != 0 {
                    let j = byte.trailing_zeros() as usize;
                    byte &= byte - 1;
                    let i = g * 8 + j;
                    if i >= c || vi + vb > p.len() {
                        return;
                    }
                    f(i, get_val(p, vi, vb));
                    vi += vb;
                }
            }
        }
        ENC_INDEX => {
            for e in p.chunks_exact(2 + vb) {
                let i = u16::from_le_bytes([e[0], e[1]]) as usize;
                if i < c {
                    f(i, get_val(e, 2, vb));
                }
            }
        }
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// Worker
// ---------------------------------------------------------------------------

/// Append-only outgoing record stream, read by one or more per-peer cursors
/// (cursor = index of the next unsent record). Records are encoded in place and
/// consecutive records are sent straight from `buf` as one message, so there are no
/// per-record allocations or coalescing copies; the buffer keeps its capacity across
/// epochs so its pages stay resident.
struct Stream {
    buf: Vec<u8>,
    /// Exclusive end offset of each record in `buf`.
    ends: Vec<usize>,
}

impl Stream {
    fn new() -> Self {
        Stream {
            buf: Vec::new(),
            ends: Vec::new(),
        }
    }

    fn push_record(
        &mut self,
        epoch: u64,
        phase: u8,
        total_len: usize,
        chunk: usize,
        data: &[f32],
        sparse_ppk: usize,
    ) {
        encode_into(&mut self.buf, epoch, phase, total_len, chunk, data, sparse_ppk);
        self.ends.push(self.buf.len());
    }

    fn start_of(&self, idx: usize) -> usize {
        if idx == 0 {
            0
        } else {
            self.ends[idx - 1]
        }
    }

    /// Byte range `[s, e)` of the next message for a cursor at record `idx`
    /// (at least one record, then as many as fit in `MSG_MAX`), and the new cursor.
    fn next_msg(&self, idx: usize) -> (usize, usize, usize) {
        let s = self.start_of(idx);
        let mut j = idx + 1;
        while j < self.ends.len() && self.ends[j] - s <= MSG_MAX {
            j += 1;
        }
        (s, self.ends[j - 1], j)
    }

    /// Drop the first `m` records (every cursor is past them).
    fn discard(&mut self, m: usize) {
        if m == 0 {
            return;
        }
        if m >= self.ends.len() {
            self.buf.clear();
            self.ends.clear();
            return;
        }
        let cut = self.ends[m - 1];
        self.buf.drain(..cut);
        self.ends.drain(..m);
        for e in self.ends.iter_mut() {
            *e -= cut;
        }
    }

    /// Whether the first `m` records should be dropped now.
    fn should_compact(&self, m: usize) -> bool {
        m > 0 && (m >= self.ends.len() || self.start_of(m) >= COMPACT_BYTES)
    }
}

/// `f64` accumulator for the peer contributions of one open owned chunk.
/// Pooled slots are all-zero with no touched bits.
struct Slot {
    acc: Vec<f64>,
    /// One bit per 8-element group touched by a sparse contribution.
    touched: Vec<u64>,
    /// A dense contribution arrived: finalize the whole chunk.
    dense: bool,
}

impl Slot {
    fn new() -> Self {
        Slot {
            acc: vec![0.0; CHUNK],
            touched: vec![0; CHUNK / 8 / 64],
            dense: false,
        }
    }
}

struct Epoch {
    len: usize,
    nchunks: usize,
    owned: usize,
    submitted: bool,
    /// Open peer-contribution slot per owned chunk (owned chunk `k` at `k / N`).
    slots: Vec<Option<Slot>>,
    /// Remote contributions received per owned chunk (`u32::MAX` once finalized).
    got: Vec<u32>,
    owned_done: usize,
    /// Remote (all-gather) chunks received.
    ag_got: usize,
    /// Final result; owned chunks hold this worker's own contribution until finalized.
    result: Vec<f32>,
}

impl Epoch {
    fn new(len: usize, n: usize, me: usize) -> Self {
        let nchunks = n_chunks(len);
        let owned = owned_count(nchunks, n, me);
        Epoch {
            len,
            nchunks,
            owned,
            submitted: false,
            slots: (0..owned).map(|_| None).collect(),
            got: vec![0; owned],
            owned_done: 0,
            ag_got: 0,
            result: vec![0.0; len],
        }
    }
}

struct Worker {
    me: usize,
    n: usize,
    /// Max density (per 1024) at which chunks are sparse-encoded.
    sparse_ppk: usize,
    window_bytes: u64,
    ack_bytes_thresh: u64,
    ack_msgs_thresh: u64,
    epochs: BTreeMap<u64, Epoch>,
    done: BTreeSet<u64>,
    slot_pool: Vec<Slot>,
    /// Shared all-gather broadcast stream with one cursor per peer.
    ag: Stream,
    ag_idx: Vec<usize>,
    /// Per-owner reduce-scatter streams with their cursors.
    rs: Vec<Stream>,
    rs_idx: Vec<usize>,
    sent_bytes: Vec<u64>,
    sent_msgs: Vec<u64>,
    acked_bytes: Vec<u64>,
    acked_msgs: Vec<u64>,
    recv_bytes: Vec<u64>,
    recv_msgs: Vec<u64>,
    recv_acked_bytes: Vec<u64>,
    recv_acked_msgs: Vec<u64>,
    rr: usize,
}

impl Worker {
    fn new(me: usize, n: usize, gbps: f64) -> Self {
        let peers = (n.max(2) - 1) as u64;
        let window_bytes = (INGRESS_BUDGET / peers).max(MIN_WINDOW);
        Worker {
            me,
            n,
            sparse_ppk: sparse_threshold_ppk(gbps, n),
            window_bytes,
            ack_bytes_thresh: window_bytes / 4,
            ack_msgs_thresh: MAX_INFLIGHT_MSGS / 4,
            epochs: BTreeMap::new(),
            done: BTreeSet::new(),
            slot_pool: Vec::new(),
            ag: Stream::new(),
            ag_idx: vec![0; n],
            rs: (0..n).map(|_| Stream::new()).collect(),
            rs_idx: vec![0; n],
            sent_bytes: vec![0; n],
            sent_msgs: vec![0; n],
            acked_bytes: vec![0; n],
            acked_msgs: vec![0; n],
            recv_bytes: vec![0; n],
            recv_msgs: vec![0; n],
            recv_acked_bytes: vec![0; n],
            recv_acked_msgs: vec![0; n],
            rr: 0,
        }
    }

    /// Send at most one message to peer `d` (all-gather first) if its window allows.
    fn send_one(&mut self, d: usize, ctx: &mut dyn NodeCtx) -> bool {
        let in_flight = self.sent_bytes[d] - self.acked_bytes[d];
        if self.sent_msgs[d] - self.acked_msgs[d] >= MAX_INFLIGHT_MSGS {
            return false;
        }
        let use_ag = self.ag_idx[d] < self.ag.ends.len();
        if !use_ag && self.rs_idx[d] >= self.rs[d].ends.len() {
            return false;
        }
        let st = if use_ag { &self.ag } else { &self.rs[d] };
        let cur = if use_ag { self.ag_idx[d] } else { self.rs_idx[d] };
        let (s, e, j) = st.next_msg(cur);
        let len = (e - s) as u64;
        if in_flight > 0 && in_flight + len > self.window_bytes {
            return false;
        }
        let _ = ctx.rdma_send(NodeId::Worker(d), &st.buf[s..e], 0);
        if use_ag {
            self.ag_idx[d] = j;
        } else {
            self.rs_idx[d] = j;
        }
        self.sent_bytes[d] += len;
        self.sent_msgs[d] += 1;
        true
    }

    /// Release fully-sent stream prefixes (keeping buffer capacity).
    fn compact(&mut self) {
        for d in 0..self.n {
            let i = self.rs_idx[d];
            if self.rs[d].should_compact(i) {
                self.rs[d].discard(i);
                self.rs_idx[d] = 0;
            }
        }
        let mut m = usize::MAX;
        for d in 0..self.n {
            if d != self.me {
                m = m.min(self.ag_idx[d]);
            }
        }
        if m != usize::MAX && self.ag.should_compact(m) {
            self.ag.discard(m);
            for d in 0..self.n {
                if d != self.me {
                    self.ag_idx[d] -= m;
                }
            }
        }
    }

    fn pump(&mut self, ctx: &mut dyn NodeCtx) {
        if self.n <= 1 {
            return;
        }
        loop {
            let mut progressed = false;
            for k in 0..self.n {
                let d = (self.rr + k) % self.n;
                if d != self.me && self.send_one(d, ctx) {
                    progressed = true;
                }
            }
            self.rr = (self.rr + 1) % self.n;
            if !progressed {
                break;
            }
        }
        self.compact();
    }

    /// Finalize owned chunk `k` if all contributions are in, and queue its broadcast.
    fn try_finalize(&mut self, epoch: u64, k: usize) {
        let n = self.n;
        let ppk = self.sparse_ppk;
        {
            let ep = match self.epochs.get_mut(&epoch) {
                Some(e) => e,
                None => return,
            };
            let j = k / n;
            if !ep.submitted || ep.got[j] as usize != n - 1 {
                return;
            }
            ep.got[j] = u32::MAX;
            let (s, t) = chunk_range(ep.len, k);
            let c = t - s;
            // `result[s..t]` already holds this worker's own contribution; add the peer
            // sum (single f64 rounding) and re-zero consumed slot entries for pooling.
            if let Some(mut slot) = ep.slots[j].take() {
                let res = &mut ep.result[s..t];
                if slot.dense {
                    for (r, a) in res.iter_mut().zip(slot.acc[..c].iter_mut()) {
                        *r = (*a + *r as f64) as f32;
                        *a = 0.0;
                    }
                } else {
                    for (w, word) in slot.touched.iter().enumerate() {
                        let mut b = *word;
                        while b != 0 {
                            let lo = (w * 64 + b.trailing_zeros() as usize) * 8;
                            b &= b - 1;
                            let hi = (lo + 8).min(c);
                            for (r, a) in res[lo..hi].iter_mut().zip(slot.acc[lo..hi].iter_mut()) {
                                *r = (*a + *r as f64) as f32;
                                *a = 0.0;
                            }
                        }
                    }
                }
                for w in slot.touched.iter_mut() {
                    *w = 0;
                }
                slot.dense = false;
                self.slot_pool.push(slot);
            }
            ep.owned_done += 1;
            if n > 1 {
                self.ag
                    .push_record(epoch, PHASE_AG, ep.len, k, &ep.result[s..t], ppk);
            }
        }
    }

    fn check_complete(&mut self, epoch: u64, ctx: &mut dyn NodeCtx) {
        let finished = match self.epochs.get(&epoch) {
            Some(ep) => {
                ep.submitted && ep.owned_done == ep.owned && ep.ag_got == ep.nchunks - ep.owned
            }
            None => false,
        };
        if finished {
            if let Some(ep) = self.epochs.remove(&epoch) {
                self.done.insert(epoch);
                ctx.complete_epoch(epoch, ep.result);
            }
        }
    }

    fn handle_record(&mut self, phase: u8, enc: u8, epoch: u64, total: usize, k: usize, body: &[u8]) {
        if self.done.contains(&epoch) {
            return;
        }
        let n = self.n;
        let me = self.me;
        let pool = &mut self.slot_pool;
        let ep = self
            .epochs
            .entry(epoch)
            .or_insert_with(|| Epoch::new(total, n, me));
        if ep.len != total || k >= ep.nchunks {
            return;
        }
        let (s, t) = chunk_range(ep.len, k);
        let c = t - s;
        match phase {
            PHASE_RS => {
                if k % n != me {
                    return;
                }
                let j = k / n;
                if ep.got[j] as usize >= n - 1 {
                    return;
                }
                if enc == ENC_DENSE || enc == ENC_BITMAP || enc == ENC_INDEX {
                    let slot = ep.slots[j].get_or_insert_with(|| pool.pop().unwrap_or_else(Slot::new));
                    if enc == ENC_DENSE {
                        slot.dense = true;
                        for (a, b) in slot.acc[..c].iter_mut().zip(body.chunks_exact(4)) {
                            *a += f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64;
                        }
                    } else {
                        let Slot { acc, touched, .. } = slot;
                        for_each_sparse(enc, c, 4, body, |i, v| {
                            acc[i] += v as f64;
                            touched[i >> 9] |= 1u64 << ((i >> 3) & 63);
                        });
                    }
                }
                ep.got[j] += 1;
                self.try_finalize(epoch, k);
            }
            PHASE_AG => {
                if k % n == me {
                    return;
                }
                let res = &mut ep.result[s..t];
                if enc == ENC_DENSE {
                    for (r, b) in res.iter_mut().zip(body.chunks_exact(4)) {
                        *r = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                    }
                } else {
                    for_each_sparse(enc, c, 3, body, |i, v| res[i] = v);
                }
                ep.ag_got += 1;
            }
            _ => {}
        }
    }

    fn handle_msg(&mut self, payload: &[u8], ctx: &mut dyn NodeCtx) {
        let mut off = 0usize;
        while off + HDR <= payload.len() {
            let h = &payload[off..];
            if h[0] != MSG_DATA {
                break;
            }
            let phase = h[1];
            let enc = h[2];
            let epoch = rd_u64(h, 4);
            let total = rd_u64(h, 12) as usize;
            let k = rd_u32(h, 20) as usize;
            let plen = rd_u32(h, 24) as usize;
            let end = off + HDR + plen;
            if end > payload.len() {
                break;
            }
            self.handle_record(phase, enc, epoch, total, k, &payload[off + HDR..end]);
            self.check_complete(epoch, ctx);
            off = end;
        }
        self.pump(ctx);
    }

    fn send_ack(&mut self, s: usize, ctx: &mut dyn NodeCtx) {
        let mut a = [0u8; ACK_LEN];
        a[0] = MSG_ACK;
        a[8..16].copy_from_slice(&self.recv_bytes[s].to_le_bytes());
        a[16..24].copy_from_slice(&self.recv_msgs[s].to_le_bytes());
        let _ = ctx.rdma_send(NodeId::Worker(s), &a, 0);
        self.recv_acked_bytes[s] = self.recv_bytes[s];
        self.recv_acked_msgs[s] = self.recv_msgs[s];
    }
}

impl WorkerNode for Worker {
    fn on_submit(&mut self, epoch: u64, tensor: &[f32], ctx: &mut dyn NodeCtx) {
        if self.done.contains(&epoch) {
            return;
        }
        let n = self.n;
        let me = self.me;
        let (len, nchunks, owned) = {
            let ep = self
                .epochs
                .entry(epoch)
                .or_insert_with(|| Epoch::new(tensor.len(), n, me));
            if ep.len != tensor.len() || ep.submitted {
                return;
            }
            ep.submitted = true;
            (ep.len, ep.nchunks, ep.owned)
        };
        // Reserve worst-case (dense) stream space up front; untouched capacity is free.
        let slot = HDR + 8 + 4 * CHUNK;
        if n > 1 {
            self.ag.buf.reserve(owned * slot);
            for o in 0..n {
                if o != me {
                    self.rs[o].buf.reserve(owned_count(nchunks, n, o) * slot);
                }
            }
        }
        let ppk = self.sparse_ppk;
        let mut since = 0usize;
        for k in 0..nchunks {
            let (s, t) = chunk_range(len, k);
            let o = k % n;
            if o == me {
                if let Some(ep) = self.epochs.get_mut(&epoch) {
                    // Stage the own contribution in the result (unfinalized owned chunks
                    // are never written elsewhere) with a plain memcpy.
                    ep.result[s..t].copy_from_slice(&tensor[s..t]);
                }
                self.try_finalize(epoch, k);
            } else {
                let before = self.rs[o].buf.len();
                self.rs[o].push_record(epoch, PHASE_RS, len, k, &tensor[s..t], ppk);
                since += self.rs[o].buf.len() - before;
                if since >= SUBMIT_PUMP_BYTES {
                    since = 0;
                    self.pump(ctx);
                }
            }
        }
        self.check_complete(epoch, ctx);
        self.pump(ctx);
    }

    fn on_net_event(&mut self, event: &NetEvent, ctx: &mut dyn NodeCtx) {
        if let NetEvent::RdmaSendRecv { src, payload } = event {
            let s = match src {
                NodeId::Worker(s) if *s < self.n && *s != self.me => *s,
                _ => return,
            };
            if payload.is_empty() {
                return;
            }
            match payload[0] {
                MSG_ACK => {
                    if payload.len() >= ACK_LEN {
                        let b = rd_u64(payload, 8);
                        let m = rd_u64(payload, 16);
                        if b > self.acked_bytes[s] && b <= self.sent_bytes[s] {
                            self.acked_bytes[s] = b;
                        }
                        if m > self.acked_msgs[s] && m <= self.sent_msgs[s] {
                            self.acked_msgs[s] = m;
                        }
                        self.pump(ctx);
                    }
                }
                MSG_DATA => {
                    self.recv_bytes[s] += payload.len() as u64;
                    self.recv_msgs[s] += 1;
                    if self.recv_bytes[s] - self.recv_acked_bytes[s] >= self.ack_bytes_thresh
                        || self.recv_msgs[s] - self.recv_acked_msgs[s] >= self.ack_msgs_thresh
                    {
                        self.send_ack(s, ctx);
                    }
                    self.handle_msg(payload, ctx);
                }
                _ => {}
            }
        }
    }

    fn on_timer(&mut self, _timer_id: u64, _ctx: &mut dyn NodeCtx) {}
}

// ---------------------------------------------------------------------------
// Aggregator (unused: zero heap, zero MRs)
// ---------------------------------------------------------------------------

struct IdleAggregator;

impl AggregatorNode for IdleAggregator {
    fn on_net_event(&mut self, _event: &NetEvent, _ctx: &mut dyn NodeCtx) {}

    fn on_timer(&mut self, _timer_id: u64, _ctx: &mut dyn NodeCtx) {}
}
