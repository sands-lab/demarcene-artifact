//! Writable interior crate for Experiment E7 (`InNetAllReduce`).
//!
//! Design: direct worker-to-worker reduce-scatter + all-gather over lossless,
//! FIFO RDMA RC two-sided SENDs (with a length-framed TCP fallback), using
//! per-block adaptive encoding (zero / dense / bitmap / COO) and batching of
//! many small sparse blocks into one message. The encoding is picked by an
//! estimated CPU-plus-wire cost scaled by link speed: on fast links the run is
//! CPU-bound, so medium-density blocks go dense rather than through the
//! per-element bitmap paths; slow links still favour compact encodings.
//!
//! The tensor is cut into blocks (at most `BLOCK` elements, smaller for short
//! tensors so every worker still gets a share) and block `g` is owned by
//! worker `g % N`. Block-cyclic ownership keeps the reduce / all-gather work
//! balanced even when nonzeros are clustered in one region of the tensor. On
//! submit, a worker makes one sequential pass over the input tensor (no
//! tensor copy), encoding each block for its owner. Owners accumulate in
//! f64 and, as soon as a block has all N contributions, broadcast the reduced
//! block to every other worker. The output tensor starts as lazily-zeroed
//! memory, so sparse/zero blocks cost (almost) nothing to materialize.
//!
//! The run is CPU-bound, so the hot paths avoid data-dependent branches:
//! bitmap values are compacted / scattered branchlessly, and only very sparse
//! blocks walk set bits. Owners keep a per-block union bitmap of nonzero
//! positions, so sparse reduced blocks are finalized without scanning the
//! whole block.
//!
//! Memory traffic dominates, so owners do not keep a slice-sized f64
//! accumulator in DRAM. Instead each owned block borrows a block-sized
//! accumulator slot from a small LIFO pool only while it is being reduced
//! (so it stays cache-hot). The owner's own contribution is kept encoded and
//! folded in lazily, once all peer contributions for that block are in.
//! Slots are all-zero at rest (finalize re-zeroes what it consumed).
//!
//! Flow control: every (src, dst) pair has a receiver-acknowledged window in
//! bytes and messages, sized so the sum over all senders fits in the receiver
//! NIC ingress headroom and the per-QP TX/RX rings. Acks are cumulative and
//! sent only after the receiver's CPU has processed the data, so a busy
//! receiver is never overrun (no RNR NAK backoff).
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
/// Bitmap words per block.
const WPB: usize = BLOCK / 64;
/// Message header size in bytes.
const MH: usize = 24;
/// Record header size in bytes.
const RH: usize = 24;

const KIND_RS: u8 = 1;
const KIND_AG: u8 = 2;
const KIND_ACK: u8 = 3;
const ACK_LEN: usize = 24;

const ENC_ZERO: u8 = 0;
const ENC_DENSE: u8 = 1;
const ENC_BITMAP: u8 = 2;
const ENC_COO: u8 = 3;

/// Receiver NIC ingress headroom shared by all senders.
const INGRESS_BYTES: usize = 4 << 20;
/// Flush a batch once it reaches this many bytes.
const BATCH_TARGET: usize = 64 * 1024;
/// Max unacknowledged data messages per (src, dst) pair (TX depth 64).
const MAX_INFLIGHT_MSGS: u64 = 32;
/// Receiver acks after this many processed messages from a source.
const ACK_EVERY_MSGS: u64 = 8;
/// Max spare message buffers kept for reuse.
const SPARE_MAX: usize = 16;
/// Larger message buffers are not kept.
const SPARE_CAP_MAX: usize = 2 << 20;
/// Max pooled own-contribution buffers kept for reuse across epochs.
const POOL_MAX: usize = 2;
/// Owned block has no accumulator slot.
const NO_SLOT: u32 = u32::MAX;
/// Own contribution for a block is not (or no longer) pending.
const NO_OWN: usize = usize::MAX;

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
        "direct_rs_ag_sparse_rdma_fc"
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

/// Block length for a tensor of `len` elements over `nw` workers: `BLOCK`,
/// or about len / nw (rounded up to 16) for short tensors.
fn block_len(len: usize, nw: usize) -> usize {
    (((len + nw - 1) / nw + 15) & !15).clamp(16, BLOCK)
}

// ---------------------------------------------------------------------------
// Wire format
// ---------------------------------------------------------------------------
//
// Message: 0: kind u8 | 1..4: pad | 4..12: epoch u64 | 12..20: total len u64
//          20..24: record count u32, followed by the records.
// Record:  0..8: start u64 | 8..12: n u32 | 12..16: nnz u32 | 16..20: pad
//          20: enc u8 | 21..24: pad, followed by the encoded body.
// Bodies:  dense: n f32 | bitmap: (n+7)/8 bitmap bytes, nnz f32
//          coo: nnz u16 indices, then nnz f32 values
// Ack:     0: KIND_ACK | 8..16: processed bytes u64 | 16..24: processed msgs u64

struct Rec {
    enc: u8,
    n: usize,
    nnz: usize,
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

/// Wire cost weight in CPU-cost units per byte for a link of `gbps`: slow
/// links make bytes expensive, fast links make CPU work dominate.
fn cost_per_byte(gbps: f64) -> f64 {
    let g = if gbps.is_finite() && gbps > 0.0 { gbps } else { 100.0 };
    16.0 / g + 0.05
}

/// Pick the cheapest encoding for `n` elements with `nnz` nonzeros, weighing
/// the estimated end-to-end CPU cost (encode + decode, per element / per
/// nonzero) against wire bytes weighted by `cpb`: returns (encoding, body bytes).
fn choose(n: usize, nnz: usize, cpb: f64) -> (u8, usize) {
    if nnz == 0 {
        return (ENC_ZERO, 0);
    }
    let dense_b = 4 * n;
    let bitmap_b = (n + 7) / 8 + 4 * nnz;
    let coo_b = 6 * nnz;
    let (nf, zf) = (n as f64, nnz as f64);
    let dense = 1.2 * nf + cpb * dense_b as f64;
    let bitmap = 3.5 * nf + cpb * bitmap_b as f64;
    let coo = 0.2 * nf + 12.0 * zf + cpb * coo_b as f64;
    if coo <= bitmap && coo <= dense {
        (ENC_COO, coo_b)
    } else if bitmap < dense {
        (ENC_BITMAP, bitmap_b)
    } else {
        (ENC_DENSE, dense_b)
    }
}

/// Collect the nonzero positions / values of `data` (len <= `idx.len()`,
/// `val.len()`) into the fronts of `idx` / `val`; returns their count.
/// Branchless within 16-element chunks; all-zero chunks are skipped.
fn compact(data: &[f32], idx: &mut [u16], val: &mut [f32]) -> usize {
    let mut k = 0usize;
    let mut base = 0usize;
    for c in data.chunks(16) {
        let any = c.iter().fold(0u32, |a, &x| a | (x.to_bits() << 1));
        if any != 0 {
            for (t, &x) in c.iter().enumerate() {
                idx[k] = (base + t) as u16;
                val[k] = x;
                k += (x != 0.0) as usize;
            }
        }
        base += c.len();
    }
    k
}

/// Dense body of `data`, counting its nonzeros in the same pass.
fn put_dense_count(out: &mut Vec<u8>, data: &[f32]) -> usize {
    let base = out.len();
    out.resize(base + 4 * data.len(), 0);
    let mut nz = 0usize;
    for (d, &x) in out[base..].chunks_exact_mut(4).zip(data) {
        d.copy_from_slice(&x.to_le_bytes());
        nz += (x != 0.0) as usize;
    }
    nz
}

/// Build the nonzero bitmap of `data` (one u64 per 64 elements); returns nnz.
fn scan_bits(data: &[f32], words: &mut Vec<u64>) -> usize {
    words.clear();
    let mut nnz = 0usize;
    for c in data.chunks(64) {
        let mut w = 0u64;
        for (t, &x) in c.iter().enumerate() {
            w |= ((x != 0.0) as u64) << t;
        }
        nnz += w.count_ones() as usize;
        words.push(w);
    }
    nnz
}

/// Read a wire bitmap of `n` bits into words (bits past `n` are cleared).
fn read_words(bits: &[u8], n: usize, words: &mut Vec<u64>) {
    words.clear();
    for c in bits.chunks(8) {
        let mut b = [0u8; 8];
        b[..c.len()].copy_from_slice(c);
        words.push(u64::from_le_bytes(b));
    }
    if n % 64 != 0 {
        if let Some(w) = words.last_mut() {
            *w &= (1u64 << (n % 64)) - 1;
        }
    }
}

fn put_dense(out: &mut Vec<u8>, data: &[f32]) {
    let base = out.len();
    out.resize(base + 4 * data.len(), 0);
    for (d, &x) in out[base..].chunks_exact_mut(4).zip(data) {
        d.copy_from_slice(&x.to_le_bytes());
    }
}

/// Bitmap body: `words` must hold exactly `nnz` set bits, all below `data.len()`.
fn put_bitmap(out: &mut Vec<u8>, data: &[f32], words: &[u64], nnz: usize) {
    let bm = (data.len() + 7) / 8;
    let base = out.len();
    // 4 bytes of slack let the branchless compaction always store.
    out.resize(base + bm + 4 * nnz + 4, 0);
    {
        let (bits, vals) = out[base..].split_at_mut(bm);
        for (d, w) in bits.chunks_mut(8).zip(words) {
            let l = d.len();
            d.copy_from_slice(&w.to_le_bytes()[..l]);
        }
        let mut k = 0usize;
        for (c, &w) in data.chunks(64).zip(words) {
            for (t, &x) in c.iter().enumerate() {
                vals[4 * k..4 * k + 4].copy_from_slice(&x.to_le_bytes());
                k += ((w >> t) & 1) as usize;
            }
        }
    }
    out.truncate(base + bm + 4 * nnz);
}

/// COO body: all u16 indices, then all f32 values.
fn put_coo(out: &mut Vec<u8>, idx: &[u16], val: &[f32]) {
    let nz = idx.len();
    let base = out.len();
    out.resize(base + 6 * nz, 0);
    let (ib, vb) = out[base..].split_at_mut(2 * nz);
    for (d, &i) in ib.chunks_exact_mut(2).zip(idx) {
        d.copy_from_slice(&i.to_le_bytes());
    }
    for (d, &v) in vb.chunks_exact_mut(4).zip(val) {
        d.copy_from_slice(&v.to_le_bytes());
    }
}

/// Apply the `nnz` bitmap values to `dst`. Sparse bitmaps walk set bits;
/// denser ones visit every element branchlessly (`on` = bit set).
fn bitmap_visit<T, F: FnMut(&mut T, f32, bool)>(
    dst: &mut [T],
    words: &[u64],
    vals: &[u8],
    nnz: usize,
    mut f: F,
) {
    if nnz == 0 || vals.len() < 4 * nnz {
        return;
    }
    if nnz * 4 < dst.len() {
        let mut k = 0usize;
        for (wi, &w0) in words.iter().enumerate() {
            let mut w = w0;
            while w != 0 && k < nnz {
                let i = wi * 64 + w.trailing_zeros() as usize;
                w &= w - 1;
                if i < dst.len() {
                    f(&mut dst[i], rd_f32(vals, 4 * k), true);
                }
                k += 1;
            }
        }
    } else {
        let last = nnz - 1;
        let mut k = 0usize;
        for (c, &w) in dst.chunks_mut(64).zip(words) {
            for (t, d) in c.iter_mut().enumerate() {
                let on = ((w >> t) & 1) != 0;
                f(d, rd_f32(vals, 4 * k.min(last)), on);
                k += on as usize;
            }
        }
    }
}

/// Parse the record at offset `o`: returns (start, rec, body start, next offset).
fn parse_rec(p: &[u8], o: usize, total: usize) -> Option<(usize, Rec, usize, usize)> {
    let bs = o.checked_add(RH)?;
    if p.len() < bs {
        return None;
    }
    let start = rd_u64(p, o) as usize;
    let n = rd_u32(p, o + 8);
    let nnz = rd_u32(p, o + 12);
    let enc = p[o + 20];
    if n == 0 || n > BLOCK || nnz > n {
        return None;
    }
    let body = match enc {
        ENC_ZERO => 0,
        ENC_DENSE => 4 * n,
        ENC_BITMAP => (n + 7) / 8 + 4 * nnz,
        ENC_COO => 6 * nnz,
        _ => return None,
    };
    let next = bs + body;
    if next > p.len() {
        return None;
    }
    match start.checked_add(n) {
        Some(e) if e <= total => Some((start, Rec { enc, n, nnz }, bs, next)),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Flow-controlled transport
// ---------------------------------------------------------------------------

struct Net {
    me: usize,
    nw: usize,
    use_tcp: bool,
    /// Encoding cost weight per wire byte (see `choose`).
    cpb: f64,
    /// Max unacknowledged bytes per destination.
    window: usize,
    /// Max message size (half the window, so a blocked sender always unblocks).
    max_msg: usize,
    queues: Vec<VecDeque<Rc<Vec<u8>>>>,
    sent_bytes: Vec<u64>,
    sent_msgs: Vec<u64>,
    acked_bytes: Vec<u64>,
    acked_msgs: Vec<u64>,
    proc_bytes: Vec<u64>,
    proc_msgs: Vec<u64>,
    ack_bytes_out: Vec<u64>,
    ack_msgs_out: Vec<u64>,
    tcp_bufs: HashMap<usize, Vec<u8>>,
    /// Sent message buffers kept for reuse (LIFO, so they stay cache-hot).
    spare: Vec<Vec<u8>>,
}

impl Net {
    fn new(me: usize, nw: usize, gbps: f64) -> Self {
        let max_rec_msg = MH + RH + 4 * BLOCK;
        let window = ((INGRESS_BYTES * 3 / 4) / (nw - 1).max(1)).max(2 * max_rec_msg + 4096);
        Self {
            me,
            nw,
            use_tcp: false,
            cpb: cost_per_byte(gbps),
            window,
            max_msg: window / 2,
            queues: (0..nw).map(|_| VecDeque::new()).collect(),
            sent_bytes: vec![0; nw],
            sent_msgs: vec![0; nw],
            acked_bytes: vec![0; nw],
            acked_msgs: vec![0; nw],
            proc_bytes: vec![0; nw],
            proc_msgs: vec![0; nw],
            ack_bytes_out: vec![0; nw],
            ack_msgs_out: vec![0; nw],
            tcp_bufs: HashMap::new(),
            spare: Vec::new(),
        }
    }

    fn take_buf(&mut self) -> Vec<u8> {
        self.spare.pop().unwrap_or_default()
    }

    fn recycle(&mut self, mut v: Vec<u8>) {
        if self.spare.len() < SPARE_MAX && v.capacity() <= SPARE_CAP_MAX {
            v.clear();
            self.spare.push(v);
        }
    }

    fn raw_send(&mut self, ctx: &mut dyn NodeCtx, dst: usize, msg: &[u8]) {
        let d = NodeId::Worker(dst);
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
        self.queues[dst].push_back(msg);
        self.try_post(ctx, dst);
    }

    /// Post queued messages to `dst` while its window allows.
    fn try_post(&mut self, ctx: &mut dyn NodeCtx, dst: usize) {
        loop {
            let len = match self.queues[dst].front() {
                Some(m) => m.len() as u64,
                None => break,
            };
            let ib = self.sent_bytes[dst].saturating_sub(self.acked_bytes[dst]);
            let im = self.sent_msgs[dst].saturating_sub(self.acked_msgs[dst]);
            if im >= MAX_INFLIGHT_MSGS || (ib > 0 && ib + len > self.window as u64) {
                break;
            }
            if let Some(m) = self.queues[dst].pop_front() {
                self.raw_send(ctx, dst, &m);
                self.sent_bytes[dst] += len;
                self.sent_msgs[dst] += 1;
                if let Ok(v) = Rc::try_unwrap(m) {
                    self.recycle(v);
                }
            }
        }
    }

    fn on_ack(&mut self, ctx: &mut dyn NodeCtx, src: usize, bytes: u64, msgs: u64) {
        self.acked_bytes[src] = self.acked_bytes[src].max(bytes);
        self.acked_msgs[src] = self.acked_msgs[src].max(msgs);
        self.try_post(ctx, src);
    }

    /// Account a fully processed data message from `src`; ack when due.
    fn on_processed(&mut self, ctx: &mut dyn NodeCtx, src: usize, len: u64) {
        self.proc_bytes[src] += len;
        self.proc_msgs[src] += 1;
        if self.proc_msgs[src] - self.ack_msgs_out[src] >= ACK_EVERY_MSGS
            || self.proc_bytes[src] - self.ack_bytes_out[src] >= (self.window / 4) as u64
        {
            let mut m = [0u8; ACK_LEN];
            m[0] = KIND_ACK;
            m[8..16].copy_from_slice(&self.proc_bytes[src].to_le_bytes());
            m[16..24].copy_from_slice(&self.proc_msgs[src].to_le_bytes());
            self.ack_bytes_out[src] = self.proc_bytes[src];
            self.ack_msgs_out[src] = self.proc_msgs[src];
            self.raw_send(ctx, src, &m);
        }
    }
}

/// Send a finished batch to `dst`, or to every peer when `dst` is `None`.
fn flush(buf: &mut Vec<u8>, net: &mut Net, ctx: &mut dyn NodeCtx, dst: Option<usize>) {
    if buf.is_empty() {
        return;
    }
    let m = Rc::new(std::mem::take(buf));
    match dst {
        Some(d) => net.enqueue(ctx, d, m),
        None => {
            for k in 1..net.nw {
                let d = (net.me + k) % net.nw;
                net.enqueue(ctx, d, Rc::clone(&m));
            }
        }
    }
}

/// Start a record in a batch (flushing first if it would not fit) and write
/// its header; the caller then appends exactly `body` bytes and calls `rec_end`.
#[allow(clippy::too_many_arguments)]
fn rec_begin(
    buf: &mut Vec<u8>,
    net: &mut Net,
    ctx: &mut dyn NodeCtx,
    dst: Option<usize>,
    kind: u8,
    epoch: u64,
    total: usize,
    start: usize,
    n: usize,
    nnz: usize,
    enc: u8,
    body: usize,
) {
    if !buf.is_empty() && buf.len() + RH + body > net.max_msg {
        flush(buf, net, ctx, dst);
    }
    if buf.is_empty() {
        start_msg(buf, net, kind, epoch, total);
    }
    buf.reserve(RH + body + 4);
    put_rec_header(buf, start, n, nnz, enc);
}

/// Write the message header into an empty batch (taking a spare buffer if
/// the batch has none).
fn start_msg(buf: &mut Vec<u8>, net: &mut Net, kind: u8, epoch: u64, total: usize) {
    if buf.capacity() == 0 {
        *buf = net.take_buf();
    }
    buf.push(kind);
    buf.extend_from_slice(&[0, 0, 0]);
    buf.extend_from_slice(&epoch.to_le_bytes());
    buf.extend_from_slice(&(total as u64).to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
}

fn put_rec_header(buf: &mut Vec<u8>, start: usize, n: usize, nnz: usize, enc: u8) {
    buf.extend_from_slice(&(start as u64).to_le_bytes());
    buf.extend_from_slice(&(n as u32).to_le_bytes());
    buf.extend_from_slice(&(nnz as u32).to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&[enc, 0, 0, 0]);
}

/// Append the `enc` body of `data` (which has `nnz` nonzeros).
fn put_body(out: &mut Vec<u8>, enc: u8, data: &[f32], nnz: usize, sc: &mut Scratch) {
    match enc {
        ENC_DENSE => put_dense(out, data),
        ENC_BITMAP => {
            scan_bits(data, &mut sc.words);
            put_bitmap(out, data, &sc.words, nnz);
        }
        ENC_COO => {
            // Same nonzero predicate as `put_dense_count`, so k == nnz.
            let k = compact(data, &mut sc.idx, &mut sc.val);
            put_coo(out, &sc.idx[..k], &sc.val[..k]);
        }
        _ => {}
    }
}

/// Finish a record: bump the record count and flush once the batch is large.
fn rec_end(buf: &mut Vec<u8>, net: &mut Net, ctx: &mut dyn NodeCtx, dst: Option<usize>) {
    let c = rd_u32(buf, 20) as u32 + 1;
    buf[20..24].copy_from_slice(&c.to_le_bytes());
    if buf.len() >= BATCH_TARGET.min(net.max_msg) {
        flush(buf, net, ctx, dst);
    }
}

/// Append a record (header plus the cheapest body) for `data`. The nonzero
/// count comes out of the first encoding pass: blocks predicted dense (`hint`,
/// i.e. the previous block went dense) are copied while counting, others are
/// compacted; only a misprediction re-encodes. `hint` is updated.
fn put_rec(
    out: &mut Vec<u8>,
    start: usize,
    data: &[f32],
    cpb: f64,
    sc: &mut Scratch,
    hint: &mut bool,
) {
    let n = data.len();
    out.reserve(RH + 4 * n + 4);
    let hdr = out.len();
    put_rec_header(out, start, n, 0, ENC_ZERO);
    let bs = out.len();
    let (enc, nnz) = if *hint {
        let nnz = put_dense_count(out, data);
        let (enc, _) = choose(n, nnz, cpb);
        if enc != ENC_DENSE {
            out.truncate(bs);
            put_body(out, enc, data, nnz, sc);
        }
        (enc, nnz)
    } else {
        // Same nonzero predicate as every other encoder.
        let k = compact(data, &mut sc.idx, &mut sc.val);
        let (enc, _) = choose(n, k, cpb);
        if enc == ENC_COO {
            put_coo(out, &sc.idx[..k], &sc.val[..k]);
        } else {
            put_body(out, enc, data, k, sc);
        }
        (enc, k)
    };
    *hint = enc == ENC_DENSE;
    out[hdr + 12..hdr + 16].copy_from_slice(&(nnz as u32).to_le_bytes());
    out[hdr + 20] = enc;
}

/// Encode one reduce-scatter block of our contribution for owner `dst`.
#[allow(clippy::too_many_arguments)]
fn encode_block(
    buf: &mut Vec<u8>,
    net: &mut Net,
    ctx: &mut dyn NodeCtx,
    dst: usize,
    epoch: u64,
    total: usize,
    start: usize,
    data: &[f32],
    sc: &mut Scratch,
    hint: &mut bool,
) {
    if buf.is_empty() {
        start_msg(buf, net, KIND_RS, epoch, total);
    }
    let rs = buf.len();
    put_rec(buf, start, data, net.cpb, sc, hint);
    if rs > MH && buf.len() > net.max_msg {
        // Too big for this batch: send the earlier records, then start a new
        // message with this one.
        let tail = buf[rs..].to_vec();
        buf.truncate(rs);
        flush(buf, net, ctx, Some(dst));
        start_msg(buf, net, KIND_RS, epoch, total);
        buf.extend_from_slice(&tail);
    }
    rec_end(buf, net, ctx, Some(dst));
}

/// Per-worker scratch space for encoding one block.
struct Scratch {
    words: Vec<u64>,
    idx: Vec<u16>,
    val: Vec<f32>,
}

impl Scratch {
    fn new() -> Self {
        Self {
            words: Vec::with_capacity(WPB),
            idx: vec![0; BLOCK],
            val: vec![0.0; BLOCK],
        }
    }
}

// ---------------------------------------------------------------------------
// Worker
// ---------------------------------------------------------------------------

/// Block-sized f64 accumulator plus the union bitmap of nonzero positions
/// of sparse contributions (both all-zero at rest).
struct Slot {
    acc: Vec<f64>,
    ub: Vec<u64>,
}

/// Accumulator slots, recycled LIFO so a newly opened block reuses the most
/// recently released (cache-hot) memory.
struct Slots {
    all: Vec<Slot>,
    free: Vec<u32>,
}

impl Slots {
    fn new() -> Self {
        Self {
            all: Vec::new(),
            free: Vec::new(),
        }
    }

    fn get(&mut self) -> u32 {
        match self.free.pop() {
            Some(i) => i,
            None => {
                self.all.push(Slot {
                    acc: vec![0.0; BLOCK],
                    ub: vec![0; WPB],
                });
                (self.all.len() - 1) as u32
            }
        }
    }
}

struct EpochState {
    epoch: u64,
    len: usize,
    me: usize,
    nw: usize,
    /// Block length; global block `g` covers `g * blk..` and is owned by
    /// worker `g % nw`, as our local block `g / nw`.
    blk: usize,
    /// Global block count.
    nb: usize,
    own_nb: usize,
    /// Accumulator slot per owned block (`NO_SLOT` until a nonzero arrives).
    slot: Vec<u32>,
    /// Our own contribution, encoded as records.
    own_buf: Vec<u8>,
    /// Offset of each owned block's own record in `own_buf` while pending.
    own_off: Vec<usize>,
    /// Contributions applied per owned block (including our own).
    counts: Vec<usize>,
    /// Whether a dense-encoded contribution touched an owned block.
    dense: Vec<bool>,
    own_final: usize,
    foreign_nb: usize,
    ag_recv: usize,
    submitted: bool,
    /// Reduced output (lazily zeroed; only nonzeros are written).
    result: Vec<f32>,
    /// All-gather records produced in the current callback.
    ag_batch: Vec<u8>,
}

impl EpochState {
    fn new(epoch: u64, me: usize, nw: usize, len: usize, pool: &mut Vec<Vec<u8>>) -> Self {
        let blk = block_len(len, nw);
        let nb = (len + blk - 1) / blk;
        let own_nb = if nb > me { (nb - me + nw - 1) / nw } else { 0 };
        let foreign_nb = nb - own_nb;
        let mut own_buf = pool.pop().unwrap_or_default();
        own_buf.clear();
        Self {
            epoch,
            len,
            me,
            nw,
            blk,
            nb,
            own_nb,
            slot: vec![NO_SLOT; own_nb],
            own_buf,
            own_off: vec![NO_OWN; own_nb],
            counts: vec![0; own_nb],
            dense: vec![false; own_nb],
            own_final: 0,
            foreign_nb,
            ag_recv: 0,
            submitted: false,
            result: vec![0.0; len],
            ag_batch: Vec::new(),
        }
    }

    fn is_complete(&self) -> bool {
        self.submitted && self.own_final == self.own_nb && self.ag_recv == self.foreign_nb
    }
}

/// All contributions of owned block `b` are in: write the reduced values to
/// the result, re-zero and release its slot, and broadcast the block.
fn finalize_block(
    st: &mut EpochState,
    b: usize,
    slots: &mut Slots,
    net: &mut Net,
    ctx: &mut dyn NodeCtx,
) {
    let gs = (b * st.nw + st.me) * st.blk;
    let n = st.blk.min(st.len - gs);
    let nwd = (n + 63) / 64;
    st.own_final += 1;
    let bcast = net.nw > 1;
    let si = st.slot[b];
    st.slot[b] = NO_SLOT;
    let (enc, nnz, body) = if si == NO_SLOT {
        (ENC_ZERO, 0, 0)
    } else if st.dense[b] {
        (ENC_DENSE, n, 4 * n)
    } else {
        let pc: usize = slots.all[si as usize].ub[..nwd]
            .iter()
            .map(|w| w.count_ones() as usize)
            .sum();
        let (enc, body) = choose(n, pc, net.cpb);
        (enc, pc, body)
    };
    if bcast {
        rec_begin(
            &mut st.ag_batch,
            net,
            ctx,
            None,
            KIND_AG,
            st.epoch,
            st.len,
            gs,
            n,
            nnz,
            enc,
            body,
        );
    }
    if si == NO_SLOT {
        if bcast {
            rec_end(&mut st.ag_batch, net, ctx, None);
        }
        return;
    }
    let sl = &mut slots.all[si as usize];
    let acc = &mut sl.acc[..n];
    let ubw = &mut sl.ub[..nwd];
    let res = &mut st.result[gs..gs + n];
    match enc {
        ENC_COO => {
            let out = &mut st.ag_batch;
            let base = out.len();
            if bcast {
                out.resize(base + 6 * nnz, 0);
            }
            // `nnz` is the popcount of exactly these words, so k < nnz.
            let mut k = 0usize;
            for (wi, u) in ubw.iter_mut().enumerate() {
                let mut w = *u;
                *u = 0;
                while w != 0 {
                    let i = wi * 64 + w.trailing_zeros() as usize;
                    w &= w - 1;
                    let v = acc[i] as f32;
                    acc[i] = 0.0;
                    res[i] = v;
                    if bcast {
                        let io = base + 2 * k;
                        out[io..io + 2].copy_from_slice(&(i as u16).to_le_bytes());
                        let vo = base + 2 * nnz + 4 * k;
                        out[vo..vo + 4].copy_from_slice(&v.to_le_bytes());
                    }
                    k += 1;
                }
            }
        }
        ENC_BITMAP | ENC_DENSE => {
            for (r, a) in res.iter_mut().zip(acc.iter_mut()) {
                *r = *a as f32;
                *a = 0.0;
            }
            if bcast {
                if enc == ENC_DENSE {
                    put_dense(&mut st.ag_batch, res);
                } else {
                    put_bitmap(&mut st.ag_batch, res, ubw, nnz);
                }
            }
            for u in ubw.iter_mut() {
                *u = 0;
            }
        }
        _ => {}
    }
    slots.free.push(si);
    if bcast {
        rec_end(&mut st.ag_batch, net, ctx, None);
    }
}

/// Add one encoded contribution to owned block `b` (opening its slot on the
/// first nonzero one).
fn contribute(
    st: &mut EpochState,
    b: usize,
    h: &Rec,
    body: &[u8],
    words: &mut Vec<u64>,
    slots: &mut Slots,
) {
    let n = h.n;
    if h.enc != ENC_ZERO {
        if st.slot[b] == NO_SLOT {
            st.slot[b] = slots.get();
        }
        let sl = &mut slots.all[st.slot[b] as usize];
        let acc = &mut sl.acc[..n];
        let ub = &mut sl.ub[..(n + 63) / 64];
        match h.enc {
            ENC_DENSE => {
                st.dense[b] = true;
                for (a, c) in acc.iter_mut().zip(body.chunks_exact(4)) {
                    *a += f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64;
                }
            }
            ENC_BITMAP => {
                let bm = (n + 7) / 8;
                read_words(&body[..bm], n, words);
                for (u, &w) in ub.iter_mut().zip(words.iter()) {
                    *u |= w;
                }
                bitmap_visit(
                    acc,
                    words,
                    &body[bm..],
                    h.nnz,
                    |a: &mut f64, v: f32, on: bool| *a += if on { v as f64 } else { 0.0 },
                );
            }
            ENC_COO => {
                let (ib, vb) = body.split_at(2 * h.nnz);
                for (ic, vc) in ib.chunks_exact(2).zip(vb.chunks_exact(4)) {
                    let i = u16::from_le_bytes([ic[0], ic[1]]) as usize;
                    if i < n {
                        acc[i] += f32::from_le_bytes([vc[0], vc[1], vc[2], vc[3]]) as f64;
                        ub[i >> 6] |= 1u64 << (i & 63);
                    }
                }
            }
            _ => {}
        }
    }
    st.counts[b] += 1;
}

/// Fold in our own contribution once all peers' are in, then finalize.
fn advance(
    st: &mut EpochState,
    b: usize,
    words: &mut Vec<u64>,
    slots: &mut Slots,
    net: &mut Net,
    ctx: &mut dyn NodeCtx,
) {
    if st.counts[b] + 1 == net.nw && st.own_off[b] != NO_OWN {
        let off = st.own_off[b];
        st.own_off[b] = NO_OWN;
        let ob = std::mem::take(&mut st.own_buf);
        match parse_rec(&ob, off, st.len) {
            Some((_, h, bs, next)) => contribute(st, b, &h, &ob[bs..next], words, slots),
            None => st.counts[b] += 1,
        }
        st.own_buf = ob;
    }
    if st.counts[b] == net.nw {
        finalize_block(st, b, slots, net, ctx);
    }
}

fn apply_rs(
    st: &mut EpochState,
    start: usize,
    h: &Rec,
    body: &[u8],
    words: &mut Vec<u64>,
    slots: &mut Slots,
    net: &mut Net,
    ctx: &mut dyn NodeCtx,
) {
    if start % st.blk != 0 {
        return;
    }
    let g = start / st.blk;
    if g % st.nw != st.me {
        return;
    }
    let b = g / st.nw;
    // At most nw - 1 peer contributions per block.
    if b >= st.own_nb || h.n != st.blk.min(st.len - start) || st.counts[b] + 1 >= net.nw {
        return;
    }
    contribute(st, b, h, body, words, slots);
    advance(st, b, words, slots, net, ctx);
}

fn apply_ag(st: &mut EpochState, start: usize, h: &Rec, body: &[u8], words: &mut Vec<u64>) {
    let n = h.n;
    // Only whole foreign blocks (parse_rec ensured start + n <= len).
    if start % st.blk != 0
        || (start / st.blk) % st.nw == st.me
        || n != st.blk.min(st.len - start)
    {
        return;
    }
    let tgt = &mut st.result[start..start + n];
    match h.enc {
        ENC_DENSE => {
            for (r, c) in tgt.iter_mut().zip(body.chunks_exact(4)) {
                *r = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        ENC_BITMAP => {
            let bm = (n + 7) / 8;
            read_words(&body[..bm], n, words);
            bitmap_visit(
                tgt,
                words,
                &body[bm..],
                h.nnz,
                |r: &mut f32, v: f32, on: bool| *r = if on { v } else { *r },
            );
        }
        ENC_COO => {
            let (ib, vb) = body.split_at(2 * h.nnz);
            for (ic, vc) in ib.chunks_exact(2).zip(vb.chunks_exact(4)) {
                let i = u16::from_le_bytes([ic[0], ic[1]]) as usize;
                if i < n {
                    tgt[i] = f32::from_le_bytes([vc[0], vc[1], vc[2], vc[3]]);
                }
            }
        }
        _ => {}
    }
    st.ag_recv += 1;
}

struct Worker {
    me: usize,
    nw: usize,
    epochs: BTreeMap<u64, EpochState>,
    done: BTreeSet<u64>,
    net: Net,
    /// Scratch space for one block.
    sc: Scratch,
    /// Own-contribution buffers recycled from completed epochs.
    pool: Vec<Vec<u8>>,
    /// Per-block accumulator slots shared by all in-flight epochs.
    slots: Slots,
}

impl Worker {
    fn new(me: usize, nw: usize, gbps: f64) -> Self {
        Self {
            me,
            nw,
            epochs: BTreeMap::new(),
            done: BTreeSet::new(),
            net: Net::new(me, nw, gbps),
            sc: Scratch::new(),
            pool: Vec::new(),
            slots: Slots::new(),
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
                // Every owned block was finalized, so its slot is back in the pool.
                if self.pool.len() < POOL_MAX {
                    self.pool.push(st.own_buf);
                }
                ctx.complete_epoch(epoch, st.result);
            }
        }
    }

    fn handle_msg(&mut self, src: usize, payload: &[u8], ctx: &mut dyn NodeCtx) {
        if payload.is_empty() {
            return;
        }
        if payload[0] == KIND_ACK {
            if payload.len() >= ACK_LEN {
                let b = rd_u64(payload, 8);
                let m = rd_u64(payload, 16);
                self.net.on_ack(ctx, src, b, m);
            }
            return;
        }
        self.process_data(payload, ctx);
        self.net.on_processed(ctx, src, payload.len() as u64);
    }

    fn process_data(&mut self, p: &[u8], ctx: &mut dyn NodeCtx) {
        if p.len() < MH {
            return;
        }
        let kind = p[0];
        let epoch = rd_u64(p, 4);
        let total = rd_u64(p, 12) as usize;
        let nrec = rd_u32(p, 20);
        if kind != KIND_RS && kind != KIND_AG {
            return;
        }
        if self.done.contains(&epoch) {
            return;
        }
        if !self.epochs.contains_key(&epoch) {
            let fresh = EpochState::new(epoch, self.me, self.nw, total, &mut self.pool);
            self.epochs.insert(epoch, fresh);
        }
        let st = match self.epochs.get_mut(&epoch) {
            Some(st) => st,
            None => return,
        };
        if st.len != total {
            return;
        }
        let words = &mut self.sc.words;
        let slots = &mut self.slots;
        let net = &mut self.net;
        let mut o = MH;
        for _ in 0..nrec {
            let (start, h, bs, next) = match parse_rec(p, o, total) {
                Some(x) => x,
                None => break,
            };
            let body = &p[bs..next];
            if kind == KIND_RS {
                apply_rs(st, start, &h, body, words, slots, net, ctx);
            } else {
                apply_ag(st, start, &h, body, words);
            }
            o = next;
        }
        flush(&mut st.ag_batch, net, ctx, None);
        self.try_complete(epoch, ctx);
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
        if !self.epochs.contains_key(&epoch) {
            let fresh = EpochState::new(epoch, me, nw, len, &mut self.pool);
            self.epochs.insert(epoch, fresh);
        }
        let st = match self.epochs.get_mut(&epoch) {
            Some(st) => st,
            None => return,
        };
        if st.submitted {
            return;
        }
        if st.len != len {
            *st = EpochState::new(epoch, me, nw, len, &mut self.pool);
        }

        // One sequential pass over the tensor: foreign blocks are encoded
        // into their owner's batch (reduce-scatter); our own blocks are kept
        // encoded and folded in once all peer contributions for the block are
        // in (immediately if they already are). Neighbouring blocks have
        // similar density, so one encoding hint serves all of them.
        let blk = st.blk;
        let mut batches: Vec<Vec<u8>> = vec![Vec::new(); nw];
        let mut hint = false;
        st.own_buf.clear();
        for g in 0..st.nb {
            let s = g * blk;
            let e = (s + blk).min(len);
            let j = g % nw;
            if j == me {
                let b = g / nw;
                st.own_off[b] = st.own_buf.len();
                put_rec(
                    &mut st.own_buf,
                    s,
                    &tensor[s..e],
                    self.net.cpb,
                    &mut self.sc,
                    &mut hint,
                );
                advance(
                    st,
                    b,
                    &mut self.sc.words,
                    &mut self.slots,
                    &mut self.net,
                    ctx,
                );
            } else {
                encode_block(
                    &mut batches[j],
                    &mut self.net,
                    ctx,
                    j,
                    epoch,
                    len,
                    s,
                    &tensor[s..e],
                    &mut self.sc,
                    &mut hint,
                );
            }
        }
        for (j, buf) in batches.iter_mut().enumerate() {
            flush(buf, &mut self.net, ctx, Some(j));
        }
        st.submitted = true;
        flush(&mut st.ag_batch, &mut self.net, ctx, None);
        self.try_complete(epoch, ctx);
    }

    fn on_net_event(&mut self, event: &NetEvent, ctx: &mut dyn NodeCtx) {
        match event {
            NetEvent::RdmaSendRecv { src, payload } => {
                if let NodeId::Worker(s) = *src {
                    if s < self.nw {
                        self.handle_msg(s, payload, ctx);
                    }
                }
            }
            NetEvent::TcpRecv { src, data } => {
                let s = match *src {
                    NodeId::Worker(s) if s < self.nw => s,
                    _ => return,
                };
                let frames = {
                    let buf = self.net.tcp_bufs.entry(s).or_default();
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
                    self.handle_msg(s, &f, ctx);
                }
            }
            _ => {}
        }
    }

    fn on_timer(&mut self, _timer_id: u64, _ctx: &mut dyn NodeCtx) {}
}

// ---------------------------------------------------------------------------
// Aggregator (unused: zero metered memory)
// ---------------------------------------------------------------------------

struct IdleAggregator;

impl AggregatorNode for IdleAggregator {
    fn on_net_event(&mut self, _event: &NetEvent, _ctx: &mut dyn NodeCtx) {}

    fn on_timer(&mut self, _timer_id: u64, _ctx: &mut dyn NodeCtx) {}
}
