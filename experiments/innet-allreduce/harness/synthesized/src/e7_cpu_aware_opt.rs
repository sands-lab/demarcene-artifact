//! Writable interior crate for Experiment E7 (`InNetAllReduce`).
//!
//! Design: direct worker-to-worker reduce-scatter + all-gather over lossless,
//! FIFO RDMA RC two-sided SENDs (with a length-framed TCP fallback), using
//! per-block adaptive encoding (zero / dense / bitmap / COO / runs).
//!
//! Each worker owns a contiguous ~1/N slice of the tensor. On submit, a worker
//! encodes its contribution for every owner slice in fixed-size blocks
//! (interleaved across owners so all owners make progress together) straight
//! from the caller's tensor, without copying it. Owners accumulate in f64 and,
//! as soon as a block has all N contributions, broadcast the reduced block to
//! every other worker. Per-worker wire volume is 2*(N-1)/N*S dense (the ring
//! lower bound) and much less for sparse data, in a single network hop each way.
//!
//! The design is CPU-aware (callback compute advances each node's clock):
//! - each block is read from memory once: blocks expected to be dense are
//!   copied and counted in a single fused pass; otherwise one pass builds
//!   per-16-element nonzero masks (nnz and run counts fall out of them) and
//!   the cache-resident block is encoded from the masks;
//! - the sparse-vs-dense threshold depends on link speed: on fast links the
//!   wire is never the bottleneck, so sparse codecs are only used when they
//!   shrink a block a lot (they cost far more CPU per element than copies);
//! - the encode buffer is allocated once and never re-zeroed;
//! - the output vector is zero-allocated up front, so zero / sparse all-gather
//!   blocks only touch their nonzeros, and the worker's own slice skips
//!   all-zero page-sized chunks once a sparse block has been seen (so zero /
//!   clustered regions are never faulted in);
//! - the first nonzero contribution of an owned block is stored straight into
//!   the output; f64 accumulators are pooled, and for sparse contributions
//!   they are initialised lazily per 16-element group, so only touched groups
//!   are converted and written back;
//! - when the last contribution of an accumulated block is dense, the final
//!   f64->f32 pass also writes the little-endian all-gather body straight
//!   into the encode buffer, so the reduced block is not re-read and re-copied.
//!
//! - after an epoch completes, an idle-time timer allocates and pre-faults a
//!   zeroed output buffer of the same length for the next epoch, moving the
//!   page-fault cost of the (large, fresh) output vector off the critical path.
//!
//! Aggregators are left idle, so their metered memory stays at zero.
//! Every message carries its epoch; finished epochs are remembered and any
//! later message for them is dropped, so epochs never cross-contaminate.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use perimeter::{
    AggregatorNode, ClusterConfig, InNetAllReduceInterior, NetEvent, NodeCtx, NodeId, WorkerNode,
};

/// Elements per block (must stay <= 65536 so in-block indices fit in u16).
const BLOCK: usize = 32 * 1024;
/// Wire header size in bytes.
const HDR: usize = 40;
/// Elements per sparse-encoder group (bitmap bytes per group = G / 8).
const G: usize = 16;

/// Timer that pre-faults the next epoch's output buffer.
const TIMER_PREFAULT: u64 = 1;

const KIND_RS: u8 = 1;
const KIND_AG: u8 = 2;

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
        "direct_rs_ag_sparse_rdma"
    }

    fn create_worker(&self, worker_id: usize, cfg: &ClusterConfig) -> Box<dyn WorkerNode> {
        // Max sparse/dense size ratio at which a sparse codec is used.
        // On fast links callback CPU dominates and dense copies are far cheaper
        // per element than sparse codecs, so only very sparse blocks qualify.
        let thr = if cfg.link_bandwidth_gbps < 30.0 { 0.75 } else { 0.12 };
        Box::new(Worker::new(worker_id, cfg.num_workers.max(1), thr))
    }

    fn create_aggregator(&self, _agg_id: usize, _cfg: &ClusterConfig) -> Box<dyn AggregatorNode> {
        Box::new(IdleAggregator)
    }
}

// ---------------------------------------------------------------------------
// Partitioning helpers
// ---------------------------------------------------------------------------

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

/// 1 if `x` is nonzero (same semantics as `x != 0.0`), else 0.
#[inline(always)]
fn nzf(x: f32) -> u32 {
    ((x.to_bits() << 1) != 0) as u32
}

/// True if any element of `chunk` is nonzero (vectorisable OR-reduction).
#[inline(always)]
fn group_any(chunk: &[f32]) -> bool {
    chunk.iter().fold(0u32, |a, x| a | (x.to_bits() << 1)) != 0
}

/// Nonzero bitmask of a chunk of at most 32 elements (bit t = element t).
#[inline(always)]
fn group_mask(chunk: &[f32]) -> u32 {
    let mut m = 0u32;
    for (t, &x) in chunk.iter().enumerate() {
        m |= nzf(x) << t;
    }
    m
}

/// Per-group nonzero masks of `data` (one u16 per G elements) in one pass.
/// Returns (nnz, number of maximal nonzero runs).
fn build_masks(data: &[f32], masks: &mut Vec<u16>) -> (usize, usize) {
    masks.clear();
    let mut nnz = 0u32;
    let mut runs = 0u32;
    let mut prev = 0u32;
    let mut step = |m: u32| {
        nnz += m.count_ones();
        runs += (m & !((m << 1) | prev)).count_ones();
        prev = (m >> (G - 1)) & 1;
        masks.push(m as u16);
    };
    let mut it = data.chunks_exact(G);
    for c in &mut it {
        step(if group_any(c) { group_mask(c) } else { 0 });
    }
    let r = it.remainder();
    if !r.is_empty() {
        step(group_mask(r));
    }
    (nnz as usize, runs as usize)
}

/// Copy `data` as little-endian f32 into `dst`.
fn copy_le(dst: &mut [u8], data: &[f32]) {
    for (d, &x) in dst.chunks_exact_mut(4).zip(data) {
        d.copy_from_slice(&x.to_le_bytes());
    }
}

/// Copy `data` as little-endian f32 into `dst`, returning its nonzero count.
fn copy_count(dst: &mut [u8], data: &[f32]) -> usize {
    let mut cnt = 0u32;
    for (d, &x) in dst.chunks_exact_mut(4).zip(data) {
        d.copy_from_slice(&x.to_le_bytes());
        cnt += nzf(x);
    }
    cnt as usize
}

/// Copy `src` into `dst`, returning whether any element was nonzero.
fn copy_any(dst: &mut [f32], src: &[f32]) -> bool {
    let mut acc = 0u32;
    for (d, &x) in dst.iter_mut().zip(src) {
        *d = x;
        acc |= x.to_bits() << 1;
    }
    acc != 0
}

/// Elements per page-sized chunk for zero-skipping stores (4 KiB of f32).
const PAGE: usize = 1024;

/// Store `src` into the zero-initialised `dst`, returning whether any element
/// was nonzero. Unless the previous block was dense, all-zero page-sized
/// chunks are skipped so untouched output pages are never faulted in.
fn store_own(dst: &mut [f32], src: &[f32], dense_hint: &mut bool) -> bool {
    if *dense_hint {
        let any = copy_any(dst, src);
        *dense_hint = any;
        return any;
    }
    let mut nz = 0usize;
    let mut total = 0usize;
    for (d, s) in dst.chunks_mut(PAGE).zip(src.chunks(PAGE)) {
        total += 1;
        if group_any(s) {
            d.copy_from_slice(s);
            nz += 1;
        }
    }
    *dense_hint = 2 * nz > total;
    nz > 0
}

fn put_run(rr: &mut [u8], r: &mut usize, start: usize, len: usize) {
    rr[*r..*r + 2].copy_from_slice(&(start as u16).to_le_bytes());
    rr[*r + 2..*r + 4].copy_from_slice(&((len - 1) as u16).to_le_bytes());
    *r += 4;
}

/// Block encoder with a reused, never re-zeroed message buffer.
struct Enc {
    buf: Vec<u8>,
    len: usize,
    masks: Vec<u16>,
    /// Per message kind: whether the previous block was sent dense.
    dense_hint: [bool; 3],
    /// Max sparse/dense size ratio at which a sparse codec is used.
    thr: f64,
}

impl Enc {
    fn new(thr: f64) -> Self {
        Self {
            buf: vec![0u8; HDR + 4 * BLOCK + 8],
            len: 0,
            masks: Vec::with_capacity(BLOCK / G + 1),
            dense_hint: [true; 3],
            thr,
        }
    }

    fn msg(&self) -> &[u8] {
        &self.buf[..self.len]
    }

    fn sparse_ok(&self, sparse_bytes: usize, n: usize) -> bool {
        (sparse_bytes as f64) <= self.thr * (4 * n) as f64
    }

    /// Finish a block whose dense body (with `nnz` nonzeros) was already
    /// written into the buffer by a fused pass; re-encodes if sparse may win.
    fn encode_prefilled(
        &mut self,
        kind: u8,
        epoch: u64,
        total: usize,
        start: usize,
        data: &[f32],
        nnz: usize,
    ) {
        let n = data.len();
        let ki = (kind as usize).min(2);
        if nnz == 0 {
            self.dense_hint[ki] = false;
            self.zero(kind, epoch, total, start, n);
            return;
        }
        let bm = (n + 7) / 8;
        let lb = (bm + 4 * nnz).min(6 * nnz).min(4 * nnz + 4);
        if self.sparse_ok(lb, n) {
            self.dense_hint[ki] = false;
            self.encode(kind, epoch, total, start, data);
            return;
        }
        write_header(&mut self.buf, kind, ENC_DENSE, epoch, total, start, n, nnz, 0);
        self.len = HDR + 4 * n;
    }

    fn zero(&mut self, kind: u8, epoch: u64, total: usize, start: usize, n: usize) {
        write_header(&mut self.buf, kind, ENC_ZERO, epoch, total, start, n, 0, 0);
        self.len = HDR;
    }

    /// Encode one block, picking the cheapest worthwhile encoding.
    fn encode(&mut self, kind: u8, epoch: u64, total: usize, start: usize, data: &[f32]) {
        let n = data.len();
        let bm = (n + 7) / 8;
        let ki = (kind as usize).min(2);
        let hint = self.dense_hint[ki];
        if hint {
            // Fused dense copy + count; re-encode only if sparse might win.
            let nnz = copy_count(&mut self.buf[HDR..HDR + 4 * n], data);
            if nnz == 0 {
                self.dense_hint[ki] = false;
                self.zero(kind, epoch, total, start, n);
                return;
            }
            let lb = (bm + 4 * nnz).min(6 * nnz).min(4 * nnz + 4);
            if !self.sparse_ok(lb, n) {
                write_header(&mut self.buf, kind, ENC_DENSE, epoch, total, start, n, nnz, 0);
                self.len = HDR + 4 * n;
                return;
            }
        }
        let (nnz, runs) = build_masks(data, &mut self.masks);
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
            let mut senc = ENC_DENSE;
            let mut sbest = usize::MAX;
            for &(e, c) in cands.iter() {
                if c < sbest {
                    senc = e;
                    sbest = c;
                }
            }
            if self.sparse_ok(sbest, n) {
                enc = senc;
                best = sbest;
            }
        }
        self.dense_hint[ki] = enc == ENC_DENSE;
        {
            let masks = &self.masks;
            let buf = &mut self.buf;
            // 4 bytes of slack for unconditional value stores.
            let body = &mut buf[HDR..HDR + best + 4];
            match enc {
                ENC_ZERO => {}
                ENC_DENSE => {
                    if !hint {
                        copy_le(&mut body[..4 * n], data);
                    }
                }
                ENC_BITMAP => {
                    let (bits, vals) = body.split_at_mut(bm);
                    let sparse = 4 * nnz < n;
                    let mut k = 0usize;
                    for (g, &m16) in masks.iter().enumerate() {
                        let b0 = 2 * g;
                        bits[b0] = m16 as u8;
                        if b0 + 1 < bm {
                            bits[b0 + 1] = (m16 >> 8) as u8;
                        }
                        if m16 == 0 {
                            continue;
                        }
                        let base = g * G;
                        let chunk = &data[base..(base + G).min(n)];
                        let m = m16 as u32;
                        if sparse {
                            let mut mm = m;
                            while mm != 0 {
                                let t = mm.trailing_zeros() as usize;
                                mm &= mm - 1;
                                vals[k..k + 4].copy_from_slice(&chunk[t].to_le_bytes());
                                k += 4;
                            }
                        } else {
                            for (t, &x) in chunk.iter().enumerate() {
                                vals[k..k + 4].copy_from_slice(&x.to_le_bytes());
                                k += 4 * ((m >> t) & 1) as usize;
                            }
                        }
                    }
                }
                ENC_COO => {
                    let mut k = 0usize;
                    for (g, &m16) in masks.iter().enumerate() {
                        if m16 == 0 {
                            continue;
                        }
                        let base = g * G;
                        let mut mm = m16 as u32;
                        while mm != 0 {
                            let t = mm.trailing_zeros() as usize;
                            mm &= mm - 1;
                            body[k..k + 2].copy_from_slice(&((base + t) as u16).to_le_bytes());
                            body[k + 2..k + 6].copy_from_slice(&data[base + t].to_le_bytes());
                            k += 6;
                        }
                    }
                }
                _ => {
                    let (rr, vals) = body.split_at_mut(4 * runs);
                    let mut r = 0usize;
                    let mut k = 0usize;
                    let mut run_start = 0usize;
                    let mut in_run = false;
                    for (g, &m16) in masks.iter().enumerate() {
                        let base = g * G;
                        let m = m16 as u32;
                        if m == 0 {
                            if in_run {
                                in_run = false;
                                put_run(rr, &mut r, run_start, base - run_start);
                            }
                            continue;
                        }
                        let cnt = G.min(n - base);
                        for t in 0..cnt {
                            if (m >> t) & 1 != 0 {
                                if !in_run {
                                    in_run = true;
                                    run_start = base + t;
                                }
                                vals[k..k + 4].copy_from_slice(&data[base + t].to_le_bytes());
                                k += 4;
                            } else if in_run {
                                in_run = false;
                                put_run(rr, &mut r, run_start, base + t - run_start);
                            }
                        }
                    }
                    if in_run {
                        put_run(rr, &mut r, run_start, n - run_start);
                    }
                }
            }
        }
        write_header(&mut self.buf, kind, enc, epoch, total, start, n, nnz, runs);
        self.len = HDR + best;
    }
}

/// Visit every (in-block index, value) pair of a sparse-encoded body.
fn visit_sparse(h: &Hdr, body: &[u8], mut f: impl FnMut(usize, f32)) {
    match h.enc {
        ENC_BITMAP => {
            let bm = (h.n + 7) / 8;
            let (bits, vals) = body.split_at(bm);
            let mut k = 0;
            for (bi, &byte) in bits.iter().enumerate() {
                if byte == 0 {
                    continue;
                }
                let base = bi * 8;
                if byte == 0xFF && base + 8 <= h.n && k + 8 <= h.nnz {
                    for t in 0..8 {
                        f(base + t, rd_f32(vals, 4 * (k + t)));
                    }
                    k += 8;
                    continue;
                }
                let mut m = byte;
                while m != 0 {
                    let t = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let i = bi * 8 + t;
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

/// Branch-free bitmap decode for not-very-sparse blocks: visits every
/// in-block index, passing 0.0 for absent elements (avoids the per-bit
/// mispredictions of `visit_sparse` at medium density).
fn visit_bitmap_all(h: &Hdr, body: &[u8], mut f: impl FnMut(usize, f32)) {
    if h.nnz == 0 {
        return;
    }
    let bm = (h.n + 7) / 8;
    let (bits, vals) = body.split_at(bm);
    let last = h.nnz - 1;
    let mut k = 0usize;
    for (bi, &byte) in bits.iter().enumerate() {
        let base = bi * 8;
        let cnt = (h.n - base).min(8);
        for t in 0..cnt {
            let bit = ((byte >> t) & 1) as usize;
            let v = rd_f32(vals, 4 * k.min(last));
            f(base + t, if bit != 0 { v } else { 0.0 });
            k += bit;
        }
    }
}

/// True if a sparse body is decoded with `visit_bitmap_all`.
fn is_densish(h: &Hdr) -> bool {
    h.enc == ENC_BITMAP && 4 * h.nnz >= h.n
}

/// Visit a sparse-encoded body, choosing the cheapest decoder. Absent
/// elements may be visited with 0.0.
fn visit_any(h: &Hdr, body: &[u8], f: impl FnMut(usize, f32)) {
    if is_densish(h) {
        visit_bitmap_all(h, body, f);
    } else {
        visit_sparse(h, body, f);
    }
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
// Block accumulator
// ---------------------------------------------------------------------------

/// Pooled f64 accumulator for one owned block. While not `full`, only the
/// 16-element groups flagged in `valid` hold data (initialised from the
/// output block on first touch); all other groups are still exact in the
/// output block itself.
struct Acc {
    v: Vec<f64>,
    valid: Vec<bool>,
    nvalid: usize,
    full: bool,
}

impl Acc {
    fn new() -> Self {
        Self {
            v: vec![0.0; BLOCK],
            valid: vec![false; BLOCK / G],
            nvalid: 0,
            full: false,
        }
    }

    fn reset(&mut self) {
        if self.nvalid > 0 {
            for f in self.valid.iter_mut() {
                *f = false;
            }
        }
        self.nvalid = 0;
        self.full = false;
    }

    fn init_group(&mut self, res: &[f32], g: usize) {
        let s = g * G;
        let e = (s + G).min(res.len());
        for (a, r) in self.v[s..e].iter_mut().zip(&res[s..e]) {
            *a = *r as f64;
        }
        self.valid[g] = true;
        self.nvalid += 1;
    }

    fn make_full(&mut self, res: &[f32]) {
        if self.full {
            return;
        }
        if self.nvalid == 0 {
            for (a, r) in self.v.iter_mut().zip(res) {
                *a = *r as f64;
            }
        } else {
            let ng = (res.len() + G - 1) / G;
            for g in 0..ng {
                if !self.valid[g] {
                    self.init_group(res, g);
                }
            }
        }
        self.full = true;
    }

    #[inline(always)]
    fn add_at(&mut self, res: &[f32], i: usize, x: f32) {
        if !self.full {
            let g = i / G;
            if !self.valid[g] {
                self.init_group(res, g);
            }
        }
        self.v[i] += x as f64;
    }

    fn write_back(&self, res: &mut [f32]) {
        if self.full {
            for (r, a) in res.iter_mut().zip(&self.v) {
                *r = *a as f32;
            }
        } else if self.nvalid > 0 {
            let n = res.len();
            for (g, &ok) in self.valid.iter().enumerate() {
                if !ok {
                    continue;
                }
                let s = g * G;
                if s >= n {
                    break;
                }
                let e = (s + G).min(n);
                for (r, a) in res[s..e].iter_mut().zip(&self.v[s..e]) {
                    *r = *a as f32;
                }
            }
        }
    }
}

/// Transmit-side state shared by all epochs of a worker.
struct Tx {
    use_tcp: bool,
    enc: Enc,
    /// Pool of block accumulators, recycled as blocks finalize so the few
    /// in flight stay cache-resident.
    pool: Vec<Acc>,
}

// ---------------------------------------------------------------------------
// Worker
// ---------------------------------------------------------------------------

/// A zeroed output vector of length `len`, reusing the pre-faulted `spare`
/// buffer when its size fits.
fn take_zeroed(spare: &mut Vec<f32>, len: usize) -> Vec<f32> {
    if len > 0 && len <= spare.len() && 2 * len >= spare.len() {
        let mut v = std::mem::take(spare);
        v.truncate(len);
        v
    } else {
        vec![0.0; len]
    }
}

/// A zeroed vector of length `len` with every page already faulted in.
fn prefaulted_zeroed(len: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; len];
    // Opaque zero stores, so they are not elided as redundant on calloc'd memory.
    for i in (0..len).step_by(PAGE) {
        v[i] = std::hint::black_box(0.0);
    }
    if len > 0 {
        v[len - 1] = std::hint::black_box(0.0);
    }
    v
}

struct EpochState {
    epoch: u64,
    len: usize,
    own_start: usize,
    own_len: usize,
    own_nb: usize,
    /// Contributions received per owned block (including our own).
    counts: Vec<usize>,
    /// Per owned block: pooled accumulator, created only once a second
    /// nonzero contribution arrives (it then holds the running sum).
    accs: Vec<Option<Acc>>,
    /// Per owned block without an accumulator: whether `result` holds the
    /// (single, exact) nonzero contribution seen so far.
    res_nz: Vec<bool>,
    own_final: usize,
    foreign_nb: usize,
    ag_recv: usize,
    submitted: bool,
    /// Zero-allocated reduced output, filled in place.
    result: Vec<f32>,
}

impl EpochState {
    fn new(epoch: u64, me: usize, nw: usize, len: usize, spare: &mut Vec<f32>) -> Self {
        let own_start = range_start(len, nw, me);
        let own_len = range_start(len, nw, me + 1) - own_start;
        let own_nb = nblocks(own_len);
        let mut foreign_nb = 0;
        for j in 0..nw {
            if j != me {
                foreign_nb += nblocks(range_start(len, nw, j + 1) - range_start(len, nw, j));
            }
        }
        Self {
            epoch,
            len,
            own_start,
            own_len,
            own_nb,
            counts: vec![0; own_nb],
            accs: (0..own_nb).map(|_| None).collect(),
            res_nz: vec![false; own_nb],
            own_final: 0,
            foreign_nb,
            ag_recv: 0,
            submitted: false,
            result: take_zeroed(spare, len),
        }
    }

    fn is_complete(&self) -> bool {
        self.submitted && self.own_final == self.own_nb && self.ag_recv == self.foreign_nb
    }
}

/// Finalize owned block `b` and broadcast it. Unless an accumulator is still
/// pending (last contribution was all-zero), `result` already holds the sum.
/// `pre` is the nonzero count when the final pass already wrote the dense
/// all-gather body into the encode buffer.
fn finalize_block(
    st: &mut EpochState,
    b: usize,
    me: usize,
    nw: usize,
    pre: Option<usize>,
    tx: &mut Tx,
    ctx: &mut dyn NodeCtx,
) {
    let s = b * BLOCK;
    let e = (s + BLOCK).min(st.own_len);
    let gs = st.own_start + s;
    let ge = st.own_start + e;
    if let Some(mut acc) = st.accs[b].take() {
        acc.write_back(&mut st.result[gs..ge]);
        acc.reset();
        tx.pool.push(acc);
        st.res_nz[b] = true;
    }
    st.own_final += 1;
    if nw < 2 {
        return;
    }
    if st.res_nz[b] {
        let data = &st.result[gs..ge];
        match pre {
            Some(nnz) => tx.enc.encode_prefilled(KIND_AG, st.epoch, st.len, gs, data, nnz),
            None => tx.enc.encode(KIND_AG, st.epoch, st.len, gs, data),
        }
    } else {
        // Every contribution was all-zero; the output block is already zero.
        tx.enc.zero(KIND_AG, st.epoch, st.len, gs, e - s);
    }
    for k in 1..nw {
        send_msg(&mut tx.use_tcp, ctx, (me + k) % nw, tx.enc.msg());
    }
}

/// One contribution to an owned block.
enum Contrib<'a> {
    /// All-zero contribution (nothing to add).
    Zero,
    /// Our own slice of the submitted tensor.
    F32(&'a [f32]),
    /// Dense little-endian f32 wire body.
    Le(&'a [u8]),
    /// Sparse-encoded wire body.
    Sparse(&'a Hdr, &'a [u8]),
}

fn le_f32(q: &[u8]) -> f32 {
    f32::from_le_bytes([q[0], q[1], q[2], q[3]])
}

/// `res = c` (the output block is still all-zero).
fn op_store(res: &mut [f32], c: &Contrib) {
    match c {
        Contrib::Zero => {}
        Contrib::F32(x) => res.copy_from_slice(x),
        Contrib::Le(body) => {
            for (r, q) in res.iter_mut().zip(body.chunks_exact(4)) {
                *r = le_f32(q);
            }
        }
        // Absent elements may be visited with 0.0, which is harmless.
        Contrib::Sparse(h, body) => visit_any(h, body, |i, v| res[i] = v),
    }
}

/// `res = res + c` with a single rounding (res holds the only other term).
fn op_add_res(res: &mut [f32], c: &Contrib) {
    fn go<I: Iterator<Item = f32>>(res: &mut [f32], it: I) {
        for (r, v) in res.iter_mut().zip(it) {
            *r = (*r as f64 + v as f64) as f32;
        }
    }
    match c {
        Contrib::Zero => {}
        Contrib::F32(x) => go(res, x.iter().copied()),
        Contrib::Le(body) => go(res, body.chunks_exact(4).map(le_f32)),
        Contrib::Sparse(h, body) => {
            visit_any(h, body, |i, v| res[i] = (res[i] as f64 + v as f64) as f32)
        }
    }
}

/// `acc += c` for a sparse body; only touched groups are initialised unless
/// most groups would be touched anyway (then a vectorised full init is
/// cheaper than branchy per-group initialisation).
fn acc_add_sparse(acc: &mut Acc, res: &[f32], h: &Hdr, body: &[u8]) {
    if acc.full || is_densish(h) || h.nnz * G >= h.n {
        acc.make_full(res);
        let v = &mut acc.v;
        visit_any(h, body, |i, x| v[i] += x as f64);
    } else {
        visit_sparse(h, body, |i, x| acc.add_at(res, i, x));
    }
}

/// `acc = res + c` for a freshly reset accumulator.
fn acc_start(acc: &mut Acc, res: &[f32], c: &Contrib) {
    fn go<I: Iterator<Item = f32>>(acc: &mut Acc, res: &[f32], it: I) {
        for ((a, r), x) in acc.v.iter_mut().zip(res).zip(it) {
            *a = *r as f64 + x as f64;
        }
        acc.full = true;
    }
    match c {
        Contrib::Zero => {}
        Contrib::F32(x) => go(acc, res, x.iter().copied()),
        Contrib::Le(body) => go(acc, res, body.chunks_exact(4).map(le_f32)),
        Contrib::Sparse(h, body) => acc_add_sparse(acc, res, h, body),
    }
}

/// `acc += c`.
fn acc_add(acc: &mut Acc, res: &[f32], c: &Contrib) {
    fn go<I: Iterator<Item = f32>>(acc: &mut Acc, res: &[f32], it: I) {
        acc.make_full(res);
        for (a, x) in acc.v.iter_mut().zip(it) {
            *a += x as f64;
        }
    }
    match c {
        Contrib::Zero => {}
        Contrib::F32(x) => go(acc, res, x.iter().copied()),
        Contrib::Le(body) => go(acc, res, body.chunks_exact(4).map(le_f32)),
        Contrib::Sparse(h, body) => acc_add_sparse(acc, res, h, body),
    }
}

/// `res = acc + c` (last contribution).
fn acc_final(acc: &mut Acc, res: &mut [f32], c: &Contrib) {
    fn go<I: Iterator<Item = f32>>(acc: &mut Acc, res: &mut [f32], it: I) {
        acc.make_full(res);
        for ((r, a), x) in res.iter_mut().zip(&acc.v).zip(it) {
            *r = (*a + x as f64) as f32;
        }
    }
    match c {
        Contrib::Zero => acc.write_back(res),
        Contrib::F32(x) => go(acc, res, x.iter().copied()),
        Contrib::Le(body) => go(acc, res, body.chunks_exact(4).map(le_f32)),
        Contrib::Sparse(h, body) => {
            acc_add_sparse(acc, res, h, body);
            acc.write_back(res);
        }
    }
}

/// `res = acc + x` for a dense last contribution, also writing the result as
/// little-endian f32 into `out` (fusing the all-gather dense encode into the
/// final pass); returns the result's nonzero count.
fn acc_final_dense<I: Iterator<Item = f32>>(
    acc: &mut Acc,
    res: &mut [f32],
    out: &mut [u8],
    it: I,
) -> usize {
    acc.make_full(res);
    let mut cnt = 0u32;
    for (((r, a), x), o) in res
        .iter_mut()
        .zip(&acc.v)
        .zip(it)
        .zip(out.chunks_exact_mut(4))
    {
        let v = (*a + x as f64) as f32;
        *r = v;
        o.copy_from_slice(&v.to_le_bytes());
        cnt += nzf(v);
    }
    cnt as usize
}

/// Fold one contribution into owned block `b`, finalizing it when complete.
///
/// The first nonzero contribution is stored straight into the zeroed output;
/// only a second one starts a pooled (cache-hot) f64 accumulator, and the last
/// contribution writes the f32 output directly. Disjoint / sparse / own-only
/// blocks therefore never touch an accumulator at all.
fn contribute(
    st: &mut EpochState,
    b: usize,
    c: Contrib,
    me: usize,
    nw: usize,
    tx: &mut Tx,
    ctx: &mut dyn NodeCtx,
) {
    let off = b * BLOCK;
    let n = BLOCK.min(st.own_len - off);
    let gs = st.own_start + off;
    let last = st.counts[b] + 1 == nw;
    let mut pre = None;
    if !matches!(c, Contrib::Zero) {
        let res = &mut st.result[gs..gs + n];
        if let Some(mut acc) = st.accs[b].take() {
            if last {
                let fuse = nw >= 2 && tx.enc.dense_hint[KIND_AG as usize];
                let out = &mut tx.enc.buf[HDR..HDR + 4 * n];
                match (&c, fuse) {
                    (Contrib::F32(x), true) => {
                        pre = Some(acc_final_dense(&mut acc, res, out, x.iter().copied()));
                    }
                    (Contrib::Le(body), true) => {
                        let it = body.chunks_exact(4).map(le_f32);
                        pre = Some(acc_final_dense(&mut acc, res, out, it));
                    }
                    _ => acc_final(&mut acc, res, &c),
                }
                acc.reset();
                tx.pool.push(acc);
            } else {
                acc_add(&mut acc, res, &c);
                st.accs[b] = Some(acc);
            }
        } else if !st.res_nz[b] {
            op_store(res, &c);
            st.res_nz[b] = true;
        } else if last {
            op_add_res(res, &c);
        } else {
            let mut acc = tx.pool.pop().unwrap_or_else(Acc::new);
            acc_start(&mut acc, res, &c);
            st.accs[b] = Some(acc);
        }
    }
    st.counts[b] += 1;
    if last {
        finalize_block(st, b, me, nw, pre, tx, ctx);
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_rs(
    st: &mut EpochState,
    h: &Hdr,
    body: &[u8],
    me: usize,
    nw: usize,
    tx: &mut Tx,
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
    let c = match h.enc {
        ENC_ZERO => Contrib::Zero,
        ENC_DENSE => Contrib::Le(body),
        _ => Contrib::Sparse(h, body),
    };
    contribute(st, b, c, me, nw, tx, ctx);
}

fn apply_ag(st: &mut EpochState, h: &Hdr, body: &[u8]) {
    let os = st.own_start;
    let oe = st.own_start + st.own_len;
    if st.own_len > 0 && h.start < oe && h.start + h.n > os {
        return;
    }
    let tgt = &mut st.result[h.start..h.start + h.n];
    match h.enc {
        ENC_ZERO => {}
        ENC_DENSE => {
            for (r, c) in tgt.iter_mut().zip(body.chunks_exact(4)) {
                *r = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        // Output was zero-allocated and each block arrives exactly once.
        _ => visit_any(h, body, |i, v| tgt[i] = v),
    }
    st.ag_recv += 1;
}

struct Worker {
    me: usize,
    nw: usize,
    epochs: BTreeMap<u64, EpochState>,
    done: BTreeSet<u64>,
    tx: Tx,
    tcp_bufs: HashMap<NodeId, Vec<u8>>,
    /// Pre-faulted zeroed output buffer for the next epoch (empty if none).
    spare: Vec<f32>,
    /// Tensor length of the most recently completed epoch.
    last_len: usize,
}

impl Worker {
    fn new(me: usize, nw: usize, thr: f64) -> Self {
        Self {
            me,
            nw,
            epochs: BTreeMap::new(),
            done: BTreeSet::new(),
            tx: Tx {
                use_tcp: false,
                enc: Enc::new(thr),
                pool: Vec::new(),
            },
            tcp_bufs: HashMap::new(),
            spare: Vec::new(),
            last_len: 0,
        }
    }

    fn try_complete(&mut self, epoch: u64, ctx: &mut dyn NodeCtx) {
        let ready = match self.epochs.get(&epoch) {
            Some(st) => st.is_complete(),
            None => false,
        };
        if ready {
            if let Some(mut st) = self.epochs.remove(&epoch) {
                // Recycle any accumulators still attached (none in normal runs).
                for mut acc in st.accs.iter_mut().filter_map(Option::take) {
                    acc.reset();
                    self.tx.pool.push(acc);
                }
                self.done.insert(epoch);
                self.last_len = st.len;
                ctx.complete_epoch(epoch, std::mem::take(&mut st.result));
                // Prepare the next epoch's output buffer once we are idle.
                ctx.set_timer(TIMER_PREFAULT, 1);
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
        let spare = &mut self.spare;
        let st = self
            .epochs
            .entry(h.epoch)
            .or_insert_with(|| EpochState::new(h.epoch, me, nw, h.total, spare));
        if st.len != h.total {
            return;
        }
        let body = &payload[HDR..];
        match h.kind {
            KIND_RS => apply_rs(st, &h, body, me, nw, &mut self.tx, ctx),
            KIND_AG => apply_ag(st, &h, body),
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
        {
            let spare = &mut self.spare;
            let st = self
                .epochs
                .entry(epoch)
                .or_insert_with(|| EpochState::new(epoch, me, nw, len, &mut *spare));
            if st.len != len {
                *st = EpochState::new(epoch, me, nw, len, spare);
            }
            if st.submitted {
                return;
            }
            st.submitted = true;

            // Reduce-scatter: stream our contribution for every other owner,
            // block-interleaved across owners, encoded straight from `tensor`.
            let max_nb = (0..nw)
                .map(|j| nblocks(range_start(len, nw, j + 1) - range_start(len, nw, j)))
                .max()
                .unwrap_or(0);
            for b in 0..max_nb {
                for k in 1..nw {
                    let j = (me + k) % nw;
                    let js = range_start(len, nw, j);
                    let je = range_start(len, nw, j + 1);
                    let s = js + b * BLOCK;
                    if s >= je {
                        continue;
                    }
                    let e = (s + BLOCK).min(je);
                    self.tx.enc.encode(KIND_RS, epoch, len, s, &tensor[s..e]);
                    send_msg(&mut self.tx.use_tcp, ctx, j, self.tx.enc.msg());
                }
            }

            // Fold in our own contribution for the owned slice. In the usual
            // case (first contribution) this is a single fused copy + test.
            let os = st.own_start;
            let mut own_dense = true;
            for b in 0..st.own_nb {
                let s = os + b * BLOCK;
                let e = (s + BLOCK).min(os + st.own_len);
                let x = &tensor[s..e];
                if st.accs[b].is_none() && !st.res_nz[b] {
                    if store_own(&mut st.result[s..e], x, &mut own_dense) {
                        st.res_nz[b] = true;
                    }
                    st.counts[b] += 1;
                    if st.counts[b] == nw {
                        finalize_block(st, b, me, nw, None, &mut self.tx, ctx);
                    }
                } else {
                    contribute(st, b, Contrib::F32(x), me, nw, &mut self.tx, ctx);
                }
            }
        }
        self.try_complete(epoch, ctx);
    }

    fn on_net_event(&mut self, event: &NetEvent, ctx: &mut dyn NodeCtx) {
        match event {
            NetEvent::RdmaSendRecv { payload, .. } => self.handle_msg(payload, ctx),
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
                    self.handle_msg(&f, ctx);
                }
            }
            _ => {}
        }
    }

    fn on_timer(&mut self, timer_id: u64, _ctx: &mut dyn NodeCtx) {
        // Only while idle: if the next epoch already started, its output buffer
        // exists and pre-faulting now would just delay it.
        if timer_id == TIMER_PREFAULT
            && self.epochs.is_empty()
            && self.spare.len() != self.last_len
            && self.last_len >= 4 * PAGE
        {
            self.spare = Vec::new();
            self.spare = prefaulted_zeroed(self.last_len);
        }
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
