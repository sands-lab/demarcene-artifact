//! Writable interior crate for Experiment E7 (`InNetAllReduce`).
//!
//! Design: direct worker-to-worker reduce-scatter + all-gather over lossless,
//! FIFO RDMA RC two-sided SENDs (with a length-framed TCP fallback), using
//! per-block adaptive encoding (zero / dense / bitmap / COO / runs).
//!
//! Each worker owns a contiguous ~1/N slice of the tensor. Workers stream their
//! contribution for every owner slice in fixed-size blocks (interleaved across
//! owners so all owners make progress together). Owners accumulate in f64 and,
//! as soon as a block has all N contributions, broadcast the reduced block to
//! every other worker. Per-worker wire volume is 2*(N-1)/N*S dense (the ring
//! lower bound) and much less for sparse data, in a single network hop each way.
//!
//! Transmission of the local contribution is chunked across timer callbacks so
//! the NIC starts sending while the CPU is still encoding later blocks.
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

const KIND_RS: u8 = 1;
const KIND_AG: u8 = 2;

const ENC_ZERO: u8 = 0;
const ENC_DENSE: u8 = 1;
const ENC_BITMAP: u8 = 2;
const ENC_COO: u8 = 3;
const ENC_RUNS: u8 = 4;

const PUMP_TIMER: u64 = 1;
/// Blocks of local contribution encoded and posted per callback.
const PUMP_BLOCKS: usize = 4;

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
        Box::new(Worker::new(worker_id, cfg.num_workers.max(1)))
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

fn put_run(rr: &mut [u8], r: &mut usize, start: usize, len: usize) {
    rr[*r..*r + 2].copy_from_slice(&(start as u16).to_le_bytes());
    rr[*r + 2..*r + 4].copy_from_slice(&((len - 1) as u16).to_le_bytes());
    *r += 4;
}

/// Encode one block, picking the smallest of the available encodings.
/// The dense image is written in the same pass that counts nonzeros/runs.
fn encode(kind: u8, epoch: u64, total: usize, start: usize, data: &[f32]) -> Vec<u8> {
    let n = data.len();
    let mut buf = vec![0u8; HDR + 4 * n];
    let mut nnz = 0usize;
    let mut runs = 0usize;
    let mut prev = 0usize;
    for (dst, &x) in buf[HDR..].chunks_exact_mut(4).zip(data) {
        dst.copy_from_slice(&x.to_le_bytes());
        let nz = (x != 0.0) as usize;
        nnz += nz;
        runs += nz & (prev ^ 1);
        prev = nz;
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
    match enc {
        ENC_ZERO => buf.truncate(HDR),
        ENC_BITMAP => {
            buf.truncate(HDR);
            buf.resize(HDR + best, 0);
            let (bits, vals) = buf[HDR..].split_at_mut(bm);
            let mut k = 0;
            for (i, &x) in data.iter().enumerate() {
                if x != 0.0 {
                    bits[i >> 3] |= 1u8 << (i & 7);
                    vals[k..k + 4].copy_from_slice(&x.to_le_bytes());
                    k += 4;
                }
            }
        }
        ENC_COO => {
            buf.truncate(HDR);
            for (i, &x) in data.iter().enumerate() {
                if x != 0.0 {
                    buf.extend_from_slice(&(i as u16).to_le_bytes());
                    buf.extend_from_slice(&x.to_le_bytes());
                }
            }
        }
        ENC_RUNS => {
            buf.truncate(HDR);
            buf.resize(HDR + best, 0);
            let (rr, vals) = buf[HDR..].split_at_mut(4 * runs);
            let mut r = 0;
            let mut k = 0;
            let mut run_start = 0usize;
            let mut in_run = false;
            for (i, &x) in data.iter().enumerate() {
                if x != 0.0 {
                    if !in_run {
                        in_run = true;
                        run_start = i;
                    }
                    vals[k..k + 4].copy_from_slice(&x.to_le_bytes());
                    k += 4;
                } else if in_run {
                    in_run = false;
                    put_run(rr, &mut r, run_start, i - run_start);
                }
            }
            if in_run {
                put_run(rr, &mut r, run_start, n - run_start);
            }
        }
        _ => {}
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
            for (bi, &byte) in bits.iter().enumerate() {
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
// Worker
// ---------------------------------------------------------------------------

struct EpochState {
    epoch: u64,
    len: usize,
    own_start: usize,
    own_len: usize,
    own_nb: usize,
    /// f64 accumulator for the owned slice.
    acc: Vec<f64>,
    /// Contributions received per owned block (including our own).
    counts: Vec<usize>,
    own_final: usize,
    foreign_nb: usize,
    ag_recv: usize,
    /// Local tensor copy; becomes the reduced output in place.
    result: Option<Vec<f32>>,
    /// All-gather messages that arrived before our own submit.
    pending_ag: Vec<Vec<u8>>,
    rs_cursor: usize,
    rs_total: usize,
}

impl EpochState {
    fn new(epoch: u64, me: usize, nw: usize, len: usize) -> Self {
        let own_start = range_start(len, nw, me);
        let own_len = range_start(len, nw, me + 1) - own_start;
        let own_nb = nblocks(own_len);
        let mut foreign_nb = 0;
        let mut max_nb = 0;
        for j in 0..nw {
            let nb = nblocks(range_start(len, nw, j + 1) - range_start(len, nw, j));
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
            acc: vec![0.0; own_len],
            counts: vec![0; own_nb],
            own_final: 0,
            foreign_nb,
            ag_recv: 0,
            result: None,
            pending_ag: Vec::new(),
            rs_cursor: 0,
            rs_total: max_nb * (nw - 1),
        }
    }

    fn is_complete(&self) -> bool {
        self.result.is_some()
            && self.own_final == self.own_nb
            && self.ag_recv == self.foreign_nb
            && self.rs_cursor >= self.rs_total
    }
}

fn finalize_block(
    st: &mut EpochState,
    b: usize,
    me: usize,
    nw: usize,
    use_tcp: &mut bool,
    ctx: &mut dyn NodeCtx,
) {
    let s = b * BLOCK;
    let e = (s + BLOCK).min(st.own_len);
    let gs = st.own_start + s;
    let ge = st.own_start + e;
    let res = match st.result.as_mut() {
        Some(r) => r,
        None => return,
    };
    for (r, a) in res[gs..ge].iter_mut().zip(&st.acc[s..e]) {
        *r = *a as f32;
    }
    let msg = encode(KIND_AG, st.epoch, st.len, gs, &res[gs..ge]);
    st.own_final += 1;
    for k in 1..nw {
        send_msg(use_tcp, ctx, (me + k) % nw, &msg);
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_rs(
    st: &mut EpochState,
    h: &Hdr,
    body: &[u8],
    me: usize,
    nw: usize,
    use_tcp: &mut bool,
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
    if h.n != BLOCK.min(st.own_len - off) {
        return;
    }
    {
        let acc = &mut st.acc[off..off + h.n];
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
    st.counts[b] += 1;
    if st.counts[b] == nw {
        finalize_block(st, b, me, nw, use_tcp, ctx);
    }
}

fn apply_ag(st: &mut EpochState, h: &Hdr, body: &[u8], payload: &[u8]) {
    let os = st.own_start;
    let oe = st.own_start + st.own_len;
    if st.own_len > 0 && h.start < oe && h.start + h.n > os {
        return;
    }
    let res = match st.result.as_mut() {
        Some(r) => r,
        None => {
            st.pending_ag.push(payload.to_vec());
            return;
        }
    };
    let tgt = &mut res[h.start..h.start + h.n];
    match h.enc {
        ENC_DENSE => {
            for (r, c) in tgt.iter_mut().zip(body.chunks_exact(4)) {
                *r = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        _ => {
            for r in tgt.iter_mut() {
                *r = 0.0;
            }
            visit_sparse(h, body, |i, v| tgt[i] = v);
        }
    }
    st.ag_recv += 1;
}

struct Worker {
    me: usize,
    nw: usize,
    epochs: BTreeMap<u64, EpochState>,
    done: BTreeSet<u64>,
    use_tcp: bool,
    tcp_bufs: HashMap<NodeId, Vec<u8>>,
}

impl Worker {
    fn new(me: usize, nw: usize) -> Self {
        Self {
            me,
            nw,
            epochs: BTreeMap::new(),
            done: BTreeSet::new(),
            use_tcp: false,
            tcp_bufs: HashMap::new(),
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
                self.done.insert(epoch);
                ctx.complete_epoch(epoch, reduced);
            }
        }
    }

    /// Encode and post up to `PUMP_BLOCKS` blocks of local contribution,
    /// interleaved across owners; re-arm the pump timer if work remains.
    fn pump(&mut self, ctx: &mut dyn NodeCtx) {
        let me = self.me;
        let nw = self.nw;
        let mut budget = PUMP_BLOCKS;
        let mut more = false;
        let keys: Vec<u64> = self.epochs.keys().copied().collect();
        for k in keys {
            if let Some(st) = self.epochs.get_mut(&k) {
                if let Some(res) = st.result.as_ref() {
                    while st.rs_cursor < st.rs_total {
                        if budget == 0 {
                            more = true;
                            break;
                        }
                        let c = st.rs_cursor;
                        st.rs_cursor += 1;
                        let b = c / (nw - 1);
                        let j = (me + 1 + c % (nw - 1)) % nw;
                        let js = range_start(st.len, nw, j);
                        let je = range_start(st.len, nw, j + 1);
                        let s = js + b * BLOCK;
                        if s >= je {
                            continue;
                        }
                        let e = (s + BLOCK).min(je);
                        let msg = encode(KIND_RS, k, st.len, s, &res[s..e]);
                        send_msg(&mut self.use_tcp, ctx, j, &msg);
                        budget -= 1;
                    }
                }
            }
            self.try_complete(k, ctx);
        }
        if more {
            ctx.set_timer(PUMP_TIMER, 1);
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
        let st = self
            .epochs
            .entry(h.epoch)
            .or_insert_with(|| EpochState::new(h.epoch, me, nw, h.total));
        if st.len != h.total {
            return;
        }
        let body = &payload[HDR..];
        match h.kind {
            KIND_RS => apply_rs(st, &h, body, me, nw, &mut self.use_tcp, ctx),
            KIND_AG => apply_ag(st, &h, body, payload),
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
        let pending = {
            let st = self
                .epochs
                .entry(epoch)
                .or_insert_with(|| EpochState::new(epoch, me, nw, tensor.len()));
            if st.len != tensor.len() {
                *st = EpochState::new(epoch, me, nw, tensor.len());
            }
            st.result = Some(tensor.to_vec());
            std::mem::take(&mut st.pending_ag)
        };

        // Get the NIC busy first, then fold in our own contribution.
        self.pump(ctx);

        if let Some(st) = self.epochs.get_mut(&epoch) {
            for b in 0..st.own_nb {
                let s = b * BLOCK;
                let e = (s + BLOCK).min(st.own_len);
                if let Some(res) = st.result.as_ref() {
                    let os = st.own_start;
                    for (a, &x) in st.acc[s..e].iter_mut().zip(&res[os + s..os + e]) {
                        *a += x as f64;
                    }
                }
                st.counts[b] += 1;
                if st.counts[b] == nw {
                    finalize_block(st, b, me, nw, &mut self.use_tcp, ctx);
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

    fn on_timer(&mut self, timer_id: u64, ctx: &mut dyn NodeCtx) {
        if timer_id == PUMP_TIMER {
            self.pump(ctx);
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
