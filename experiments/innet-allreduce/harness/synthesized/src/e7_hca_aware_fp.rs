//! Writable interior crate for Experiment E7 (`InNetAllReduce`).
//!
//! Design: peer-to-peer sharded AllReduce over lossless RDMA RC two-sided SENDs.
//!
//! * Reduce-scatter: worker `w` owns shard `w` of the tensor. Every worker streams
//!   its slice of shard `d` to owner `d`; the owner accumulates in `f64`.
//! * All-gather: once an owner has every contribution, it streams its reduced
//!   shard back to every peer.
//! * Every block is adaptively encoded (all-zero / dense / bitmap / index list),
//!   and block extents grow until the encoded payload reaches ~64 KiB, so sparse
//!   tensors cost proportionally fewer bytes and fewer WQEs.
//! * Receivers count covered elements (not blocks), so blocking may adapt freely.
//! * Credit-based flow control (cumulative byte/message acks) bounds in-flight data
//!   per receiver well below the NIC ingress headroom and RX ring depth.
//! * Epoch state is keyed by epoch id; early messages for a future epoch are
//!   buffered and finished epochs are tombstoned, so epochs never mix.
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

/// Data header: type, phase, enc, pad, epoch u64, total_len u64, start u64, count u32.
const HDR: usize = 32;
/// Target encoded payload per message.
const TARGET_PAYLOAD: usize = 64 * 1024;
/// Upper bound on elements covered by a single (e.g. all-zero) block.
const MAX_BLOCK_ELEMS: usize = 1 << 20;
/// Max unacked messages per destination QP (below TX_DEPTH=64, RX_DEPTH=128).
const MAX_INFLIGHT_MSGS: u64 = 48;
/// Total in-flight bytes allowed toward one receiver (below ~4 MiB ingress headroom).
const INGRESS_BUDGET: u64 = 3 * 1024 * 1024;
const MIN_WINDOW: u64 = 128 * 1024;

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
        "p2p_sparse_rs_ag"
    }

    fn create_worker(&self, worker_id: usize, cfg: &ClusterConfig) -> Box<dyn WorkerNode> {
        Box::new(Worker::new(worker_id, cfg.num_workers.max(1)))
    }

    fn create_aggregator(&self, _agg_id: usize, _cfg: &ClusterConfig) -> Box<dyn AggregatorNode> {
        Box::new(IdleAggregator)
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn shard_bounds(len: usize, n: usize, j: usize) -> (usize, usize) {
    let l = len as u128;
    let n = n as u128;
    let j = j as u128;
    ((l * j / n) as usize, (l * (j + 1) / n) as usize)
}

fn rd_u32(p: &[u8], k: usize) -> u32 {
    u32::from_le_bytes([p[k], p[k + 1], p[k + 2], p[k + 3]])
}

fn rd_f32(p: &[u8], k: usize) -> f32 {
    f32::from_le_bytes([p[k], p[k + 1], p[k + 2], p[k + 3]])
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

fn best_size(c: usize, nnz: usize) -> usize {
    if nnz == 0 {
        return 0;
    }
    let dense = 4 * c;
    let bitmap = (c + 7) / 8 + 4 * nnz;
    let index = 8 * nnz;
    dense.min(bitmap).min(index)
}

/// Encode a prefix of `data` (starting at absolute element `start`) into one message.
/// Returns the message bytes and the number of elements covered (>= 1).
fn encode_block(epoch: u64, phase: u8, total_len: usize, start: usize, data: &[f32]) -> (Vec<u8>, usize) {
    let mut c = 0usize;
    let mut nnz = 0usize;
    while c < data.len() && c < MAX_BLOCK_ELEMS {
        if data[c] != 0.0 {
            nnz += 1;
        }
        c += 1;
        if best_size(c, nnz) >= TARGET_PAYLOAD {
            break;
        }
    }
    let dense = 4 * c;
    let bitmap = (c + 7) / 8 + 4 * nnz;
    let index = 8 * nnz;
    let (enc, size) = if nnz == 0 {
        (ENC_ZERO, 0)
    } else if dense <= bitmap && dense <= index {
        (ENC_DENSE, dense)
    } else if bitmap <= index {
        (ENC_BITMAP, bitmap)
    } else {
        (ENC_INDEX, index)
    };

    let mut buf = Vec::with_capacity(HDR + size);
    buf.push(MSG_DATA);
    buf.push(phase);
    buf.push(enc);
    buf.push(0);
    buf.extend_from_slice(&epoch.to_le_bytes());
    buf.extend_from_slice(&(total_len as u64).to_le_bytes());
    buf.extend_from_slice(&(start as u64).to_le_bytes());
    buf.extend_from_slice(&(c as u32).to_le_bytes());

    let block = &data[..c];
    match enc {
        ENC_DENSE => {
            for v in block {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        ENC_BITMAP => {
            let bm = buf.len();
            buf.resize(bm + (c + 7) / 8, 0);
            for (i, v) in block.iter().enumerate() {
                if *v != 0.0 {
                    buf[bm + i / 8] |= 1u8 << (i % 8);
                }
            }
            for v in block {
                if *v != 0.0 {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        ENC_INDEX => {
            for (i, v) in block.iter().enumerate() {
                if *v != 0.0 {
                    buf.extend_from_slice(&(i as u32).to_le_bytes());
                    buf.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        _ => {}
    }
    (buf, c)
}

/// Decode a block payload, invoking `f(local_index, value)` for each (possibly) nonzero value.
fn decode_block<F: FnMut(usize, f32)>(enc: u8, count: usize, p: &[u8], mut f: F) {
    match enc {
        ENC_DENSE => {
            let m = count.min(p.len() / 4);
            for i in 0..m {
                f(i, rd_f32(p, 4 * i));
            }
        }
        ENC_BITMAP => {
            let bm = (count + 7) / 8;
            if p.len() < bm {
                return;
            }
            let mut vi = bm;
            for i in 0..count {
                if (p[i / 8] >> (i % 8)) & 1 == 1 {
                    if vi + 4 > p.len() {
                        return;
                    }
                    f(i, rd_f32(p, vi));
                    vi += 4;
                }
            }
        }
        ENC_INDEX => {
            let mut k = 0;
            while k + 8 <= p.len() {
                let i = rd_u32(p, k) as usize;
                if i < count {
                    f(i, rd_f32(p, k + 4));
                }
                k += 8;
            }
        }
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// Worker
// ---------------------------------------------------------------------------

struct Epoch {
    len: usize,
    submitted: bool,
    /// Own input tensor (kept until all reduce-scatter sends are generated).
    tensor: Vec<f32>,
    /// f64 accumulator for this worker's own shard.
    acc: Vec<f64>,
    rs_got: usize,
    reduced: bool,
    my_red: Vec<f32>,
    result: Vec<f32>,
    ag_got: usize,
    completed: bool,
    /// Per destination: next absolute element of shard `d` to send (reduce-scatter).
    rs_cur: Vec<usize>,
    /// Per destination: next absolute element of own shard to send (all-gather).
    ag_cur: Vec<usize>,
}

impl Epoch {
    fn new(len: usize, n: usize, me: usize) -> Self {
        let (ms, mend) = shard_bounds(len, n, me);
        Epoch {
            len,
            submitted: false,
            tensor: Vec::new(),
            acc: vec![0.0; mend - ms],
            rs_got: 0,
            reduced: false,
            my_red: Vec::new(),
            result: vec![0.0; len],
            ag_got: 0,
            completed: false,
            rs_cur: (0..n).map(|d| shard_bounds(len, n, d).0).collect(),
            ag_cur: vec![ms; n],
        }
    }
}

struct Worker {
    me: usize,
    n: usize,
    window_bytes: u64,
    ack_bytes_thresh: u64,
    ack_msgs_thresh: u64,
    epochs: BTreeMap<u64, Epoch>,
    done: BTreeSet<u64>,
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
    fn new(me: usize, n: usize) -> Self {
        let peers = (n.max(2) - 1) as u64;
        let window_bytes = (INGRESS_BUDGET / peers).max(MIN_WINDOW);
        Worker {
            me,
            n,
            window_bytes,
            ack_bytes_thresh: window_bytes / 4,
            ack_msgs_thresh: MAX_INFLIGHT_MSGS / 4,
            epochs: BTreeMap::new(),
            done: BTreeSet::new(),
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

    /// Produce the next message destined to worker `d`, oldest epoch first.
    fn next_msg(&mut self, d: usize) -> Option<Vec<u8>> {
        let n = self.n;
        let me = self.me;
        for (&e, ep) in self.epochs.iter_mut() {
            if ep.submitted && !ep.completed {
                let (_, end) = shard_bounds(ep.len, n, d);
                let cur = ep.rs_cur[d];
                if cur < end {
                    let (buf, c) = encode_block(e, PHASE_RS, ep.len, cur, &ep.tensor[cur..end]);
                    ep.rs_cur[d] = cur + c;
                    return Some(buf);
                }
            }
            if ep.reduced {
                let (ms, mend) = shard_bounds(ep.len, n, me);
                let cur = ep.ag_cur[d];
                if cur < mend {
                    let (buf, c) =
                        encode_block(e, PHASE_AG, ep.len, cur, &ep.my_red[cur - ms..mend - ms]);
                    ep.ag_cur[d] = cur + c;
                    return Some(buf);
                }
            }
        }
        None
    }

    fn pump(&mut self, ctx: &mut dyn NodeCtx) {
        if self.n > 1 {
            loop {
                let mut progressed = false;
                for k in 0..self.n {
                    let d = (self.rr + k) % self.n;
                    if d == self.me {
                        continue;
                    }
                    if self.sent_bytes[d] - self.acked_bytes[d] >= self.window_bytes
                        || self.sent_msgs[d] - self.acked_msgs[d] >= MAX_INFLIGHT_MSGS
                    {
                        continue;
                    }
                    if let Some(buf) = self.next_msg(d) {
                        self.sent_bytes[d] += buf.len() as u64;
                        self.sent_msgs[d] += 1;
                        let _ = ctx.rdma_send(NodeId::Worker(d), &buf, 0);
                        progressed = true;
                    }
                }
                self.rr = (self.rr + 1) % self.n;
                if !progressed {
                    break;
                }
            }
        }
        self.cleanup();
    }

    fn cleanup(&mut self) {
        let n = self.n;
        let me = self.me;
        self.epochs.retain(|_, ep| {
            if !ep.completed {
                return true;
            }
            let (_, mend) = shard_bounds(ep.len, n, me);
            (0..n).any(|d| d != me && ep.ag_cur[d] < mend)
        });
    }

    fn progress(&mut self, epoch: u64, ctx: &mut dyn NodeCtx) {
        let n = self.n;
        let me = self.me;
        let ep = match self.epochs.get_mut(&epoch) {
            Some(e) => e,
            None => return,
        };
        let (ms, mend) = shard_bounds(ep.len, n, me);
        let my_len = mend - ms;
        if ep.submitted && !ep.reduced && ep.rs_got >= (n - 1) * my_len {
            let red: Vec<f32> = ep.acc.iter().map(|&x| x as f32).collect();
            ep.result[ms..mend].copy_from_slice(&red);
            ep.my_red = red;
            ep.acc = Vec::new();
            ep.reduced = true;
        }
        if ep.reduced && !ep.completed && ep.ag_got >= ep.len - my_len {
            ep.completed = true;
            for d in 0..n {
                ep.rs_cur[d] = shard_bounds(ep.len, n, d).1;
            }
            ep.tensor = Vec::new();
            let result = std::mem::take(&mut ep.result);
            self.done.insert(epoch);
            ctx.complete_epoch(epoch, result);
        }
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

    fn handle_data(&mut self, payload: &[u8], ctx: &mut dyn NodeCtx) {
        if payload.len() < HDR {
            return;
        }
        let phase = payload[1];
        let enc = payload[2];
        let epoch = rd_u64(payload, 4);
        let total = rd_u64(payload, 12) as usize;
        let start = rd_u64(payload, 20) as usize;
        let count = rd_u32(payload, 28) as usize;
        if self.done.contains(&epoch) {
            return;
        }
        let n = self.n;
        let me = self.me;
        let ep = self
            .epochs
            .entry(epoch)
            .or_insert_with(|| Epoch::new(total, n, me));
        if ep.len != total {
            return;
        }
        let body = &payload[HDR..];
        let (ms, mend) = shard_bounds(ep.len, n, me);
        match phase {
            PHASE_RS => {
                if ep.reduced || start < ms || start + count > mend {
                    return;
                }
                let off = start - ms;
                let acc = &mut ep.acc;
                decode_block(enc, count, body, |i, v| acc[off + i] += v as f64);
                ep.rs_got += count;
            }
            PHASE_AG => {
                if ep.completed || start + count > ep.len {
                    return;
                }
                let res = &mut ep.result;
                decode_block(enc, count, body, |i, v| res[start + i] = v);
                ep.ag_got += count;
            }
            _ => return,
        }
        self.progress(epoch, ctx);
        self.pump(ctx);
    }
}

impl WorkerNode for Worker {
    fn on_submit(&mut self, epoch: u64, tensor: &[f32], ctx: &mut dyn NodeCtx) {
        if self.done.contains(&epoch) {
            return;
        }
        let n = self.n;
        let me = self.me;
        let ep = self
            .epochs
            .entry(epoch)
            .or_insert_with(|| Epoch::new(tensor.len(), n, me));
        if ep.len != tensor.len() || ep.submitted {
            return;
        }
        ep.submitted = true;
        ep.tensor = tensor.to_vec();
        let (ms, mend) = shard_bounds(ep.len, n, me);
        for (a, v) in ep.acc.iter_mut().zip(&tensor[ms..mend]) {
            *a += *v as f64;
        }
        self.progress(epoch, ctx);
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
                    self.handle_data(payload, ctx);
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
