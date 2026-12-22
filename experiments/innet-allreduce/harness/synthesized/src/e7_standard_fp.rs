//! Writable interior crate for Experiment E7 (`InNetAllReduce`).
//!
//! Design: peer-to-peer direct reduce-scatter + all-gather over lossless RDMA RC
//! two-sided SENDs (with a framed TCP fallback if RDMA SEND is ever rejected).
//!
//! * The tensor of length `S` is split into `N` contiguous shards; worker `j` owns
//!   shard `j`. Each shard is further split into fixed-size pieces.
//! * Reduce-scatter: every worker sends each piece of shard `j` to owner `j`.
//!   Pieces are interleaved across destinations so all owners progress together.
//! * As soon as an owner has all `N-1` remote contributions for a piece, it
//!   rounds its f64 accumulator to f32 and broadcasts the reduced piece
//!   (all-gather), overlapping both phases.
//! * Every piece is adaptively encoded as dense f32, bitmap + values, or
//!   varint-delta COO, whichever is smallest, so sparse / all-zero tensors cost
//!   almost no wire bytes or time.
//! * Every message carries its epoch; messages for not-yet-submitted epochs are
//!   buffered, messages for completed epochs are dropped.
//! * Aggregators are not used, so aggregator memory stays at zero.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use perimeter::{
    AggregatorNode, ClusterConfig, InNetAllReduceInterior, NetEvent, NodeCtx, NodeId, WorkerNode,
};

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
        "candidate"
    }

    fn create_worker(&self, worker_id: usize, cfg: &ClusterConfig) -> Box<dyn WorkerNode> {
        Box::new(Worker::new(worker_id, cfg.num_workers))
    }

    fn create_aggregator(&self, _agg_id: usize, _cfg: &ClusterConfig) -> Box<dyn AggregatorNode> {
        Box::new(IdleAggregator)
    }
}

// ---------------------------------------------------------------------------
// Wire format
// ---------------------------------------------------------------------------

/// Elements per piece (256 KiB when dense).
const PIECE_ELEMS: usize = 64 * 1024;
/// kind u8 | enc u8 | epoch u64 | total u64 | offset u64 | count u32
const HDR_LEN: usize = 30;

const KIND_RS: u8 = 0;
const KIND_AG: u8 = 1;

const ENC_DENSE: u8 = 0;
const ENC_BITMAP: u8 = 1;
const ENC_VARINT: u8 = 2;

fn shard_start(total: usize, n: usize, j: usize) -> usize {
    ((total as u128 * j as u128) / n as u128) as usize
}

fn shard_len(total: usize, n: usize, j: usize) -> usize {
    shard_start(total, n, j + 1) - shard_start(total, n, j)
}

fn ceil_div(a: usize, b: usize) -> usize {
    a / b + usize::from(a % b != 0)
}

fn npieces(len: usize) -> usize {
    ceil_div(len, PIECE_ELEMS)
}

fn varint_len(mut x: u64) -> usize {
    let mut l = 1;
    while x >= 0x80 {
        x >>= 7;
        l += 1;
    }
    l
}

fn put_varint(buf: &mut Vec<u8>, mut x: u64) {
    while x >= 0x80 {
        buf.push((x as u8) | 0x80);
        x >>= 7;
    }
    buf.push(x as u8);
}

fn get_varint(buf: &[u8], pos: &mut usize) -> Option<u64> {
    let mut x = 0u64;
    let mut shift = 0u32;
    loop {
        let b = *buf.get(*pos)?;
        *pos += 1;
        if shift >= 64 {
            return None;
        }
        x |= ((b & 0x7f) as u64) << shift;
        if b & 0x80 == 0 {
            return Some(x);
        }
        shift += 7;
    }
}

fn rd_u32(b: &[u8], p: usize) -> Option<u32> {
    let s = b.get(p..p + 4)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn rd_u64(b: &[u8], p: usize) -> Option<u64> {
    let s = b.get(p..p + 8)?;
    let mut a = [0u8; 8];
    a.copy_from_slice(s);
    Some(u64::from_le_bytes(a))
}

fn rd_f32(b: &[u8], p: usize) -> Option<f32> {
    rd_u32(b, p).map(f32::from_bits)
}

/// Encode one piece of values with the smallest of the three encodings.
fn encode_msg(kind: u8, epoch: u64, total: usize, offset: usize, vals: &[f32]) -> Vec<u8> {
    let n = vals.len();
    let mut nnz = 0usize;
    let mut gap_bytes = 0usize;
    let mut next = 0usize;
    for (i, &v) in vals.iter().enumerate() {
        if v != 0.0 {
            nnz += 1;
            gap_bytes += varint_len((i - next) as u64);
            next = i + 1;
        }
    }
    let dense = 4 * n;
    let bitmap = ceil_div(n, 8) + 4 * nnz;
    let varint = 4 + gap_bytes + 4 * nnz;
    let (enc, body) = if varint <= bitmap && varint < dense {
        (ENC_VARINT, varint)
    } else if bitmap < dense {
        (ENC_BITMAP, bitmap)
    } else {
        (ENC_DENSE, dense)
    };

    let mut buf = Vec::with_capacity(HDR_LEN + body);
    buf.push(kind);
    buf.push(enc);
    buf.extend_from_slice(&epoch.to_le_bytes());
    buf.extend_from_slice(&(total as u64).to_le_bytes());
    buf.extend_from_slice(&(offset as u64).to_le_bytes());
    buf.extend_from_slice(&(n as u32).to_le_bytes());
    match enc {
        ENC_DENSE => {
            for v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        ENC_BITMAP => {
            let start = buf.len();
            buf.resize(start + ceil_div(n, 8), 0);
            for (i, &v) in vals.iter().enumerate() {
                if v != 0.0 {
                    buf[start + i / 8] |= 1u8 << (i % 8);
                }
            }
            for &v in vals {
                if v != 0.0 {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        _ => {
            buf.extend_from_slice(&(nnz as u32).to_le_bytes());
            let mut next = 0usize;
            for (i, &v) in vals.iter().enumerate() {
                if v != 0.0 {
                    put_varint(&mut buf, (i - next) as u64);
                    buf.extend_from_slice(&v.to_le_bytes());
                    next = i + 1;
                }
            }
        }
    }
    buf
}

struct Msg<'a> {
    kind: u8,
    enc: u8,
    epoch: u64,
    total: usize,
    offset: usize,
    count: usize,
    body: &'a [u8],
}

fn parse(buf: &[u8]) -> Option<Msg<'_>> {
    if buf.len() < HDR_LEN {
        return None;
    }
    Some(Msg {
        kind: buf[0],
        enc: buf[1],
        epoch: rd_u64(buf, 2)?,
        total: rd_u64(buf, 10)? as usize,
        offset: rd_u64(buf, 18)? as usize,
        count: rd_u32(buf, 26)? as usize,
        body: &buf[HDR_LEN..],
    })
}

/// Decode a piece body, invoking `f(i, v)` for every (possibly) non-zero element
/// with `i < count`. Returns false on malformed input.
fn decode_body(enc: u8, count: usize, body: &[u8], mut f: impl FnMut(usize, f32)) -> bool {
    match enc {
        ENC_DENSE => {
            if body.len() != 4 * count {
                return false;
            }
            for (i, c) in body.chunks_exact(4).enumerate() {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                if v != 0.0 {
                    f(i, v);
                }
            }
            true
        }
        ENC_BITMAP => {
            let bm = ceil_div(count, 8);
            if body.len() < bm {
                return false;
            }
            let mut p = bm;
            for i in 0..count {
                if body[i / 8] & (1u8 << (i % 8)) != 0 {
                    match rd_f32(body, p) {
                        Some(v) => f(i, v),
                        None => return false,
                    }
                    p += 4;
                }
            }
            true
        }
        ENC_VARINT => {
            let nnz = match rd_u32(body, 0) {
                Some(x) => x as usize,
                None => return false,
            };
            let mut p = 4usize;
            let mut next = 0usize;
            for _ in 0..nnz {
                let gap = match get_varint(body, &mut p) {
                    Some(g) => g as usize,
                    None => return false,
                };
                let i = match next.checked_add(gap) {
                    Some(i) if i < count => i,
                    _ => return false,
                };
                let v = match rd_f32(body, p) {
                    Some(v) => v,
                    None => return false,
                };
                p += 4;
                f(i, v);
                next = i + 1;
            }
            true
        }
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Worker
// ---------------------------------------------------------------------------

struct EpochState {
    total: usize,
    my_start: usize,
    my_len: usize,
    /// f64 accumulator for the owned shard (initialized with own contribution).
    acc: Vec<f64>,
    /// Remote contributions received per owned piece.
    cnt: Vec<u32>,
    owned_done: usize,
    ag_got: usize,
    ag_expected: usize,
    result: Vec<f32>,
}

impl EpochState {
    fn is_done(&self) -> bool {
        self.owned_done == self.cnt.len() && self.ag_got == self.ag_expected
    }

    /// Apply one message; returns a reduced all-gather message to broadcast, if any.
    fn apply(&mut self, m: &Msg<'_>, n: usize) -> Option<Vec<u8>> {
        if m.total != self.total || m.count == 0 {
            return None;
        }
        match m.kind {
            KIND_RS => {
                if m.offset < self.my_start || m.offset + m.count > self.my_start + self.my_len {
                    return None;
                }
                let loc = m.offset - self.my_start;
                if loc % PIECE_ELEMS != 0 || m.count != PIECE_ELEMS.min(self.my_len - loc) {
                    return None;
                }
                let p = loc / PIECE_ELEMS;
                if self.cnt[p] as usize >= n - 1 {
                    return None;
                }
                let acc = &mut self.acc[loc..loc + m.count];
                if !decode_body(m.enc, m.count, m.body, |i, v| acc[i] += v as f64) {
                    return None;
                }
                self.cnt[p] += 1;
                if self.cnt[p] as usize == n - 1 {
                    let vals: Vec<f32> = acc.iter().map(|&x| x as f32).collect();
                    self.result[m.offset..m.offset + m.count].copy_from_slice(&vals);
                    self.owned_done += 1;
                    return Some(encode_msg(KIND_AG, m.epoch, self.total, m.offset, &vals));
                }
                None
            }
            KIND_AG => {
                if m.offset + m.count > self.total {
                    return None;
                }
                let res = &mut self.result[m.offset..m.offset + m.count];
                if decode_body(m.enc, m.count, m.body, |i, v| res[i] = v) {
                    self.ag_got += 1;
                }
                None
            }
            _ => None,
        }
    }
}

struct Worker {
    id: usize,
    n: usize,
    use_tcp: bool,
    states: BTreeMap<u64, EpochState>,
    pending: BTreeMap<u64, Vec<Vec<u8>>>,
    completed: BTreeSet<u64>,
    tcp_bufs: HashMap<NodeId, Vec<u8>>,
}

impl Worker {
    fn new(id: usize, n: usize) -> Self {
        Self {
            id,
            n: n.max(1),
            use_tcp: false,
            states: BTreeMap::new(),
            pending: BTreeMap::new(),
            completed: BTreeSet::new(),
            tcp_bufs: HashMap::new(),
        }
    }

    fn send(&mut self, ctx: &mut dyn NodeCtx, dst: usize, msg: &[u8]) {
        let d = NodeId::Worker(dst);
        if !self.use_tcp {
            if ctx.rdma_send(d, msg, 0).is_ok() {
                return;
            }
            self.use_tcp = true;
        }
        let mut f = Vec::with_capacity(4 + msg.len());
        f.extend_from_slice(&(msg.len() as u32).to_le_bytes());
        f.extend_from_slice(msg);
        let _ = ctx.tcp_send(d, &f);
    }

    fn broadcast(&mut self, ctx: &mut dyn NodeCtx, msg: &[u8]) {
        for k in 1..self.n {
            let j = (self.id + k) % self.n;
            self.send(ctx, j, msg);
        }
    }

    fn finish(&mut self, epoch: u64, ctx: &mut dyn NodeCtx) {
        let done = self.states.get(&epoch).map(|s| s.is_done()).unwrap_or(false);
        if done {
            if let Some(st) = self.states.remove(&epoch) {
                self.completed.insert(epoch);
                ctx.complete_epoch(epoch, st.result);
            }
        }
    }

    fn process(&mut self, buf: &[u8], ctx: &mut dyn NodeCtx) -> Option<u64> {
        let m = parse(buf)?;
        let n = self.n;
        let out = self.states.get_mut(&m.epoch)?.apply(&m, n);
        if let Some(ag) = out {
            self.broadcast(ctx, &ag);
        }
        Some(m.epoch)
    }

    fn handle_msg(&mut self, buf: Vec<u8>, ctx: &mut dyn NodeCtx) {
        let epoch = match parse(&buf) {
            Some(m) => m.epoch,
            None => return,
        };
        if self.completed.contains(&epoch) {
            return;
        }
        if !self.states.contains_key(&epoch) {
            self.pending.entry(epoch).or_default().push(buf);
            return;
        }
        if let Some(e) = self.process(&buf, ctx) {
            self.finish(e, ctx);
        }
    }
}

impl WorkerNode for Worker {
    fn on_submit(&mut self, epoch: u64, tensor: &[f32], ctx: &mut dyn NodeCtx) {
        let n = self.n;
        let total = tensor.len();
        if n <= 1 || self.id >= n {
            self.completed.insert(epoch);
            self.pending.remove(&epoch);
            ctx.complete_epoch(epoch, tensor.to_vec());
            return;
        }
        let me = self.id;
        let my_start = shard_start(total, n, me);
        let my_len = shard_len(total, n, me);
        let ag_expected: usize = (0..n)
            .filter(|&j| j != me)
            .map(|j| npieces(shard_len(total, n, j)))
            .sum();
        let st = EpochState {
            total,
            my_start,
            my_len,
            acc: tensor[my_start..my_start + my_len]
                .iter()
                .map(|&x| x as f64)
                .collect(),
            cnt: vec![0; npieces(my_len)],
            owned_done: 0,
            ag_got: 0,
            ag_expected,
            result: vec![0.0; total],
        };
        self.completed.remove(&epoch);
        self.states.insert(epoch, st);

        // Reduce-scatter: interleave pieces across destination owners.
        let max_np = (0..n).map(|j| npieces(shard_len(total, n, j))).max().unwrap_or(0);
        for p in 0..max_np {
            for k in 1..n {
                let j = (me + k) % n;
                let len_j = shard_len(total, n, j);
                let loc = p * PIECE_ELEMS;
                if loc >= len_j {
                    continue;
                }
                let off = shard_start(total, n, j) + loc;
                let c = PIECE_ELEMS.min(len_j - loc);
                let msg = encode_msg(KIND_RS, epoch, total, off, &tensor[off..off + c]);
                self.send(ctx, j, &msg);
            }
        }

        // Messages that arrived before this worker submitted.
        if let Some(list) = self.pending.remove(&epoch) {
            for buf in list {
                self.process(&buf, ctx);
            }
        }
        self.finish(epoch, ctx);
    }

    fn on_net_event(&mut self, event: &NetEvent, ctx: &mut dyn NodeCtx) {
        match event {
            NetEvent::RdmaSendRecv { payload, .. } => {
                self.handle_msg(payload.clone(), ctx);
            }
            NetEvent::TcpRecv { src, data } => {
                let mut buf = self.tcp_bufs.remove(src).unwrap_or_default();
                buf.extend_from_slice(data);
                let mut frames = Vec::new();
                let mut p = 0usize;
                while let Some(len) = rd_u32(&buf, p) {
                    let len = len as usize;
                    if buf.len() < p + 4 + len {
                        break;
                    }
                    frames.push(buf[p + 4..p + 4 + len].to_vec());
                    p += 4 + len;
                }
                let buf = buf.split_off(p);
                if !buf.is_empty() {
                    self.tcp_bufs.insert(*src, buf);
                }
                for f in frames {
                    self.handle_msg(f, ctx);
                }
            }
            _ => {}
        }
    }

    fn on_timer(&mut self, _timer_id: u64, _ctx: &mut dyn NodeCtx) {}
}

// ---------------------------------------------------------------------------
// Aggregator (unused: zero heap, zero MR => trivially within the 4 MiB budget)
// ---------------------------------------------------------------------------

struct IdleAggregator;

impl AggregatorNode for IdleAggregator {
    fn on_net_event(&mut self, _event: &NetEvent, _ctx: &mut dyn NodeCtx) {}

    fn on_timer(&mut self, _timer_id: u64, _ctx: &mut dyn NodeCtx) {}
}
