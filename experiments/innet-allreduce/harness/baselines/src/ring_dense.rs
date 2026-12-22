//! Steelmanned dense Ring AllReduce baseline (NCCL/Gloo analog).
//!
//! Runs reduce-scatter (N-1 steps) followed by all-gather (N-1 steps) directly between
//! workers over either lossless RDMA-RC (`rdma_send`, steelman default) or TCP (`tcp_send`).
//! Transfers 2*(N-1)/N * S bytes per worker and uses 0 bytes on aggregators.

use std::collections::HashMap;

use perimeter::{
    AggregatorNode, ClusterConfig, InNetAllReduceInterior, NetEvent, NodeCtx, NodeId, WorkerNode,
};

const SUBCHUNK_FLOATS: usize = 16_384; // 64 KiB per pipelined message
const HDR_LEN: usize = 24; // epoch(8) + step(4) + sub_idx(4) + total_subs(4) + count(4)

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RingTransport {
    Rdma,
    Tcp,
}

pub struct RingDenseInterior {
    transport: RingTransport,
}

impl RingDenseInterior {
    pub fn rdma() -> Self {
        Self {
            transport: RingTransport::Rdma,
        }
    }

    pub fn tcp() -> Self {
        Self {
            transport: RingTransport::Tcp,
        }
    }
}

impl InNetAllReduceInterior for RingDenseInterior {
    fn name(&self) -> &'static str {
        match self.transport {
            RingTransport::Rdma => "ring_dense_rdma",
            RingTransport::Tcp => "ring_dense_tcp",
        }
    }

    fn create_worker(&self, worker_id: usize, cfg: &ClusterConfig) -> Box<dyn WorkerNode> {
        Box::new(RingWorker::new(worker_id, cfg.num_workers, self.transport))
    }

    fn create_aggregator(&self, _agg_id: usize, _cfg: &ClusterConfig) -> Box<dyn AggregatorNode> {
        Box::new(NoopAggregator)
    }
}

struct NoopAggregator;

impl AggregatorNode for NoopAggregator {
    fn on_net_event(&mut self, _event: &NetEvent, _ctx: &mut dyn NodeCtx) {}
    fn on_timer(&mut self, _timer_id: u64, _ctx: &mut dyn NodeCtx) {}
}

#[inline]
fn chunk_range(total: usize, n: usize, chunk_idx: usize) -> (usize, usize) {
    let base = total / n;
    let rem = total % n;
    let start = chunk_idx * base + chunk_idx.min(rem);
    let len = base + usize::from(chunk_idx < rem);
    (start, start + len)
}

struct PendingSub {
    sub_idx: u32,
    total_subs: u32,
    vals: Vec<f32>,
}

struct RingWorker {
    id: usize,
    n: usize,
    transport: RingTransport,
    active_epoch: Option<u64>,
    buf: Vec<f32>,
    cur_step: u32,
    received_subs_in_step: u32,
    expected_subs_in_step: u32,
    /// Buffered messages that arrived early (for a future step or before `on_submit`).
    early_msgs: HashMap<(u64, u32), Vec<PendingSub>>,
    /// TCP stream reassembly buffer from predecessor worker.
    tcp_rx_buf: Vec<u8>,
}

impl RingWorker {
    fn new(id: usize, n: usize, transport: RingTransport) -> Self {
        Self {
            id,
            n,
            transport,
            active_epoch: None,
            buf: Vec::new(),
            cur_step: 0,
            received_subs_in_step: 0,
            expected_subs_in_step: 0,
            early_msgs: HashMap::new(),
            tcp_rx_buf: Vec::new(),
        }
    }

    #[inline]
    fn next_peer(&self) -> NodeId {
        NodeId::Worker((self.id + 1) % self.n)
    }

    fn send_chunk(&mut self, epoch: u64, step: u32, chunk_idx: usize, ctx: &mut dyn NodeCtx) {
        let (start, end) = chunk_range(self.buf.len(), self.n, chunk_idx);
        let len = end - start;
        let total_subs = ((len.max(1) + SUBCHUNK_FLOATS - 1) / SUBCHUNK_FLOATS) as u32;
        let dst = self.next_peer();

        for sub in 0..total_subs {
            let s_off = start + (sub as usize) * SUBCHUNK_FLOATS;
            let s_end = (s_off + SUBCHUNK_FLOATS).min(end);
            let cnt = s_end.saturating_sub(s_off);
            let mut pkt = Vec::with_capacity(HDR_LEN + cnt * 4 + 4);
            if self.transport == RingTransport::Tcp {
                let frame_len = (HDR_LEN + cnt * 4) as u32;
                pkt.extend_from_slice(&frame_len.to_le_bytes());
            }
            pkt.extend_from_slice(&epoch.to_le_bytes());
            pkt.extend_from_slice(&step.to_le_bytes());
            pkt.extend_from_slice(&sub.to_le_bytes());
            pkt.extend_from_slice(&total_subs.to_le_bytes());
            pkt.extend_from_slice(&(cnt as u32).to_le_bytes());
            for &v in &self.buf[s_off..s_end] {
                pkt.extend_from_slice(&v.to_le_bytes());
            }
            let _ = match self.transport {
                RingTransport::Rdma => ctx.rdma_send(dst, &pkt, 0),
                RingTransport::Tcp => ctx.tcp_send(dst, &pkt),
            };
        }
    }

    fn start_step(&mut self, ctx: &mut dyn NodeCtx) {
        let Some(epoch) = self.active_epoch else {
            return;
        };
        let total_steps = 2 * (self.n - 1) as u32;
        if self.cur_step >= total_steps {
            let out = std::mem::take(&mut self.buf);
            self.active_epoch = None;
            ctx.complete_epoch(epoch, out);
            return;
        }
        let step = self.cur_step;
        let send_chunk_idx = if (step as usize) < (self.n - 1) {
            (self.id + self.n - (step as usize % self.n)) % self.n
        } else {
            let ag = (step as usize) - (self.n - 1);
            (self.id + 1 + self.n - (ag % self.n)) % self.n
        };
        let recv_chunk_idx = (send_chunk_idx + self.n - 1) % self.n;
        let (r_start, r_end) = chunk_range(self.buf.len(), self.n, recv_chunk_idx);
        let r_len = r_end - r_start;
        self.expected_subs_in_step =
            ((r_len.max(1) + SUBCHUNK_FLOATS - 1) / SUBCHUNK_FLOATS) as u32;
        self.received_subs_in_step = 0;

        self.send_chunk(epoch, step, send_chunk_idx, ctx);

        // Drain any early-arrived messages for this (epoch, step)
        if let Some(pending) = self.early_msgs.remove(&(epoch, step)) {
            for p in pending {
                self.apply_sub(step, p, ctx);
            }
        }
    }

    fn apply_sub(&mut self, step: u32, sub: PendingSub, ctx: &mut dyn NodeCtx) {
        let is_rs = (step as usize) < (self.n - 1);
        let send_chunk_idx = if is_rs {
            (self.id + self.n - (step as usize % self.n)) % self.n
        } else {
            let ag = (step as usize) - (self.n - 1);
            (self.id + 1 + self.n - (ag % self.n)) % self.n
        };
        let recv_chunk_idx = (send_chunk_idx + self.n - 1) % self.n;
        let (r_start, r_end) = chunk_range(self.buf.len(), self.n, recv_chunk_idx);
        let off = r_start + (sub.sub_idx as usize) * SUBCHUNK_FLOATS;
        if is_rs {
            for (i, &v) in sub.vals.iter().enumerate() {
                if off + i < r_end {
                    self.buf[off + i] += v;
                }
            }
        } else {
            for (i, &v) in sub.vals.iter().enumerate() {
                if off + i < r_end {
                    self.buf[off + i] = v;
                }
            }
        }
        self.received_subs_in_step += 1;
        if self.received_subs_in_step >= sub.total_subs.max(self.expected_subs_in_step) {
            self.cur_step += 1;
            self.start_step(ctx);
        }
    }

    fn handle_frame(&mut self, frame: &[u8], ctx: &mut dyn NodeCtx) {
        if frame.len() < HDR_LEN {
            return;
        }
        let epoch = u64::from_le_bytes(frame[0..8].try_into().unwrap());
        let step = u32::from_le_bytes(frame[8..12].try_into().unwrap());
        let sub_idx = u32::from_le_bytes(frame[12..16].try_into().unwrap());
        let total_subs = u32::from_le_bytes(frame[16..20].try_into().unwrap());
        let cnt = u32::from_le_bytes(frame[20..24].try_into().unwrap()) as usize;
        if frame.len() < HDR_LEN + cnt * 4 {
            return;
        }
        let mut vals = Vec::with_capacity(cnt);
        for i in 0..cnt {
            let base = HDR_LEN + i * 4;
            vals.push(f32::from_le_bytes(frame[base..base + 4].try_into().unwrap()));
        }
        let sub = PendingSub {
            sub_idx,
            total_subs,
            vals,
        };

        if let Some(cur_ep) = self.active_epoch {
            if epoch < cur_ep {
                return;
            }
            if epoch == cur_ep && step == self.cur_step {
                self.apply_sub(step, sub, ctx);
                return;
            }
        }
        self.early_msgs.entry((epoch, step)).or_default().push(sub);
    }
}

impl WorkerNode for RingWorker {
    fn on_submit(&mut self, epoch: u64, tensor: &[f32], ctx: &mut dyn NodeCtx) {
        if self.n <= 1 || tensor.is_empty() {
            ctx.complete_epoch(epoch, tensor.to_vec());
            return;
        }
        self.active_epoch = Some(epoch);
        self.buf = tensor.to_vec();
        self.cur_step = 0;
        self.received_subs_in_step = 0;
        self.expected_subs_in_step = 0;
        // Drop any stale entries from prior epochs
        self.early_msgs.retain(|&(ep, _), _| ep >= epoch);
        self.start_step(ctx);
    }

    fn on_net_event(&mut self, event: &NetEvent, ctx: &mut dyn NodeCtx) {
        match event {
            NetEvent::RdmaSendRecv { payload, .. } => {
                self.handle_frame(payload, ctx);
            }
            NetEvent::TcpRecv { data, .. } => {
                self.tcp_rx_buf.extend_from_slice(data);
                let mut offset = 0usize;
                while self.tcp_rx_buf.len().saturating_sub(offset) >= 4 {
                    let frame_len = u32::from_le_bytes(
                        self.tcp_rx_buf[offset..offset + 4].try_into().unwrap(),
                    ) as usize;
                    if self.tcp_rx_buf.len().saturating_sub(offset + 4) < frame_len {
                        break;
                    }
                    let frame = self.tcp_rx_buf[offset + 4..offset + 4 + frame_len].to_vec();
                    offset += 4 + frame_len;
                    self.handle_frame(&frame, ctx);
                }
                if offset > 0 {
                    self.tcp_rx_buf.drain(0..offset);
                }
            }
            _ => {}
        }
    }

    fn on_timer(&mut self, _timer_id: u64, _ctx: &mut dyn NodeCtx) {}
}
