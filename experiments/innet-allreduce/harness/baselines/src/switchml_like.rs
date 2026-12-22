//! Steelmanned SwitchML-like dense streaming slot-pool aggregator baseline (NSDI '21).
//!
//! Uses UDP datagrams (`bs = 256` floats = 1024 B + 20 B header <= 1472 B MTU),
//! sharded across all A aggregators (`block b -> agg b % A`), with a BDP-sized
//! 2-version (shadow-copy) slot pool per aggregator (<= 2.2 MiB << 4 MiB) and
//! per-slot worker retransmission timers for <=1% UDP loss/reorder/dup recovery.
//! Does NOT skip zero blocks (dense streaming).

use perimeter::{
    AggregatorNode, ClusterConfig, InNetAllReduceInterior, NetEvent, NodeCtx, NodeId, WorkerNode,
};

const BS: usize = 256;
const MAX_SLOTS_PER_AGG: usize = 1024; // 1024 * 2 * ~1064 B ~= 2.18 MiB << 4 MiB
const HDR_LEN: usize = 20; // kind(1) + pad(1) + count(2) + epoch(8) + block_id(4) + slot(2) + pad(2)
const KIND_DATA: u8 = 1;
const KIND_BCAST: u8 = 2;
const RETX_TIMER_ID: u64 = 1;

fn choose_slots_per_agg(cfg: &ClusterConfig) -> usize {
    // Size slot pool to ~1.5x per-aggregator BDP so 100G hits line rate and 10G avoids bufferbloat.
    let bdp_bytes = (cfg.link_bandwidth_gbps * 1e9 / 8.0) * (cfg.base_rtt_us as f64 * 1e-6);
    let per_worker_per_agg = bdp_bytes / (cfg.num_workers.max(1) as f64);
    let slots = ((per_worker_per_agg * 1.5) / ((BS * 4) as f64)).ceil() as usize;
    slots.clamp(64, MAX_SLOTS_PER_AGG)
}

pub struct SwitchMlLikeInterior;

impl InNetAllReduceInterior for SwitchMlLikeInterior {
    fn name(&self) -> &'static str {
        "switchml_like"
    }

    fn create_worker(&self, worker_id: usize, cfg: &ClusterConfig) -> Box<dyn WorkerNode> {
        Box::new(SwitchMlWorker::new(worker_id, cfg))
    }

    fn create_aggregator(&self, _agg_id: usize, cfg: &ClusterConfig) -> Box<dyn AggregatorNode> {
        Box::new(SwitchMlAggregator::new(cfg))
    }
}

#[inline]
fn encode_pkt(kind: u8, epoch: u64, block_id: u32, slot: u16, vals: &[f32]) -> Vec<u8> {
    let cnt = vals.len();
    let mut buf = Vec::with_capacity(HDR_LEN + cnt * 4);
    buf.push(kind);
    buf.push(0);
    buf.extend_from_slice(&(cnt as u16).to_le_bytes());
    buf.extend_from_slice(&epoch.to_le_bytes());
    buf.extend_from_slice(&block_id.to_le_bytes());
    buf.extend_from_slice(&slot.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf
}

#[inline]
fn decode_hdr(buf: &[u8]) -> Option<(u8, u16, u64, u32, u16)> {
    if buf.len() < HDR_LEN {
        return None;
    }
    let kind = buf[0];
    let cnt = u16::from_le_bytes([buf[2], buf[3]]);
    let epoch = u64::from_le_bytes(buf[4..12].try_into().ok()?);
    let block_id = u32::from_le_bytes(buf[12..16].try_into().ok()?);
    let slot = u16::from_le_bytes([buf[16], buf[17]]);
    if buf.len() < HDR_LEN + (cnt as usize) * 4 || (cnt as usize) > BS {
        return None;
    }
    Some((kind, cnt, epoch, block_id, slot))
}

#[derive(Clone)]
struct SlotVer {
    valid: bool,
    epoch: u64,
    block_id: u32,
    count: u16,
    seen_mask: u64,
    done: bool,
    sum: [f32; BS],
}

impl SlotVer {
    fn empty() -> Self {
        Self {
            valid: false,
            epoch: 0,
            block_id: 0,
            count: 0,
            seen_mask: 0,
            done: false,
            sum: [0.0; BS],
        }
    }
}

struct AggSlot {
    cur: SlotVer,
    prev: SlotVer,
}

struct SwitchMlAggregator {
    num_workers: usize,
    all_mask: u64,
    slots: Vec<AggSlot>,
}

impl SwitchMlAggregator {
    fn new(cfg: &ClusterConfig) -> Self {
        let num_slots = choose_slots_per_agg(cfg);
        let mut slots = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            slots.push(AggSlot {
                cur: SlotVer::empty(),
                prev: SlotVer::empty(),
            });
        }
        let all_mask = if cfg.num_workers >= 64 {
            u64::MAX
        } else {
            (1u64 << cfg.num_workers) - 1
        };
        Self {
            num_workers: cfg.num_workers,
            all_mask,
            slots,
        }
    }

    fn send_reply(
        &self,
        dst_opt: Option<NodeId>,
        epoch: u64,
        block_id: u32,
        slot: u16,
        cnt: usize,
        sum: &[f32; BS],
        ctx: &mut dyn NodeCtx,
    ) {
        let pkt = encode_pkt(KIND_BCAST, epoch, block_id, slot, &sum[..cnt]);
        if let Some(dst) = dst_opt {
            let _ = ctx.udp_send(dst, &pkt);
        } else {
            for w in 0..self.num_workers {
                let _ = ctx.udp_send(NodeId::Worker(w), &pkt);
            }
        }
    }
}

impl AggregatorNode for SwitchMlAggregator {
    fn on_net_event(&mut self, event: &NetEvent, ctx: &mut dyn NodeCtx) {
        let NetEvent::UdpRecv { src, payload } = event else {
            return;
        };
        let NodeId::Worker(w) = *src else {
            return;
        };
        let Some((kind, cnt, epoch, block_id, slot_idx)) = decode_hdr(payload) else {
            return;
        };
        if kind != KIND_DATA || (slot_idx as usize) >= self.slots.len() {
            return;
        }
        let cnt_usize = cnt as usize;
        let w_bit = 1u64 << w;
        let s = &mut self.slots[slot_idx as usize];

        if s.prev.valid && s.prev.epoch == epoch && s.prev.block_id == block_id {
            if s.prev.done {
                let sum_copy = s.prev.sum;
                let c = s.prev.count as usize;
                self.send_reply(Some(*src), epoch, block_id, slot_idx, c, &sum_copy, ctx);
            }
            return;
        }

        if s.cur.valid && s.cur.epoch == epoch && s.cur.block_id == block_id {
            if s.cur.done {
                let sum_copy = s.cur.sum;
                let c = s.cur.count as usize;
                self.send_reply(Some(*src), epoch, block_id, slot_idx, c, &sum_copy, ctx);
                return;
            }
            if (s.cur.seen_mask & w_bit) != 0 {
                return;
            }
            for i in 0..cnt_usize {
                let off = HDR_LEN + i * 4;
                let v = f32::from_le_bytes(payload[off..off + 4].try_into().unwrap());
                s.cur.sum[i] += v;
            }
            s.cur.seen_mask |= w_bit;
            if s.cur.seen_mask == self.all_mask {
                s.cur.done = true;
                let sum_copy = s.cur.sum;
                let c = s.cur.count as usize;
                self.send_reply(None, epoch, block_id, slot_idx, c, &sum_copy, ctx);
            }
            return;
        }

        if !s.cur.valid || (epoch, block_id) > (s.cur.epoch, s.cur.block_id) {
            s.prev = s.cur.clone();
            s.cur.valid = true;
            s.cur.epoch = epoch;
            s.cur.block_id = block_id;
            s.cur.count = cnt;
            s.cur.seen_mask = w_bit;
            s.cur.done = w_bit == self.all_mask;
            for i in 0..cnt_usize {
                let off = HDR_LEN + i * 4;
                s.cur.sum[i] = f32::from_le_bytes(payload[off..off + 4].try_into().unwrap());
            }
            if s.cur.done {
                let sum_copy = s.cur.sum;
                self.send_reply(None, epoch, block_id, slot_idx, cnt_usize, &sum_copy, ctx);
            }
        }
    }

    fn on_timer(&mut self, _timer_id: u64, _ctx: &mut dyn NodeCtx) {}
}

#[derive(Clone, Copy)]
struct WorkerSlot {
    inflight_block: Option<u32>,
    last_sent_us: u64,
}

struct SwitchMlWorker {
    num_aggs: usize,
    slots_per_agg: usize,
    rto_us: u64,
    active_epoch: Option<u64>,
    input: Vec<f32>,
    output: Vec<f32>,
    num_blocks: usize,
    completed_blocks: usize,
    slots: Vec<Vec<WorkerSlot>>,
}

impl SwitchMlWorker {
    fn new(_worker_id: usize, cfg: &ClusterConfig) -> Self {
        let num_aggs = cfg.num_aggregators.max(1);
        let slots_per_agg = choose_slots_per_agg(cfg);
        // Queueing-aware RTO so full-BDP bursts never trigger spurious retransmits
        let agg_burst_bytes = (slots_per_agg * 1110 * cfg.num_workers) as f64;
        let agg_drain_us = (agg_burst_bytes * 8.0 / (cfg.link_bandwidth_gbps * 1e3)).ceil() as u64;
        let rto_us = (cfg.base_rtt_us * 2 + agg_drain_us * 2).max(1200);
        Self {
            num_aggs,
            slots_per_agg,
            rto_us,
            active_epoch: None,
            input: Vec::new(),
            output: Vec::new(),
            num_blocks: 0,
            completed_blocks: 0,
            slots: vec![
                vec![
                    WorkerSlot {
                        inflight_block: None,
                        last_sent_us: 0,
                    };
                    slots_per_agg
                ];
                num_aggs
            ],
        }
    }

    fn send_block(&mut self, epoch: u64, agg: usize, slot: usize, block_id: u32, ctx: &mut dyn NodeCtx) {
        let start = (block_id as usize) * BS;
        let end = (start + BS).min(self.input.len());
        let pkt = encode_pkt(KIND_DATA, epoch, block_id, slot as u16, &self.input[start..end]);
        let _ = ctx.udp_send(NodeId::Aggregator(agg), &pkt);
        self.slots[agg][slot] = WorkerSlot {
            inflight_block: Some(block_id),
            last_sent_us: ctx.now_us(),
        };
    }
}

impl WorkerNode for SwitchMlWorker {
    fn on_submit(&mut self, epoch: u64, tensor: &[f32], ctx: &mut dyn NodeCtx) {
        if tensor.is_empty() {
            ctx.complete_epoch(epoch, Vec::new());
            return;
        }
        self.active_epoch = Some(epoch);
        self.input = tensor.to_vec();
        self.output = vec![0.0; tensor.len()];
        self.num_blocks = (tensor.len() + BS - 1) / BS;
        self.completed_blocks = 0;

        for a in 0..self.num_aggs {
            for s in 0..self.slots_per_agg {
                self.slots[a][s].inflight_block = None;
                let block_id = s * self.num_aggs + a;
                if block_id < self.num_blocks {
                    self.send_block(epoch, a, s, block_id as u32, ctx);
                }
            }
        }
        ctx.set_timer(RETX_TIMER_ID, self.rto_us / 2);
    }

    fn on_net_event(&mut self, event: &NetEvent, ctx: &mut dyn NodeCtx) {
        let NetEvent::UdpRecv { src, payload } = event else {
            return;
        };
        let NodeId::Aggregator(agg) = *src else {
            return;
        };
        let Some(cur_epoch) = self.active_epoch else {
            return;
        };
        let Some((kind, cnt, epoch, block_id, slot_u16)) = decode_hdr(payload) else {
            return;
        };
        if kind != KIND_BCAST || epoch != cur_epoch {
            return;
        }
        let slot = slot_u16 as usize;
        if agg >= self.num_aggs || slot >= self.slots_per_agg {
            return;
        }
        if self.slots[agg][slot].inflight_block != Some(block_id) {
            return;
        }

        let start = (block_id as usize) * BS;
        let cnt_usize = (cnt as usize).min(self.output.len().saturating_sub(start));
        for i in 0..cnt_usize {
            let off = HDR_LEN + i * 4;
            self.output[start + i] =
                f32::from_le_bytes(payload[off..off + 4].try_into().unwrap());
        }
        self.completed_blocks += 1;

        let next_block = (block_id as usize) + self.slots_per_agg * self.num_aggs;
        if next_block < self.num_blocks {
            self.send_block(cur_epoch, agg, slot, next_block as u32, ctx);
        } else {
            self.slots[agg][slot].inflight_block = None;
        }

        if self.completed_blocks >= self.num_blocks {
            ctx.cancel_timer(RETX_TIMER_ID);
            self.active_epoch = None;
            let out = std::mem::take(&mut self.output);
            self.input.clear();
            ctx.complete_epoch(cur_epoch, out);
        }
    }

    fn on_timer(&mut self, timer_id: u64, ctx: &mut dyn NodeCtx) {
        if timer_id != RETX_TIMER_ID {
            return;
        }
        let Some(cur_epoch) = self.active_epoch else {
            return;
        };
        let now = ctx.now_us();
        for a in 0..self.num_aggs {
            for s in 0..self.slots_per_agg {
                if let Some(bid) = self.slots[a][s].inflight_block {
                    if now.saturating_sub(self.slots[a][s].last_sent_us) >= self.rto_us {
                        self.send_block(cur_epoch, a, s, bid, ctx);
                    }
                }
            }
        }
        ctx.set_timer(RETX_TIMER_ID, self.rto_us / 2);
    }
}
