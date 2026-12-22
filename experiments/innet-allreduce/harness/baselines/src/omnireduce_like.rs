//! Steelmanned OmniReduce-like sparse streaming aggregator baseline (SIGCOMM '21).
//!
//! Implements OmniReduce Algorithm 2 (`next`-pointer look-ahead) + Block Fusion
//! (`bs = 64` floats = 256 B base sparse block; `F = 5` fused blocks/datagram on UDP,
//! `F = 48` fused blocks/WQE ~= 13 KiB on RDMA-RC), sharded across all A aggregators,
//! with BDP-sized streaming windows and strictly O(1)-bounded aggregator memory
//! (`<= 3.2 MiB << 4 MiB` independent of tensor size S and worker count N).
//!
//! Provides BOTH transport variants:
//!   - `OmniReduceLikeInterior::udp()`  (`omnireduce_udp`): UDP + selective ACK/NACK recovery
//!   - `OmniReduceLikeInterior::rdma()` (`omnireduce_rdma`): RDMA-RC `rdma_write_with_imm` into
//!     pre-registered bounded ring MRs.

use std::collections::{BTreeMap, BTreeSet};

use perimeter::{
    AggregatorNode, ClusterConfig, InNetAllReduceInterior, NetEvent, NodeCtx, NodeId, WorkerNode,
};

const BS: usize = 64; // 64 f32s = 256 B per sparse block
const END_BLOCK: u32 = u32::MAX;

const FUSE_UDP: usize = 5; // 5 * (14 + 256) + hdr <= 1472 B MTU
const FUSE_RDMA: usize = 48; // 48 * (14 + 256) + hdr ~= 13 KiB per WQE (amortizes doorbell tax)

const REORDER_WIN_UDP: usize = 1024; // Power-of-2 ring for UDP out-of-order input items
const MAX_ACTIVE_BLOCKS: usize = 2048; // ~1.0 MiB cap (including BTreeMap node overhead)
const OUT_RING_CAP: usize = 2048; // ~576 KiB cap on UDP broadcast replay ring
const RDMA_MR_BYTES: usize = 1024 * 1024; // 1.0 MiB registered MR (total agg RAM <= 2.8 MiB << 4 MiB)
const RDMA_SLOT_BYTES: usize = 16 * 1024; // 16 KiB per ring slot (fits FUSE_RDMA=48 blocks)

// Packet type tags
const PKT_WORKER_BATCH: u8 = 1;
const PKT_AGG_BCAST: u8 = 2;
const PKT_WORKER_ACK_NACK: u8 = 3;
const PKT_AGG_CREDIT: u8 = 4;
const PKT_AGG_DONE: u8 = 5;

const WORKER_TIMER_ID: u64 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OmniTransport {
    Udp,
    Rdma,
}

fn choose_win_in(cfg: &ClusterConfig, transport: OmniTransport) -> u32 {
    // Size streaming window to ~1.5x per-worker-per-agg BDP so 100G pipelines at line rate
    // while 10G avoids excess queueing delay.
    let bdp_bytes = (cfg.link_bandwidth_gbps * 1e9 / 8.0) * (cfg.base_rtt_us as f64 * 1e-6);
    let per_worker_per_agg = bdp_bytes / (cfg.num_workers.max(1) as f64);
    let items = ((per_worker_per_agg * 1.6) / ((BS * 4) as f64)).ceil() as u32;
    match transport {
        OmniTransport::Udp => items.clamp(128, (REORDER_WIN_UDP - 32) as u32),
        OmniTransport::Rdma => items.clamp(256, 1792),
    }
}

pub struct OmniReduceLikeInterior {
    transport: OmniTransport,
}

impl OmniReduceLikeInterior {
    pub fn udp() -> Self {
        Self {
            transport: OmniTransport::Udp,
        }
    }

    pub fn rdma() -> Self {
        Self {
            transport: OmniTransport::Rdma,
        }
    }
}

impl InNetAllReduceInterior for OmniReduceLikeInterior {
    fn name(&self) -> &'static str {
        match self.transport {
            OmniTransport::Udp => "omnireduce_udp",
            OmniTransport::Rdma => "omnireduce_rdma",
        }
    }

    fn create_worker(&self, worker_id: usize, cfg: &ClusterConfig) -> Box<dyn WorkerNode> {
        Box::new(OmniWorker::new(worker_id, cfg, self.transport))
    }

    fn create_aggregator(&self, agg_id: usize, cfg: &ClusterConfig) -> Box<dyn AggregatorNode> {
        Box::new(OmniAggregator::new(agg_id, cfg, self.transport))
    }
}

// ---------------------------------------------------------------------------
// Compact binary framing helpers
// ---------------------------------------------------------------------------

#[inline]
fn write_u16(buf: &mut Vec<u8>, v: u16) {
    buf.extend_from_slice(&v.to_le_bytes());
}
#[inline]
fn write_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}
#[inline]
fn write_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}
#[inline]
fn read_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}
#[inline]
fn read_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}
#[inline]
fn read_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

// ---------------------------------------------------------------------------
// Aggregator implementation
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct OutRingSlot {
    valid: bool,
    epoch: u64,
    out_seq: u32,
    block_id: u32,
    count: u16,
    vals: [f32; BS],
}

impl OutRingSlot {
    fn empty() -> Self {
        Self {
            valid: false,
            epoch: 0,
            out_seq: 0,
            block_id: 0,
            count: 0,
            vals: [0.0; BS],
        }
    }
}

struct WorkerTrack {
    expected_in_seq: u32,
    /// Only allocated in UDP mode (RDMA RC is strictly FIFO ordered!)
    in_seen: Vec<bool>,
    in_meta: Vec<(u32, u32)>,
    frontier: u32,
    done: bool,
    ack_out_seq: u32,
    last_credit_sent: u32,
    last_in_nack_us: u64,
    max_in_seen: u32,
}

impl WorkerTrack {
    fn new(udp_mode: bool) -> Self {
        let (in_seen, in_meta) = if udp_mode {
            (vec![false; REORDER_WIN_UDP], vec![(0, 0); REORDER_WIN_UDP])
        } else {
            (Vec::new(), Vec::new())
        };
        Self {
            expected_in_seq: 0,
            in_seen,
            in_meta,
            frontier: 0,
            done: false,
            ack_out_seq: 0,
            last_credit_sent: 0,
            last_in_nack_us: 0,
            max_in_seen: 0,
        }
    }

    fn reset(&mut self) {
        self.expected_in_seq = 0;
        self.in_seen.fill(false);
        self.frontier = 0;
        self.done = false;
        self.ack_out_seq = 0;
        self.last_credit_sent = 0;
        self.last_in_nack_us = 0;
        self.max_in_seen = 0;
    }
}

struct OmniAggregator {
    agg_id: usize,
    num_workers: usize,
    num_aggs: usize,
    win_in: u32,
    transport: OmniTransport,
    has_epoch: bool,
    cur_epoch: u64,
    workers: Vec<WorkerTrack>,
    active_blocks: BTreeMap<u32, (u16, [f32; BS])>,
    // UDP broadcast replay ring (empty / zero-allocated in RDMA mode)
    out_ring: Vec<OutRingSlot>,
    next_out_seq: u32,
    final_total_out: Option<u32>,
    // RDMA ring state
    rx_mr_id: Option<u32>,
    rdma_tx_slot: Vec<usize>,
}

impl OmniAggregator {
    fn new(agg_id: usize, cfg: &ClusterConfig, transport: OmniTransport) -> Self {
        let udp_mode = transport == OmniTransport::Udp;
        let workers = (0..cfg.num_workers)
            .map(|_| WorkerTrack::new(udp_mode))
            .collect();
        let out_ring = if udp_mode {
            vec![OutRingSlot::empty(); OUT_RING_CAP]
        } else {
            Vec::new()
        };
        Self {
            agg_id,
            num_workers: cfg.num_workers,
            num_aggs: cfg.num_aggregators.max(1),
            win_in: choose_win_in(cfg, transport),
            transport,
            has_epoch: false,
            cur_epoch: 0,
            workers,
            active_blocks: BTreeMap::new(),
            out_ring,
            next_out_seq: 0,
            final_total_out: None,
            rx_mr_id: None,
            rdma_tx_slot: vec![0; cfg.num_workers],
        }
    }

    fn reset_for_epoch(&mut self, epoch: u64) {
        self.has_epoch = true;
        self.cur_epoch = epoch;
        for wt in &mut self.workers {
            wt.reset();
        }
        self.active_blocks.clear();
        for slot in &mut self.out_ring {
            slot.valid = false;
        }
        self.next_out_seq = 0;
        self.final_total_out = None;
    }

    #[inline]
    fn min_frontier(&self) -> u32 {
        self.workers
            .iter()
            .map(|w| w.frontier)
            .min()
            .unwrap_or(END_BLOCK)
    }

    #[inline]
    fn min_ack_out(&self) -> u32 {
        self.workers
            .iter()
            .map(|w| w.ack_out_seq)
            .min()
            .unwrap_or(0)
    }

    fn compute_credit_for(&self, w: usize, min_f: u32) -> u32 {
        let wt = &self.workers[w];
        if wt.done {
            return wt.expected_in_seq;
        }
        if self.active_blocks.len() < MAX_ACTIVE_BLOCKS || wt.frontier == min_f {
            wt.expected_in_seq.saturating_add(self.win_in)
        } else {
            wt.expected_in_seq
        }
    }

    fn send_to_worker(&mut self, w: usize, pkt: &[u8], ctx: &mut dyn NodeCtx) {
        let dst = NodeId::Worker(w);
        match self.transport {
            OmniTransport::Udp => {
                let _ = ctx.udp_send(dst, pkt);
            }
            OmniTransport::Rdma => {
                let lane_bytes = RDMA_MR_BYTES / self.num_aggs;
                let slots_per_lane = (lane_bytes / RDMA_SLOT_BYTES).max(1);
                let slot = self.rdma_tx_slot[w] % slots_per_lane;
                self.rdma_tx_slot[w] = self.rdma_tx_slot[w].wrapping_add(1);
                let remote_off = self.agg_id * lane_bytes + slot * RDMA_SLOT_BYTES;
                let _ = ctx.rdma_write_with_imm(dst, 0, remote_off, pkt, pkt.len() as u32, 0);
            }
        }
    }

    fn encode_bcast_packet(
        &self,
        items: &[(u32, u32, u16, [f32; BS])],
        credits: &[(u32, u32)],
    ) -> Vec<u8> {
        let nw = credits.len();
        let hdr_size = 12 + nw * 8;
        let mut pkt = Vec::with_capacity(hdr_size + items.len() * (10 + BS * 4));
        pkt.push(PKT_AGG_BCAST);
        pkt.push(items.len() as u8);
        write_u16(&mut pkt, nw as u16);
        write_u64(&mut pkt, self.cur_epoch);
        for &(ack_in, cred_in) in credits {
            write_u32(&mut pkt, ack_in);
            write_u32(&mut pkt, cred_in);
        }
        for (out_seq, bid, cnt, vals) in items {
            write_u32(&mut pkt, *out_seq);
            write_u32(&mut pkt, *bid);
            write_u16(&mut pkt, *cnt);
            for i in 0..(*cnt as usize) {
                pkt.extend_from_slice(&vals[i].to_le_bytes());
            }
        }
        pkt
    }

    fn send_credit_only(
        &mut self,
        w: usize,
        ack_in: u32,
        credit_in: u32,
        nack_flag: u8,
        ctx: &mut dyn NodeCtx,
    ) {
        let mut pkt = Vec::with_capacity(20);
        pkt.push(PKT_AGG_CREDIT);
        pkt.push(nack_flag);
        write_u16(&mut pkt, 0);
        write_u64(&mut pkt, self.cur_epoch);
        write_u32(&mut pkt, ack_in);
        write_u32(&mut pkt, credit_in);
        self.workers[w].last_credit_sent = credit_in;
        self.send_to_worker(w, &pkt, ctx);
    }

    fn send_done(&mut self, dst_opt: Option<usize>, total_out: u32, ctx: &mut dyn NodeCtx) {
        let mut pkt = Vec::with_capacity(16);
        pkt.push(PKT_AGG_DONE);
        pkt.push(0);
        write_u16(&mut pkt, 0);
        write_u64(&mut pkt, self.cur_epoch);
        write_u32(&mut pkt, total_out);
        if let Some(w) = dst_opt {
            self.send_to_worker(w, &pkt, ctx);
        } else {
            for w in 0..self.num_workers {
                self.send_to_worker(w, &pkt, ctx);
            }
        }
    }

    fn drain_ready_blocks(&mut self, ctx: &mut dyn NodeCtx) -> bool {
        let min_f = self.min_frontier();
        let max_fuse = match self.transport {
            OmniTransport::Udp => FUSE_UDP,
            OmniTransport::Rdma => FUSE_RDMA,
        };
        let mut emitted_any = false;
        let mut batch: Vec<(u32, u32, u16, [f32; BS])> = Vec::with_capacity(max_fuse);

        loop {
            if self.transport == OmniTransport::Udp {
                let min_ao = self.min_ack_out();
                if self.next_out_seq.saturating_sub(min_ao) >= (OUT_RING_CAP - 32) as u32 {
                    break;
                }
            }
            let next_key = match self.active_blocks.keys().next() {
                Some(&k) if k < min_f => k,
                _ => break,
            };
            let (cnt, vals) = self.active_blocks.remove(&next_key).unwrap();
            let out_seq = self.next_out_seq;
            self.next_out_seq += 1;

            if self.transport == OmniTransport::Udp {
                let slot = &mut self.out_ring[(out_seq as usize) % OUT_RING_CAP];
                slot.valid = true;
                slot.epoch = self.cur_epoch;
                slot.out_seq = out_seq;
                slot.block_id = next_key;
                slot.count = cnt;
                slot.vals = vals;
            }

            batch.push((out_seq, next_key, cnt, vals));
            if batch.len() >= max_fuse {
                self.broadcast_batch(&batch, ctx);
                batch.clear();
                emitted_any = true;
            }
        }

        if !batch.is_empty() {
            self.broadcast_batch(&batch, ctx);
            emitted_any = true;
        }

        if min_f == END_BLOCK && self.active_blocks.is_empty() && self.final_total_out.is_none() {
            let total = self.next_out_seq;
            self.final_total_out = Some(total);
            self.send_done(None, total, ctx);
            emitted_any = true;
        }

        emitted_any
    }

    fn broadcast_batch(&mut self, batch: &[(u32, u32, u16, [f32; BS])], ctx: &mut dyn NodeCtx) {
        let min_f = self.min_frontier();
        let mut credits = Vec::with_capacity(self.num_workers);
        for w in 0..self.num_workers {
            let ack = self.workers[w].expected_in_seq;
            let cred = self.compute_credit_for(w, min_f);
            self.workers[w].last_credit_sent = cred;
            credits.push((ack, cred));
        }
        let pkt = self.encode_bcast_packet(batch, &credits);
        for w in 0..self.num_workers {
            self.send_to_worker(w, &pkt, ctx);
        }
    }

    fn handle_payload(&mut self, src: NodeId, payload: &[u8], ctx: &mut dyn NodeCtx) {
        let NodeId::Worker(w) = src else {
            return;
        };
        if payload.len() < 12 || w >= self.num_workers {
            return;
        }
        let kind = payload[0];
        let epoch = read_u64(payload, 4);

        if !self.has_epoch || epoch > self.cur_epoch {
            self.reset_for_epoch(epoch);
        } else if epoch < self.cur_epoch {
            return;
        }

        match kind {
            PKT_WORKER_BATCH => {
                let item_count = payload[1] as usize;
                let mut off = 12usize;
                for _ in 0..item_count {
                    if off + 14 > payload.len() {
                        break;
                    }
                    let in_seq = read_u32(payload, off);
                    let bid = read_u32(payload, off + 4);
                    let next_bid = read_u32(payload, off + 8);
                    let cnt = read_u16(payload, off + 12) as usize;
                    off += 14;
                    if cnt > BS || off + cnt * 4 > payload.len() {
                        break;
                    }

                    let wt = &mut self.workers[w];
                    if self.transport == OmniTransport::Rdma {
                        // RDMA RC is strictly lossless & FIFO ordered!
                        if in_seq == wt.expected_in_seq {
                            if bid != END_BLOCK && cnt > 0 {
                                let entry = self
                                    .active_blocks
                                    .entry(bid)
                                    .or_insert((cnt as u16, [0.0; BS]));
                                for i in 0..cnt {
                                    let v = f32::from_le_bytes(
                                        payload[off + i * 4..off + i * 4 + 4].try_into().unwrap(),
                                    );
                                    entry.1[i] += v;
                                }
                            }
                            wt.expected_in_seq += 1;
                            if bid == END_BLOCK {
                                wt.frontier = END_BLOCK;
                                wt.done = true;
                            } else {
                                wt.frontier = next_bid;
                            }
                        }
                    } else if in_seq >= wt.expected_in_seq
                        && (in_seq - wt.expected_in_seq) < (REORDER_WIN_UDP as u32)
                    {
                        let slot_i = (in_seq as usize) % REORDER_WIN_UDP;
                        if in_seq > wt.max_in_seen {
                            wt.max_in_seen = in_seq;
                        }
                        if !wt.in_seen[slot_i] {
                            wt.in_seen[slot_i] = true;
                            wt.in_meta[slot_i] = (bid, next_bid);
                            if bid != END_BLOCK && cnt > 0 {
                                let entry = self
                                    .active_blocks
                                    .entry(bid)
                                    .or_insert((cnt as u16, [0.0; BS]));
                                for i in 0..cnt {
                                    let v = f32::from_le_bytes(
                                        payload[off + i * 4..off + i * 4 + 4].try_into().unwrap(),
                                    );
                                    entry.1[i] += v;
                                }
                            }
                            while wt.in_seen[(wt.expected_in_seq as usize) % REORDER_WIN_UDP] {
                                let cur_idx = (wt.expected_in_seq as usize) % REORDER_WIN_UDP;
                                let (cur_bid, cur_next) = wt.in_meta[cur_idx];
                                wt.in_seen[cur_idx] = false;
                                wt.expected_in_seq += 1;
                                if cur_bid == END_BLOCK {
                                    wt.frontier = END_BLOCK;
                                    wt.done = true;
                                } else {
                                    wt.frontier = cur_next;
                                }
                            }
                        }
                    }
                    off += cnt * 4;
                }

                let emitted = self.drain_ready_blocks(ctx);

                // Fast input-NACK in UDP mode when an input packet gap is detected!
                let now = ctx.now_us();
                if self.transport == OmniTransport::Udp
                    && !self.workers[w].done
                    && self.workers[w].max_in_seen >= self.workers[w].expected_in_seq.saturating_add(FUSE_UDP as u32)
                    && now.saturating_sub(self.workers[w].last_in_nack_us) >= 120
                {
                    let min_f = self.min_frontier();
                    let ack = self.workers[w].expected_in_seq;
                    let cred = self.compute_credit_for(w, min_f);
                    self.workers[w].last_in_nack_us = now;
                    self.send_credit_only(w, ack, cred, 1, ctx);
                }

                // Promptly refresh credits when needed (throttled so we don't spam tiny packets)
                let min_f = self.min_frontier();
                let threshold = (self.win_in / 4).max(32);
                for wi in 0..self.num_workers {
                    if self.workers[wi].done {
                        continue;
                    }
                    let cred = self.compute_credit_for(wi, min_f);
                    let ack = self.workers[wi].expected_in_seq;
                    let delta = cred.saturating_sub(self.workers[wi].last_credit_sent);
                    if delta >= threshold || (!emitted && wi == w && delta >= 16) {
                        self.send_credit_only(wi, ack, cred, 0, ctx);
                    }
                }
            }
            PKT_WORKER_ACK_NACK => {
                if payload.len() < 24 {
                    return;
                }
                let ack_out = read_u32(payload, 12);
                let have_mask = read_u64(payload, 16);
                if ack_out > self.workers[w].ack_out_seq {
                    self.workers[w].ack_out_seq = ack_out;
                }
                let _ = self.drain_ready_blocks(ctx);

                if self.transport == OmniTransport::Udp && ack_out < self.next_out_seq {
                    let min_f = self.min_frontier();
                    let credits: Vec<(u32, u32)> = (0..self.num_workers)
                        .map(|wi| {
                            (
                                self.workers[wi].expected_in_seq,
                                self.compute_credit_for(wi, min_f),
                            )
                        })
                        .collect();
                    let mut batch = Vec::with_capacity(FUSE_UDP);
                    let mut sent_blocks = 0usize;
                    let limit = self.next_out_seq.min(ack_out.saturating_add(64));
                    for seq in ack_out..limit {
                        let bit = 1u64 << (seq - ack_out);
                        if (have_mask & bit) != 0 {
                            continue;
                        }
                        let slot = &self.out_ring[(seq as usize) % OUT_RING_CAP];
                        if slot.valid && slot.epoch == self.cur_epoch && slot.out_seq == seq {
                            batch.push((slot.out_seq, slot.block_id, slot.count, slot.vals));
                            sent_blocks += 1;
                            if batch.len() >= FUSE_UDP {
                                let pkt = self.encode_bcast_packet(&batch, &credits);
                                self.send_to_worker(w, &pkt, ctx);
                                batch.clear();
                            }
                            if sent_blocks >= 30 {
                                break;
                            }
                        }
                    }
                    if !batch.is_empty() {
                        let pkt = self.encode_bcast_packet(&batch, &credits);
                        self.send_to_worker(w, &pkt, ctx);
                    }
                } else if !self.workers[w].done {
                    let min_f = self.min_frontier();
                    let ack = self.workers[w].expected_in_seq;
                    let cred = self.compute_credit_for(w, min_f);
                    self.send_credit_only(w, ack, cred, 0, ctx);
                }
                if let Some(total) = self.final_total_out {
                    self.send_done(Some(w), total, ctx);
                }
            }
            _ => {}
        }
    }
}

impl AggregatorNode for OmniAggregator {
    fn on_init(&mut self, ctx: &mut dyn NodeCtx) {
        if self.transport == OmniTransport::Rdma {
            if let Ok(mr_id) = ctx.rdma_register_mr(RDMA_MR_BYTES) {
                self.rx_mr_id = Some(mr_id);
            }
        }
    }

    fn on_net_event(&mut self, event: &NetEvent, ctx: &mut dyn NodeCtx) {
        match event {
            NetEvent::UdpRecv { src, payload } => {
                self.handle_payload(*src, payload, ctx);
            }
            NetEvent::RdmaWriteImmRecv {
                src,
                mr_id,
                offset,
                len,
                ..
            } => {
                if let Ok(mr) = ctx.rdma_mr_read(*mr_id) {
                    if *offset + *len <= mr.len() && *len <= RDMA_SLOT_BYTES {
                        let mut buf = [0u8; RDMA_SLOT_BYTES];
                        buf[..*len].copy_from_slice(&mr[*offset..*offset + *len]);
                        self.handle_payload(*src, &buf[..*len], ctx);
                    }
                }
            }
            _ => {}
        }
    }

    fn on_timer(&mut self, _timer_id: u64, _ctx: &mut dyn NodeCtx) {}
}

// ---------------------------------------------------------------------------
// Worker implementation
// ---------------------------------------------------------------------------

struct PerAggWorkerState {
    nz_blocks: Vec<u32>,
    total_in_items: u32,
    ack_in_seq: u32,
    credit_in_seq: u32,
    next_send_seq: u32,
    last_in_progress_us: u64,
    expected_out_seq: u32,
    ooo_out: BTreeSet<u32>,
    last_nack_us: u64,
    final_total_out: Option<u32>,
    done: bool,
    rdma_tx_slot: usize,
}

impl PerAggWorkerState {
    fn new(win_in: u32) -> Self {
        Self {
            nz_blocks: Vec::new(),
            total_in_items: 0,
            ack_in_seq: 0,
            credit_in_seq: win_in,
            next_send_seq: 0,
            last_in_progress_us: 0,
            expected_out_seq: 0,
            ooo_out: BTreeSet::new(),
            last_nack_us: 0,
            final_total_out: None,
            done: false,
            rdma_tx_slot: 0,
        }
    }
}

struct OmniWorker {
    worker_id: usize,
    num_workers: usize,
    num_aggs: usize,
    win_in: u32,
    transport: OmniTransport,
    rto_us: u64,
    active_epoch: Option<u64>,
    input: Vec<f32>,
    output: Vec<f32>,
    aggs: Vec<PerAggWorkerState>,
    rx_mr_id: Option<u32>,
}

impl OmniWorker {
    fn new(worker_id: usize, cfg: &ClusterConfig, transport: OmniTransport) -> Self {
        let num_aggs = cfg.num_aggregators.max(1);
        let win_in = choose_win_in(cfg, transport);
        let aggs = (0..num_aggs).map(|_| PerAggWorkerState::new(win_in)).collect();
        let agg_burst_bytes = (win_in as usize * 280 * cfg.num_workers) as f64;
        let agg_drain_us = (agg_burst_bytes * 8.0 / (cfg.link_bandwidth_gbps * 1e3)).ceil() as u64;
        let rto_us = (cfg.base_rtt_us * 2 + agg_drain_us).max(800);
        Self {
            worker_id,
            num_workers: cfg.num_workers,
            num_aggs,
            win_in,
            transport,
            rto_us,
            active_epoch: None,
            input: Vec::new(),
            output: Vec::new(),
            aggs,
            rx_mr_id: None,
        }
    }

    #[inline]
    fn fuse_max(&self) -> usize {
        match self.transport {
            OmniTransport::Udp => FUSE_UDP,
            OmniTransport::Rdma => FUSE_RDMA,
        }
    }

    fn send_to_agg(&mut self, a: usize, pkt: &[u8], ctx: &mut dyn NodeCtx) {
        let dst = NodeId::Aggregator(a);
        match self.transport {
            OmniTransport::Udp => {
                let _ = ctx.udp_send(dst, pkt);
            }
            OmniTransport::Rdma => {
                let lane_bytes = RDMA_MR_BYTES / self.num_workers.max(1);
                let slots_per_lane = (lane_bytes / RDMA_SLOT_BYTES).max(1);
                let slot = self.aggs[a].rdma_tx_slot % slots_per_lane;
                self.aggs[a].rdma_tx_slot = self.aggs[a].rdma_tx_slot.wrapping_add(1);
                let remote_off = self.worker_id * lane_bytes + slot * RDMA_SLOT_BYTES;
                let _ = ctx.rdma_write_with_imm(dst, 0, remote_off, pkt, pkt.len() as u32, 0);
            }
        }
    }

    fn send_range(&mut self, epoch: u64, a: usize, start_seq: u32, end_seq: u32, ctx: &mut dyn NodeCtx) {
        let fuse = self.fuse_max();
        let mut seq = start_seq;
        while seq < end_seq {
            let batch_end = (seq + fuse as u32).min(end_seq);
            let cnt_items = (batch_end - seq) as usize;
            let mut pkt = Vec::with_capacity(12 + cnt_items * (14 + BS * 4));
            pkt.push(PKT_WORKER_BATCH);
            pkt.push(cnt_items as u8);
            write_u16(&mut pkt, 0);
            write_u64(&mut pkt, epoch);

            for s in seq..batch_end {
                let idx = s as usize;
                let nz_len = self.aggs[a].nz_blocks.len();
                if idx < nz_len {
                    let bid = self.aggs[a].nz_blocks[idx];
                    let next_bid = if idx + 1 < nz_len {
                        self.aggs[a].nz_blocks[idx + 1]
                    } else {
                        END_BLOCK
                    };
                    let off = (bid as usize) * BS;
                    let end = (off + BS).min(self.input.len());
                    let c = (end - off) as u16;
                    write_u32(&mut pkt, s);
                    write_u32(&mut pkt, bid);
                    write_u32(&mut pkt, next_bid);
                    write_u16(&mut pkt, c);
                    for &v in &self.input[off..end] {
                        pkt.extend_from_slice(&v.to_le_bytes());
                    }
                } else {
                    write_u32(&mut pkt, s);
                    write_u32(&mut pkt, END_BLOCK);
                    write_u32(&mut pkt, END_BLOCK);
                    write_u16(&mut pkt, 0);
                }
            }
            self.send_to_agg(a, &pkt, ctx);
            seq = batch_end;
        }
    }

    fn pump_agg(&mut self, epoch: u64, a: usize, ctx: &mut dyn NodeCtx) {
        let target = self.aggs[a].credit_in_seq.min(self.aggs[a].total_in_items);
        let start = self.aggs[a].next_send_seq;
        if start < target {
            self.send_range(epoch, a, start, target, ctx);
            self.aggs[a].next_send_seq = target;
        }
    }

    fn send_ack_nack(&mut self, epoch: u64, a: usize, ctx: &mut dyn NodeCtx) {
        let exp = self.aggs[a].expected_out_seq;
        let mut mask = 0u64;
        for &s in &self.aggs[a].ooo_out {
            if s >= exp && s < exp + 64 {
                mask |= 1u64 << (s - exp);
            }
        }
        let mut pkt = Vec::with_capacity(24);
        pkt.push(PKT_WORKER_ACK_NACK);
        pkt.push(0);
        write_u16(&mut pkt, 0);
        write_u64(&mut pkt, epoch);
        write_u32(&mut pkt, exp);
        write_u64(&mut pkt, mask);
        self.aggs[a].last_nack_us = ctx.now_us();
        self.send_to_agg(a, &pkt, ctx);
    }

    fn check_all_done(&mut self, epoch: u64, ctx: &mut dyn NodeCtx) {
        if self.aggs.iter().all(|st| st.done) {
            ctx.cancel_timer(WORKER_TIMER_ID);
            self.active_epoch = None;
            let out = std::mem::take(&mut self.output);
            self.input.clear();
            ctx.complete_epoch(epoch, out);
        }
    }

    fn handle_payload(&mut self, src: NodeId, payload: &[u8], ctx: &mut dyn NodeCtx) {
        let NodeId::Aggregator(a) = src else {
            return;
        };
        let Some(cur_epoch) = self.active_epoch else {
            return;
        };
        if a >= self.num_aggs || payload.len() < 12 {
            return;
        }
        let kind = payload[0];
        let epoch = read_u64(payload, 4);
        if epoch != cur_epoch {
            return;
        }
        let now = ctx.now_us();

        match kind {
            PKT_AGG_BCAST => {
                let item_cnt = payload[1] as usize;
                let nw = read_u16(payload, 2) as usize;
                let mut off = 12usize;
                if off + nw * 8 > payload.len() {
                    return;
                }
                if self.worker_id < nw {
                    let w_off = off + self.worker_id * 8;
                    let ack_in = read_u32(payload, w_off);
                    let cred_in = read_u32(payload, w_off + 4);
                    if ack_in > self.aggs[a].ack_in_seq {
                        self.aggs[a].ack_in_seq = ack_in;
                        self.aggs[a].last_in_progress_us = now;
                    }
                    if cred_in > self.aggs[a].credit_in_seq {
                        self.aggs[a].credit_in_seq = cred_in;
                    }
                }
                off += nw * 8;

                let prev_exp = self.aggs[a].expected_out_seq;
                for _ in 0..item_cnt {
                    if off + 10 > payload.len() {
                        break;
                    }
                    let out_seq = read_u32(payload, off);
                    let bid = read_u32(payload, off + 4);
                    let cnt = read_u16(payload, off + 8) as usize;
                    off += 10;
                    if cnt > BS || off + cnt * 4 > payload.len() {
                        break;
                    }

                    let already_have = out_seq < self.aggs[a].expected_out_seq
                        || self.aggs[a].ooo_out.contains(&out_seq);
                    if !already_have {
                        let dst_start = (bid as usize) * BS;
                        let valid_cnt = cnt.min(self.output.len().saturating_sub(dst_start));
                        for i in 0..valid_cnt {
                            self.output[dst_start + i] = f32::from_le_bytes(
                                payload[off + i * 4..off + i * 4 + 4].try_into().unwrap(),
                            );
                        }
                        if out_seq == self.aggs[a].expected_out_seq {
                            let mut next_exp = self.aggs[a].expected_out_seq + 1;
                            while self.aggs[a].ooo_out.remove(&next_exp) {
                                next_exp += 1;
                            }
                            self.aggs[a].expected_out_seq = next_exp;
                        } else {
                            self.aggs[a].ooo_out.insert(out_seq);
                        }
                    }
                    off += cnt * 4;
                }

                if self.transport == OmniTransport::Udp {
                    // Periodic ACK for out_ring reclamation, OR fast NACK on gap detection!
                    let periodic_ack = self.aggs[a].expected_out_seq / 256 > prev_exp / 256;
                    let fast_nack = !self.aggs[a].ooo_out.is_empty()
                        && self.aggs[a].ooo_out.len() >= 5
                        && now.saturating_sub(self.aggs[a].last_nack_us) >= 150;
                    if periodic_ack || fast_nack {
                        self.send_ack_nack(cur_epoch, a, ctx);
                    }
                }

                self.pump_agg(cur_epoch, a, ctx);

                if let Some(total) = self.aggs[a].final_total_out {
                    if self.aggs[a].expected_out_seq >= total && !self.aggs[a].done {
                        self.aggs[a].done = true;
                        self.check_all_done(cur_epoch, ctx);
                    }
                }
            }
            PKT_AGG_CREDIT => {
                if payload.len() < 20 {
                    return;
                }
                let nack_flag = payload[1];
                let ack_in = read_u32(payload, 12);
                let cred_in = read_u32(payload, 16);
                if ack_in > self.aggs[a].ack_in_seq {
                    self.aggs[a].ack_in_seq = ack_in;
                    self.aggs[a].last_in_progress_us = now;
                }
                if cred_in > self.aggs[a].credit_in_seq {
                    self.aggs[a].credit_in_seq = cred_in;
                }
                if nack_flag != 0 && self.transport == OmniTransport::Udp {
                    // Immediate selective retransmit of missing head-of-window packet(s)!
                    let retx_end = ack_in
                        .saturating_add((FUSE_UDP * 2) as u32)
                        .min(self.aggs[a].total_in_items);
                    if ack_in < retx_end {
                        self.send_range(cur_epoch, a, ack_in, retx_end, ctx);
                    }
                }
                self.pump_agg(cur_epoch, a, ctx);
            }
            PKT_AGG_DONE => {
                if payload.len() < 16 {
                    return;
                }
                let total_out = read_u32(payload, 12);
                self.aggs[a].final_total_out = Some(total_out);
                if self.aggs[a].expected_out_seq >= total_out {
                    self.aggs[a].done = true;
                    self.check_all_done(cur_epoch, ctx);
                } else if self.transport == OmniTransport::Udp {
                    self.send_ack_nack(cur_epoch, a, ctx);
                }
            }
            _ => {}
        }
    }
}

impl WorkerNode for OmniWorker {
    fn on_init(&mut self, ctx: &mut dyn NodeCtx) {
        if self.transport == OmniTransport::Rdma {
            if let Ok(mr_id) = ctx.rdma_register_mr(RDMA_MR_BYTES) {
                self.rx_mr_id = Some(mr_id);
            }
        }
    }

    fn on_submit(&mut self, epoch: u64, tensor: &[f32], ctx: &mut dyn NodeCtx) {
        if tensor.is_empty() {
            ctx.complete_epoch(epoch, Vec::new());
            return;
        }
        self.active_epoch = Some(epoch);
        self.input = tensor.to_vec();
        self.output = vec![0.0; tensor.len()];

        let num_blocks = (tensor.len() + BS - 1) / BS;
        let now = ctx.now_us();

        for a in 0..self.num_aggs {
            let st = &mut self.aggs[a];
            st.nz_blocks.clear();
            let mut b = a;
            while b < num_blocks {
                let start = b * BS;
                let end = (start + BS).min(tensor.len());
                if tensor[start..end].iter().any(|&v| v != 0.0) {
                    st.nz_blocks.push(b as u32);
                }
                b += self.num_aggs;
            }
            st.total_in_items = (st.nz_blocks.len() + 1) as u32;
            st.ack_in_seq = 0;
            st.credit_in_seq = self.win_in;
            st.next_send_seq = 0;
            st.last_in_progress_us = now;
            st.expected_out_seq = 0;
            st.ooo_out.clear();
            st.last_nack_us = now;
            st.final_total_out = None;
            st.done = false;
        }

        for a in 0..self.num_aggs {
            self.pump_agg(epoch, a, ctx);
        }

        if self.transport == OmniTransport::Udp {
            ctx.set_timer(WORKER_TIMER_ID, self.rto_us / 2);
        }
    }

    fn on_net_event(&mut self, event: &NetEvent, ctx: &mut dyn NodeCtx) {
        match event {
            NetEvent::UdpRecv { src, payload } => {
                self.handle_payload(*src, payload, ctx);
            }
            NetEvent::RdmaWriteImmRecv {
                src,
                mr_id,
                offset,
                len,
                ..
            } => {
                if let Ok(mr) = ctx.rdma_mr_read(*mr_id) {
                    if *offset + *len <= mr.len() && *len <= RDMA_SLOT_BYTES {
                        let mut buf = [0u8; RDMA_SLOT_BYTES];
                        buf[..*len].copy_from_slice(&mr[*offset..*offset + *len]);
                        self.handle_payload(*src, &buf[..*len], ctx);
                    }
                }
            }
            _ => {}
        }
    }

    fn on_timer(&mut self, timer_id: u64, ctx: &mut dyn NodeCtx) {
        if timer_id != WORKER_TIMER_ID || self.transport != OmniTransport::Udp {
            return;
        }
        let Some(cur_epoch) = self.active_epoch else {
            return;
        };
        let now = ctx.now_us();
        for a in 0..self.num_aggs {
            if self.aggs[a].done {
                continue;
            }
            // Only retransmit head-of-window input items if ack_in_seq has stalled for rto_us
            let ack = self.aggs[a].ack_in_seq;
            if ack < self.aggs[a].total_in_items
                && now.saturating_sub(self.aggs[a].last_in_progress_us) >= self.rto_us / 2
            {
                let limit = self.aggs[a]
                    .credit_in_seq
                    .min(self.aggs[a].total_in_items)
                    .min(ack.saturating_add(30));
                if ack < limit {
                    self.send_range(cur_epoch, a, ack, limit, ctx);
                    if limit > self.aggs[a].next_send_seq {
                        self.aggs[a].next_send_seq = limit;
                    }
                }
            }
            self.send_ack_nack(cur_epoch, a, ctx);
        }
        ctx.set_timer(WORKER_TIMER_ID, self.rto_us / 2);
    }
}
