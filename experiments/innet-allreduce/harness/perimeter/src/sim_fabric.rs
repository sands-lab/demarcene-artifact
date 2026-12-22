//! Deterministic nanosecond-resolution discrete-event cluster fabric simulator (`SimFabric`).
//!
//! Models homogeneous full-duplex NICs (10/100 Gbps), Ethernet MTU (1500 B), base RTT,
//! UDP loss/reordering/duplication, lossless FIFO RDMA RC with RoCE v2 PMTU framing and
//! per-WQE PCIe/doorbell tax, and reliable TCP with realistic AIMD cwnd backoff + HoL
//! blocking under packet loss.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::time::Instant;

use crate::mem_tracker;
use crate::{
    AggregatorNode, ClusterConfig, InNetAllReduceInterior, NetError, NetEvent, NodeCtx, NodeId,
    WorkerNode, MAX_RDMA_MSG_BYTES, MAX_TCP_SEND_BYTES,
};

const MAX_SIM_MR_BYTES_PER_NODE: usize = 64 * 1024 * 1024; // Host OOM safety cap (64 MiB)
const MAX_EVENTS_PER_EPOCH: u64 = 30_000_000;

// ConnectX-5 RoCE v2 HCA hardware constants (matching `cluster_bin/csrc/rdma_shim.{h,c}`)
const HCA_TX_DEPTH: usize = 64;
const HCA_RX_DEPTH: usize = 128;
const HCA_RX_RNR_SOFT: usize = 64;
const HCA_MAX_WQE_CHUNK: usize = 264 * 1024 - 20; // RDMA_MAX_CHUNK
const HCA_NIC_INGRESS_BYTES: usize = 4 * 1024 * 1024; // 4 MiB shared NIC ingress/CQ headroom while CPU busy
const HCA_RNR_SOFT_NS: u64 = 2_000_000; // 2.0 ms RoCE v2 RNR NAK retry cycle
const HCA_RNR_HARD_NS: u64 = 3_000_000; // 3.0 ms RoCE v2 hard RQ-full RNR retry cycle

/// Hardware fidelity configuration for `SimFabric`.
#[derive(Debug, Clone, Copy, Default)]
pub struct FabricModel {
    /// Host CPU callback metering scale (`0.0` = pure network physics, `1.0` = real host CPU).
    pub cpu_time_scale: f64,
    /// Enable ConnectX-5 finite QP queue depths (`TX_DEPTH=64`, `RX_DEPTH=128`), RoCE v2 RNR
    /// backpressure, TX staging copy, and dual-socket NUMA/PCIe memory contention.
    pub hca_model: bool,
}

#[inline]
fn hw_wqe_count(payload_len: usize) -> usize {
    ((payload_len.max(1) + HCA_MAX_WQE_CHUNK - 1) / HCA_MAX_WQE_CHUNK).max(1)
}

/// Deterministic SplitMix64 PRNG (zero external crate dependencies, identical across OS/arch).
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        // Uniform in [0.0, 1.0)
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    pub fn range_u64(&mut self, max_exclusive: u64) -> u64 {
        if max_exclusive == 0 {
            0
        } else {
            self.next_u64() % max_exclusive
        }
    }
}

/// Fault & network physics parameters for a single simulation run.
#[derive(Debug, Clone)]
pub struct FabricPhysics {
    pub udp_loss_rate: f64,
    pub udp_reorder_jitter_us: u64,
    pub udp_dup_rate: f64,
    /// Optional burst loss probability (triggers a short 3-packet drop burst on a link).
    pub burst_loss_prob: f64,
    /// Random worker submit stagger in microseconds (0..=submit_stagger_us).
    pub submit_stagger_us: u64,
    /// Hard simulated-time deadline per epoch in milliseconds.
    pub epoch_deadline_ms: f64,
    /// Seed for deterministic fault injection.
    pub seed: u64,
}

impl Default for FabricPhysics {
    fn default() -> Self {
        Self {
            udp_loss_rate: 0.01,
            udp_reorder_jitter_us: 40,
            udp_dup_rate: 0.002,
            burst_loss_prob: 0.0,
            submit_stagger_us: 10,
            epoch_deadline_ms: 5000.0,
            seed: 0xE7_2026_0001,
        }
    }
}

/// Transport & wire telemetry accumulated across a scenario run.
#[derive(Debug, Clone, Default)]
pub struct FabricStats {
    pub udp_wire_bytes: u64,
    pub udp_packets: u64,
    pub udp_dropped: u64,
    pub udp_duped: u64,
    pub rdma_wire_bytes: u64,
    pub rdma_wqes: u64,
    pub tcp_wire_bytes: u64,
    pub tcp_segments: u64,
    pub tcp_retransmits: u64,
    pub total_events: u64,
    pub worker_cpu_ns: u64,
    pub agg_cpu_ns: u64,
    pub rdma_tx_stall_ns: u64,
    pub rdma_tx_full_events: u64,
    pub rdma_rnr_stall_ns: u64,
    pub rdma_rnr_events: u64,
}

impl FabricStats {
    pub fn total_wire_bytes(&self) -> u64 {
        self.udp_wire_bytes
            .saturating_add(self.rdma_wire_bytes)
            .saturating_add(self.tcp_wire_bytes)
    }
}

/// Outcome of a single simulated collective epoch.
#[derive(Debug, Clone)]
pub struct EpochOutcome {
    pub epoch: u64,
    pub completed: bool,
    pub numerical_ok: bool,
    pub max_abs_err: f64,
    pub max_rel_err: f64,
    pub completion_ms: f64,
    pub detail: String,
}

/// Complete outcome of running a multi-epoch scenario through `SimFabric`.
#[derive(Debug, Clone)]
pub struct SimRunOutcome {
    pub epochs: Vec<EpochOutcome>,
    pub all_completed: bool,
    pub all_numerical_ok: bool,
    pub multi_epoch_ok: bool,
    pub agg_peak_bytes: Vec<usize>,
    pub agg_max_peak_bytes: usize,
    pub agg_budget_ok: bool,
    pub total_completion_ms: f64,
    pub stats: FabricStats,
    pub error_detail: String,
}

enum EventPayload {
    Submit {
        epoch: u64,
        worker_id: usize,
    },
    UdpDeliver {
        src: NodeId,
        payload: Vec<u8>,
    },
    RdmaWriteImmDeliver {
        src: NodeId,
        mr_id: u32,
        offset: usize,
        data: Vec<u8>,
        imm: u32,
        wr_id: u64,
    },
    RdmaSendDeliver {
        src: NodeId,
        payload: Vec<u8>,
        wr_id: u64,
    },
    RdmaSendCqe {
        dst: NodeId,
        wr_id: u64,
    },
    RdmaRnrRetry {
        src_idx: usize,
    },
    TcpDeliver {
        src: NodeId,
        data: Vec<u8>,
    },
    Timer {
        timer_id: u64,
        generation: u64,
    },
    CpuDrain,
}

struct SimEvent {
    time_ns: u64,
    seq: u64,
    target: NodeId,
    payload: EventPayload,
}

impl PartialEq for SimEvent {
    fn eq(&self, other: &Self) -> bool {
        self.time_ns == other.time_ns && self.seq == other.seq
    }
}
impl Eq for SimEvent {}

impl PartialOrd for SimEvent {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for SimEvent {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse order for BinaryHeap (min-heap on time_ns, then seq)
        other
            .time_ns
            .cmp(&self.time_ns)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

#[derive(Debug, Clone)]
struct TcpConnState {
    cwnd_bytes: f64,
    stream_deliver_ns: u64,
}

#[derive(Default)]
struct QpHcaState {
    tx_inflight_cqe_ns: VecDeque<u64>,
    rx_queued_wqes: usize,
    rnr_resume_ns: u64,
    rnr_timer_scheduled: bool,
    rnr_hold_queue: VecDeque<EventPayload>,
}

struct NodeState {
    tx_free_ns: u64,
    rx_free_ns: u64,
    rdma_wqe_free_ns: u64,
    cpu_busy_until_ns: u64,
    cpu_queue: VecDeque<EventPayload>,
    cpu_wakeup_scheduled: bool,
    rx_queued_bytes: usize,
    burst_drop_remaining: u32,
    next_mr_id: u32,
    mrs: HashMap<u32, Vec<u8>>,
    total_mr_bytes: usize,
    timer_gens: HashMap<u64, u64>,
}

impl NodeState {
    fn new() -> Self {
        Self {
            tx_free_ns: 0,
            rx_free_ns: 0,
            rdma_wqe_free_ns: 0,
            cpu_busy_until_ns: 0,
            cpu_queue: VecDeque::new(),
            cpu_wakeup_scheduled: false,
            rx_queued_bytes: 0,
            burst_drop_remaining: 0,
            next_mr_id: 0,
            mrs: HashMap::new(),
            total_mr_bytes: 0,
            timer_gens: HashMap::new(),
        }
    }
}

struct FabricCore {
    cfg: ClusterConfig,
    phys: FabricPhysics,
    cpu_time_scale: f64,
    hca_model: bool,
    now_ns: u64,
    cb_time_ns: u64,
    next_seq: u64,
    rng: Rng,
    nodes: Vec<NodeState>, // 0..N = workers, N..N+A = aggregators
    qp_rx_order_ns: HashMap<(usize, usize), u64>,
    qp_hca: HashMap<(usize, usize), QpHcaState>,
    tcp_conns: HashMap<(usize, usize), TcpConnState>,
    events: BinaryHeap<SimEvent>,
    stats: FabricStats,
    /// Per-worker completed output for the currently active epoch: (epoch, reduced_vec)
    completed_outputs: Vec<Option<(u64, Vec<f32>)>>,
    worker_finish_ns: Vec<u64>,
    completion_error: Option<String>,
    active_epoch: u64,
}

impl FabricCore {
    fn new(cfg: ClusterConfig, phys: FabricPhysics, model: FabricModel) -> Self {
        let total = cfg.num_workers + cfg.num_aggregators;
        let mut nodes = Vec::with_capacity(total);
        for _ in 0..total {
            nodes.push(NodeState::new());
        }
        let rng = Rng::new(phys.seed);
        let num_workers = cfg.num_workers;
        Self {
            cfg,
            phys,
            cpu_time_scale: model.cpu_time_scale,
            hca_model: model.hca_model,
            now_ns: 0,
            cb_time_ns: 0,
            next_seq: 0,
            rng,
            nodes,
            qp_rx_order_ns: HashMap::new(),
            qp_hca: HashMap::new(),
            tcp_conns: HashMap::new(),
            events: BinaryHeap::new(),
            stats: FabricStats::default(),
            completed_outputs: vec![None; num_workers],
            worker_finish_ns: vec![0; num_workers],
            completion_error: None,
            active_epoch: 0,
        }
    }

    #[inline]
    fn node_index(&self, id: NodeId) -> Option<usize> {
        match id {
            NodeId::Worker(w) if w < self.cfg.num_workers => Some(w),
            NodeId::Aggregator(a) if a < self.cfg.num_aggregators => Some(self.cfg.num_workers + a),
            _ => None,
        }
    }

    #[inline]
    fn ser_ns(&self, wire_bytes: usize) -> u64 {
        let bits = (wire_bytes as f64) * 8.0;
        (bits / self.cfg.link_bandwidth_gbps).ceil().max(1.0) as u64
    }

    #[inline]
    fn one_way_prop_ns(&self) -> u64 {
        (self.cfg.base_rtt_us * 1000) / 2
    }

    #[inline]
    fn min_udp_pkt_ns(&self) -> u64 {
        // ~8.3 Mpps at 100G (120 ns), ~0.83 Mpps at 10G (1200 ns)
        ((12000.0 / self.cfg.link_bandwidth_gbps).round() as u64).max(80)
    }

    fn push_event(&mut self, time_ns: u64, target: NodeId, payload: EventPayload) {
        let seq = self.next_seq;
        self.next_seq += 1;
        self.events.push(SimEvent {
            time_ns,
            seq,
            target,
            payload,
        });
    }

    fn handle_udp_send(
        &mut self,
        src_id: NodeId,
        dst_id: NodeId,
        payload: &[u8],
    ) -> Result<(), NetError> {
        if payload.len() > self.cfg.max_udp_payload {
            return Err(NetError::MtuExceeded {
                len: payload.len(),
                max: self.cfg.max_udp_payload,
            });
        }
        let src_idx = self.node_index(src_id).ok_or(NetError::InvalidDestination)?;
        let dst_idx = self.node_index(dst_id).ok_or(NetError::InvalidDestination)?;

        // Ethernet L1+L2+IPv4+UDP wire bytes (minimum 84 B on wire)
        let wire_bytes = (payload.len() + 66).max(84);
        let ser = self.ser_ns(wire_bytes);
        let tx_dur = ser.max(self.min_udp_pkt_ns());

        let tx_start = self.cb_time_ns.max(self.nodes[src_idx].tx_free_ns);
        let tx_end = tx_start + tx_dur;
        self.nodes[src_idx].tx_free_ns = tx_end;

        self.stats.udp_wire_bytes += wire_bytes as u64;
        self.stats.udp_packets += 1;

        // Fault injection: burst + independent loss
        let mut dropped = false;
        if self.phys.udp_loss_rate > 0.0 {
            if self.nodes[src_idx].burst_drop_remaining > 0 {
                self.nodes[src_idx].burst_drop_remaining -= 1;
                dropped = true;
            } else if self.phys.burst_loss_prob > 0.0
                && self.rng.next_f64() < self.phys.burst_loss_prob
            {
                self.nodes[src_idx].burst_drop_remaining = 2;
                dropped = true;
            } else if self.rng.next_f64() < self.phys.udp_loss_rate {
                dropped = true;
            }
        }
        if dropped {
            self.stats.udp_dropped += 1;
            return Ok(());
        }

        let prop = self.one_way_prop_ns();
        let jitter = if self.phys.udp_loss_rate > 0.0 && self.phys.udp_reorder_jitter_us > 0 {
            self.rng.range_u64(self.phys.udp_reorder_jitter_us * 1000 + 1)
        } else {
            0
        };
        let rx_arrive = tx_end + prop + jitter;
        let rx_start = rx_arrive.max(self.nodes[dst_idx].rx_free_ns);
        let rx_end = rx_start + tx_dur;
        self.nodes[dst_idx].rx_free_ns = rx_end;

        self.push_event(
            rx_end,
            dst_id,
            EventPayload::UdpDeliver {
                src: src_id,
                payload: payload.to_vec(),
            },
        );

        // Occasional delayed duplicate packet (tests idempotency & multi-epoch isolation)
        if self.phys.udp_loss_rate > 0.0
            && self.phys.udp_dup_rate > 0.0
            && self.rng.next_f64() < self.phys.udp_dup_rate
        {
            self.stats.udp_duped += 1;
            let dup_delay = 50_000 + self.rng.range_u64(250_000); // +50..300 us
            let dup_time = rx_end + dup_delay;
            self.push_event(
                dup_time,
                dst_id,
                EventPayload::UdpDeliver {
                    src: src_id,
                    payload: payload.to_vec(),
                },
            );
        }
        Ok(())
    }

    fn handle_rdma_tx_timing(
        &mut self,
        src_idx: usize,
        dst_idx: usize,
        payload_len: usize,
    ) -> (u64, u64) {
        let pmtu = self.cfg.rdma_pmtu_bytes.max(256);
        let num_pkts = (payload_len.max(1) + pmtu - 1) / pmtu;
        // RoCE v2 L1+Eth+IPv4+UDP+BTH+ICRC = 78 B per packet
        let wire_bytes = payload_len + num_pkts * 78;
        let ser = self.ser_ns(wire_bytes);

        let mut hw_wqes = 1usize;
        let mut rnr_resume_ns = 0u64;
        if self.hca_model {
            hw_wqes = hw_wqe_count(payload_len);
            // Realistic pinned TX-ring staging memcpy (~16 GB/s DRAM bandwidth)
            self.cb_time_ns = self.cb_time_ns.saturating_add((payload_len as u64) / 16);

            // Finite per-QP send queue depth (TX_DEPTH = 64 in rdma_shim.c):
            // posting beyond 64 in-flight WQEs blocks sender CPU until earliest CQE completes.
            let qp = self.qp_hca.entry((src_idx, dst_idx)).or_default();
            while let Some(&t) = qp.tx_inflight_cqe_ns.front() {
                if t <= self.cb_time_ns {
                    qp.tx_inflight_cqe_ns.pop_front();
                } else {
                    break;
                }
            }
            while qp.tx_inflight_cqe_ns.len() + hw_wqes > HCA_TX_DEPTH {
                if let Some(t_cqe) = qp.tx_inflight_cqe_ns.pop_front() {
                    if t_cqe > self.cb_time_ns {
                        let stall = t_cqe - self.cb_time_ns;
                        self.cb_time_ns = t_cqe;
                        self.stats.rdma_tx_stall_ns += stall;
                        self.stats.rdma_tx_full_events += 1;
                    }
                    while let Some(&t) = qp.tx_inflight_cqe_ns.front() {
                        if t <= self.cb_time_ns {
                            qp.tx_inflight_cqe_ns.pop_front();
                        } else {
                            break;
                        }
                    }
                } else {
                    break;
                }
            }
            rnr_resume_ns = qp.rnr_resume_ns;
        }

        // Per-WQE PCIe doorbell + HCA issue rate tax
        let wqe_start = self.cb_time_ns.max(self.nodes[src_idx].rdma_wqe_free_ns);
        self.nodes[src_idx].rdma_wqe_free_ns =
            wqe_start + self.cfg.rdma_wqe_interval_ns * (hw_wqes as u64);

        let tx_start = (wqe_start + self.cfg.rdma_doorbell_ns)
            .max(self.nodes[src_idx].tx_free_ns)
            .max(rnr_resume_ns);
        let tx_end = tx_start + ser;
        self.nodes[src_idx].tx_free_ns = tx_end;

        // Hardware lossless RoCE v2 pause/retransmit tail under fabric loss
        let hw_retrans_ns = if self.phys.udp_loss_rate > 0.0
            && self.rng.next_f64() < (self.phys.udp_loss_rate * 0.20)
        {
            (self.cfg.base_rtt_us * 1000) / 2
        } else {
            0
        };

        let rx_arrive = tx_end + self.one_way_prop_ns() + hw_retrans_ns;
        let prev_qp = *self.qp_rx_order_ns.get(&(src_idx, dst_idx)).unwrap_or(&0);
        let rx_start = rx_arrive
            .max(self.nodes[dst_idx].rx_free_ns)
            .max(prev_qp);
        // 300 ns CQE DMA completion overhead
        let rx_end = rx_start + ser + 300;
        self.nodes[dst_idx].rx_free_ns = rx_end;
        self.qp_rx_order_ns.insert((src_idx, dst_idx), rx_end);

        self.stats.rdma_wire_bytes += wire_bytes as u64;
        self.stats.rdma_wqes += hw_wqes as u64;

        let cqe_ns = if self.hca_model {
            // RDMA RC send CQE completes only after remote HCA returns the RC ACK (~1 RTT)
            let ack_ns = rx_end + self.one_way_prop_ns() + 300;
            let qp = self.qp_hca.entry((src_idx, dst_idx)).or_default();
            for _ in 0..hw_wqes {
                qp.tx_inflight_cqe_ns.push_back(ack_ns);
            }
            ack_ns
        } else {
            tx_end + 300
        };
        (cqe_ns, rx_end)
    }

    fn handle_rdma_write_with_imm(
        &mut self,
        src_id: NodeId,
        dst_id: NodeId,
        remote_mr_id: u32,
        remote_offset: usize,
        data: &[u8],
        imm: u32,
        wr_id: u64,
    ) -> Result<(), NetError> {
        if data.len() > MAX_RDMA_MSG_BYTES {
            return Err(NetError::InvalidPayloadSize {
                len: data.len(),
                max: MAX_RDMA_MSG_BYTES,
            });
        }
        let src_idx = self.node_index(src_id).ok_or(NetError::InvalidDestination)?;
        let dst_idx = self.node_index(dst_id).ok_or(NetError::InvalidDestination)?;

        // Validate remote MR bounds
        let mr_len = self.nodes[dst_idx]
            .mrs
            .get(&remote_mr_id)
            .map(|m| m.len())
            .ok_or(NetError::InvalidMrAccess)?;
        if remote_offset.saturating_add(data.len()) > mr_len {
            return Err(NetError::InvalidMrAccess);
        }

        let (cqe_ns, rx_end) = self.handle_rdma_tx_timing(src_idx, dst_idx, data.len());
        let defer_wr_id = if self.hca_model { wr_id } else { 0 };
        self.push_event(
            rx_end,
            dst_id,
            EventPayload::RdmaWriteImmDeliver {
                src: src_id,
                mr_id: remote_mr_id,
                offset: remote_offset,
                data: data.to_vec(),
                imm,
                wr_id: defer_wr_id,
            },
        );
        if !self.hca_model && wr_id != 0 {
            self.push_event(cqe_ns, src_id, EventPayload::RdmaSendCqe { dst: dst_id, wr_id });
        }
        Ok(())
    }

    fn handle_rdma_send(
        &mut self,
        src_id: NodeId,
        dst_id: NodeId,
        data: &[u8],
        wr_id: u64,
    ) -> Result<(), NetError> {
        if data.len() > MAX_RDMA_MSG_BYTES {
            return Err(NetError::InvalidPayloadSize {
                len: data.len(),
                max: MAX_RDMA_MSG_BYTES,
            });
        }
        let src_idx = self.node_index(src_id).ok_or(NetError::InvalidDestination)?;
        let dst_idx = self.node_index(dst_id).ok_or(NetError::InvalidDestination)?;

        let (cqe_ns, rx_end) = self.handle_rdma_tx_timing(src_idx, dst_idx, data.len());
        let defer_wr_id = if self.hca_model { wr_id } else { 0 };
        self.push_event(
            rx_end,
            dst_id,
            EventPayload::RdmaSendDeliver {
                src: src_id,
                payload: data.to_vec(),
                wr_id: defer_wr_id,
            },
        );
        if !self.hca_model && wr_id != 0 {
            self.push_event(cqe_ns, src_id, EventPayload::RdmaSendCqe { dst: dst_id, wr_id });
        }
        Ok(())
    }

    fn handle_tcp_send(
        &mut self,
        src_id: NodeId,
        dst_id: NodeId,
        data: &[u8],
    ) -> Result<(), NetError> {
        if data.is_empty() || data.len() > MAX_TCP_SEND_BYTES {
            return Err(NetError::InvalidPayloadSize {
                len: data.len(),
                max: MAX_TCP_SEND_BYTES,
            });
        }
        let src_idx = self.node_index(src_id).ok_or(NetError::InvalidDestination)?;
        let dst_idx = self.node_index(dst_id).ok_or(NetError::InvalidDestination)?;

        const MSS: usize = 1448;
        const TCP_HDR: usize = 90; // Eth+IP+TCP+TS+IFG
        let num_segs = (data.len() + MSS - 1) / MSS;
        let rtt_ns = (self.cfg.base_rtt_us * 1000).max(10_000);
        // Max cwnd = 2 * BDP (capped at 4 MiB)
        let bdp_bytes = (self.cfg.link_bandwidth_gbps * 1e9 / 8.0) * (rtt_ns as f64 * 1e-9);
        let max_cwnd = (bdp_bytes * 2.0).clamp(64.0 * 1024.0, 4.0 * 1024.0 * 1024.0);

        let (mut cwnd, prev_stream) = {
            let conn = self
                .tcp_conns
                .entry((src_idx, dst_idx))
                .or_insert(TcpConnState {
                    cwnd_bytes: (10 * MSS) as f64,
                    stream_deliver_ns: 0,
                });
            (conn.cwnd_bytes, conn.stream_deliver_ns)
        };

        let mut retransmits: u64 = 0;
        let mut hol_penalty_ns: u64 = 0;
        let mut pacing_ns_acc: f64 = 0.0;

        for _ in 0..num_segs {
            pacing_ns_acc += ((MSS as f64) / cwnd) * (rtt_ns as f64);
            if self.phys.udp_loss_rate > 0.0 && self.rng.next_f64() < self.phys.udp_loss_rate {
                retransmits += 1;
                // Reno/CUBIC loss event: cwnd reduction + 1.5 RTT HoL stall
                cwnd = (cwnd * 0.5).max((2 * MSS) as f64);
                hol_penalty_ns += (rtt_ns * 3) / 2;
            } else {
                // AIMD additive increase (+1 MSS per RTT)
                cwnd = (cwnd + (MSS as f64) * ((MSS as f64) / cwnd)).min(max_cwnd);
            }
        }

        let wire_bytes = data.len() + num_segs * TCP_HDR + (retransmits as usize) * (MSS + TCP_HDR);
        let ser = self.ser_ns(wire_bytes);
        // Kernel TCP stack processing overhead (~300 ns per MSS -> ~38 Gbps max single-flow)
        let kernel_tax = (num_segs as u64) * 300;
        let pacing_ns = pacing_ns_acc as u64;

        let tx_start = self.cb_time_ns.max(self.nodes[src_idx].tx_free_ns);
        let tx_end = tx_start + ser.max(kernel_tax);
        self.nodes[src_idx].tx_free_ns = tx_end;

        let raw_arrive = tx_end + self.one_way_prop_ns();
        let stream_start = raw_arrive.max(prev_stream);
        let stream_end = stream_start + pacing_ns.max(ser) + hol_penalty_ns;
        if let Some(conn) = self.tcp_conns.get_mut(&(src_idx, dst_idx)) {
            conn.cwnd_bytes = cwnd;
            conn.stream_deliver_ns = stream_end;
        }

        let rx_start = stream_end.max(self.nodes[dst_idx].rx_free_ns);
        let rx_end = rx_start + ser;
        self.nodes[dst_idx].rx_free_ns = rx_end;

        self.stats.tcp_wire_bytes += wire_bytes as u64;
        self.stats.tcp_segments += num_segs as u64;
        self.stats.tcp_retransmits += retransmits;

        self.push_event(
            rx_end,
            dst_id,
            EventPayload::TcpDeliver {
                src: src_id,
                data: data.to_vec(),
            },
        );
        Ok(())
    }
}

struct SimNodeCtx<'a> {
    core: &'a mut FabricCore,
    node_id: NodeId,
    node_idx: usize,
    cb_start: Option<Instant>,
    sim_overhead_ns: u64,
    cb_stall_ns: u64,
    dma_contention_scale: f64,
}

impl<'a> SimNodeCtx<'a> {
    #[inline]
    fn new(core: &'a mut FabricCore, node_id: NodeId, node_idx: usize) -> Self {
        let cb_start = if core.cpu_time_scale > 0.0 {
            Some(Instant::now())
        } else {
            None
        };
        let dma_contention_scale = if core.hca_model {
            let tx_active = core.nodes[node_idx].tx_free_ns > core.now_ns;
            let rx_active = core.nodes[node_idx].rx_free_ns > core.now_ns;
            match (tx_active, rx_active) {
                (true, true) => 1.15,
                (true, false) | (false, true) => 1.08,
                (false, false) => 1.0,
            }
        } else {
            1.0
        };
        core.cb_time_ns = core.now_ns;
        Self {
            core,
            node_id,
            node_idx,
            cb_start,
            sim_overhead_ns: 0,
            cb_stall_ns: 0,
            dma_contention_scale,
        }
    }

    #[inline]
    fn pure_cb_ns(&self) -> u64 {
        if let Some(t0) = self.cb_start {
            let raw = (t0.elapsed().as_nanos() as u64).saturating_sub(self.sim_overhead_ns);
            ((raw as f64) * self.core.cpu_time_scale * self.dma_contention_scale).round() as u64
        } else {
            0
        }
    }

    #[inline]
    fn sync_cb_time(&mut self) -> u64 {
        let t = self
            .core
            .now_ns
            .saturating_add(self.pure_cb_ns())
            .saturating_add(self.cb_stall_ns);
        self.core.cb_time_ns = t;
        t
    }

    #[inline]
    fn with_sim_op<T>(&mut self, f: impl FnOnce(&mut FabricCore, u64) -> T) -> T {
        if self.cb_start.is_some() {
            let op_t0 = Instant::now();
            let t = self.sync_cb_time();
            let res = mem_tracker::with_paused(|| f(self.core, t));
            if self.core.cb_time_ns > t {
                self.cb_stall_ns = self
                    .cb_stall_ns
                    .saturating_add(self.core.cb_time_ns - t);
            }
            self.sim_overhead_ns = self
                .sim_overhead_ns
                .saturating_add(op_t0.elapsed().as_nanos() as u64);
            res
        } else {
            self.core.cb_time_ns = self.core.now_ns;
            let t = self.core.now_ns;
            mem_tracker::with_paused(|| f(self.core, t))
        }
    }

    #[inline]
    fn finish(self) {
        if self.cb_start.is_some() {
            let dt_cpu = self.pure_cb_ns();
            let done_ns = self
                .core
                .now_ns
                .saturating_add(dt_cpu)
                .saturating_add(self.cb_stall_ns);
            if done_ns > self.core.nodes[self.node_idx].cpu_busy_until_ns {
                self.core.nodes[self.node_idx].cpu_busy_until_ns = done_ns;
            }
            match self.node_id {
                NodeId::Worker(_) => self.core.stats.worker_cpu_ns += dt_cpu,
                NodeId::Aggregator(_) => self.core.stats.agg_cpu_ns += dt_cpu,
            }
        }
    }
}

impl<'a> NodeCtx for SimNodeCtx<'a> {
    fn self_id(&self) -> NodeId {
        self.node_id
    }

    fn now_us(&self) -> u64 {
        self.core
            .now_ns
            .saturating_add(self.pure_cb_ns())
            .saturating_add(self.cb_stall_ns)
            / 1000
    }

    fn set_timer(&mut self, timer_id: u64, delay_us: u64) {
        let node_id = self.node_id;
        let node_idx = self.node_idx;
        self.with_sim_op(|core, t_ns| {
            let gen = {
                let entry = core.nodes[node_idx]
                    .timer_gens
                    .entry(timer_id)
                    .or_insert(0);
                *entry = entry.wrapping_add(1);
                *entry
            };
            let fire_ns = t_ns.saturating_add(delay_us.max(1) * 1000);
            core.push_event(
                fire_ns,
                node_id,
                EventPayload::Timer {
                    timer_id,
                    generation: gen,
                },
            );
        });
    }

    fn cancel_timer(&mut self, timer_id: u64) {
        let node_idx = self.node_idx;
        self.with_sim_op(|core, _| {
            if let Some(entry) = core.nodes[node_idx].timer_gens.get_mut(&timer_id) {
                *entry = entry.wrapping_add(1);
            }
        });
    }

    fn udp_send(&mut self, dst: NodeId, payload: &[u8]) -> Result<(), NetError> {
        let node_id = self.node_id;
        self.with_sim_op(|core, _| core.handle_udp_send(node_id, dst, payload))
    }

    fn rdma_register_mr(&mut self, size_bytes: usize) -> Result<u32, NetError> {
        let node_id = self.node_id;
        let node_idx = self.node_idx;
        self.with_sim_op(|core, _| {
            if size_bytes == 0 {
                return Err(NetError::MrRegistrationFailed(
                    "MR size must be > 0".to_string(),
                ));
            }
            let node = &mut core.nodes[node_idx];
            if node.total_mr_bytes.saturating_add(size_bytes) > MAX_SIM_MR_BYTES_PER_NODE {
                return Err(NetError::MrRegistrationFailed(format!(
                    "MR total {} exceeds host safety cap {}",
                    node.total_mr_bytes.saturating_add(size_bytes),
                    MAX_SIM_MR_BYTES_PER_NODE
                )));
            }
            let mr_id = node.next_mr_id;
            node.next_mr_id += 1;
            node.mrs.insert(mr_id, vec![0u8; size_bytes]);
            node.total_mr_bytes += size_bytes;
            if let NodeId::Aggregator(a) = node_id {
                mem_tracker::add_mr_bytes(a, size_bytes);
            }
            Ok(mr_id)
        })
    }

    fn rdma_deregister_mr(&mut self, mr_id: u32) -> Result<(), NetError> {
        let node_id = self.node_id;
        let node_idx = self.node_idx;
        self.with_sim_op(|core, _| {
            let node = &mut core.nodes[node_idx];
            if let Some(buf) = node.mrs.remove(&mr_id) {
                let sz = buf.len();
                node.total_mr_bytes = node.total_mr_bytes.saturating_sub(sz);
                if let NodeId::Aggregator(a) = node_id {
                    mem_tracker::sub_mr_bytes(a, sz);
                }
                Ok(())
            } else {
                Err(NetError::UnknownMr(mr_id))
            }
        })
    }

    fn rdma_mr_read(&self, mr_id: u32) -> Result<&[u8], NetError> {
        self.core.nodes[self.node_idx]
            .mrs
            .get(&mr_id)
            .map(|v| v.as_slice())
            .ok_or(NetError::UnknownMr(mr_id))
    }

    fn rdma_mr_write_local(&mut self, mr_id: u32) -> Result<&mut [u8], NetError> {
        self.core.nodes[self.node_idx]
            .mrs
            .get_mut(&mr_id)
            .map(|v| v.as_mut_slice())
            .ok_or(NetError::UnknownMr(mr_id))
    }

    fn rdma_write_with_imm(
        &mut self,
        dst: NodeId,
        remote_mr_id: u32,
        remote_offset: usize,
        data: &[u8],
        imm: u32,
        wr_id: u64,
    ) -> Result<(), NetError> {
        let node_id = self.node_id;
        self.with_sim_op(|core, _| {
            core.handle_rdma_write_with_imm(
                node_id,
                dst,
                remote_mr_id,
                remote_offset,
                data,
                imm,
                wr_id,
            )
        })
    }

    fn rdma_send(&mut self, dst: NodeId, data: &[u8], wr_id: u64) -> Result<(), NetError> {
        let node_id = self.node_id;
        self.with_sim_op(|core, _| core.handle_rdma_send(node_id, dst, data, wr_id))
    }

    fn tcp_send(&mut self, dst: NodeId, data: &[u8]) -> Result<(), NetError> {
        let node_id = self.node_id;
        self.with_sim_op(|core, _| core.handle_tcp_send(node_id, dst, data))
    }

    fn complete_epoch(&mut self, epoch: u64, reduced: Vec<f32>) {
        let node_id = self.node_id;
        self.with_sim_op(|core, t_ns| {
            if let NodeId::Worker(w) = node_id {
                if epoch != core.active_epoch {
                    if core.completion_error.is_none() {
                        core.completion_error = Some(format!(
                            "worker {w} completed wrong epoch {epoch} (expected active_epoch={})",
                            core.active_epoch
                        ));
                    }
                    return;
                }
                if core.completed_outputs[w].is_some() {
                    if core.completion_error.is_none() {
                        core.completion_error = Some(format!(
                            "worker {w} called complete_epoch({epoch}) more than once"
                        ));
                    }
                    return;
                }
                core.completed_outputs[w] = Some((epoch, reduced));
                core.worker_finish_ns[w] = t_ns;
            }
        });
    }
}

/// Run a multi-epoch collective scenario on `interior` under exact `cfg` + `phys`
/// (with `cpu_time_scale = 0.0`, i.e., pure network physics).
pub fn run_sim(
    interior: &dyn InNetAllReduceInterior,
    cfg: &ClusterConfig,
    phys: &FabricPhysics,
    epoch_inputs: &[Vec<Vec<f32>>],
) -> SimRunOutcome {
    run_sim_with_cpu(interior, cfg, phys, epoch_inputs, 0.0)
}

/// Run a multi-epoch collective scenario with optional real host CPU callback metering
/// (`cpu_time_scale > 0.0` charges real per-node callback duration onto each node's
/// serialized CPU clock, delaying outgoing NIC transmissions and epoch completion).
pub fn run_sim_with_cpu(
    interior: &dyn InNetAllReduceInterior,
    cfg: &ClusterConfig,
    phys: &FabricPhysics,
    epoch_inputs: &[Vec<Vec<f32>>],
    cpu_time_scale: f64,
) -> SimRunOutcome {
    run_sim_with_model(
        interior,
        cfg,
        phys,
        epoch_inputs,
        FabricModel {
            cpu_time_scale,
            hca_model: false,
        },
    )
}

#[inline]
fn rdma_deliver_meta(payload: &EventPayload) -> Option<(NodeId, usize, usize, u64)> {
    match payload {
        EventPayload::RdmaSendDeliver {
            src,
            payload,
            wr_id,
        } => Some((*src, payload.len(), hw_wqe_count(payload.len()), *wr_id)),
        EventPayload::RdmaWriteImmDeliver {
            src,
            data,
            wr_id,
            ..
        } => Some((*src, data.len(), hw_wqe_count(data.len()), *wr_id)),
        _ => None,
    }
}

/// Run a multi-epoch collective scenario under a full `FabricModel` (host CPU metering +
/// optional ConnectX-5 HCA finite QP depths, RoCE v2 RNR backpressure, and NUMA/PCIe contention).
pub fn run_sim_with_model(
    interior: &dyn InNetAllReduceInterior,
    cfg: &ClusterConfig,
    phys: &FabricPhysics,
    epoch_inputs: &[Vec<Vec<f32>>],
    model: FabricModel,
) -> SimRunOutcome {
    mem_tracker::reset_all();
    let mut core = FabricCore::new(cfg.clone(), phys.clone(), model);

    let mut workers: Vec<Box<dyn WorkerNode>> = (0..cfg.num_workers)
        .map(|w| interior.create_worker(w, cfg))
        .collect();

    let mut aggregators: Vec<Box<dyn AggregatorNode>> = (0..cfg.num_aggregators)
        .map(|a| mem_tracker::with_aggregator(a, || interior.create_aggregator(a, cfg)))
        .collect();

    // Initialize workers and aggregators (allowing MR registration before epoch 0)
    for w in 0..cfg.num_workers {
        let mut ctx = SimNodeCtx::new(&mut core, NodeId::Worker(w), w);
        workers[w].on_init(&mut ctx);
        // Do not penalize epoch-0 start with one-time init
    }
    for a in 0..cfg.num_aggregators {
        let idx = cfg.num_workers + a;
        mem_tracker::with_aggregator(a, || {
            let mut ctx = SimNodeCtx::new(&mut core, NodeId::Aggregator(a), idx);
            aggregators[a].on_init(&mut ctx);
        });
    }

    let mut epoch_outcomes: Vec<EpochOutcome> = Vec::with_capacity(epoch_inputs.len());
    let mut all_completed = true;
    let mut all_numerical_ok = true;
    let mut multi_epoch_ok = true;
    let mut total_completion_ms = 0.0;
    let mut error_detail = String::new();

    for (e_idx, inputs) in epoch_inputs.iter().enumerate() {
        let epoch = e_idx as u64;
        assert_eq!(inputs.len(), cfg.num_workers);
        let tensor_len = inputs[0].len();

        // Compute exact reference sum and L1 magnitude bound in f64 (for IEEE-754 cancellation-safe tol)
        let mut expected = vec![0.0f64; tensor_len];
        let mut sum_abs = vec![0.0f64; tensor_len];
        for w_vec in inputs {
            for (i, &v) in w_vec.iter().enumerate() {
                let vf = v as f64;
                expected[i] += vf;
                sum_abs[i] += vf.abs();
            }
        }

        // Advance clock slightly between consecutive epochs, WITHOUT clearing in-flight packets!
        if e_idx > 0 {
            let max_busy = core
                .nodes
                .iter()
                .map(|n| n.cpu_busy_until_ns)
                .max()
                .unwrap_or(0);
            core.now_ns = core.now_ns.max(max_busy) + 5_000;
        }
        let epoch_start_ns = core.now_ns;
        let deadline_ns = epoch_start_ns + (phys.epoch_deadline_ms * 1_000_000.0) as u64;
        core.active_epoch = epoch;
        core.completed_outputs = vec![None; cfg.num_workers];
        core.worker_finish_ns = vec![epoch_start_ns; cfg.num_workers];
        core.completion_error = None;

        // Schedule Submit(w, epoch, tensor) for all N workers with small realistic stagger
        for w in 0..cfg.num_workers {
            let stagger_ns = if phys.submit_stagger_us > 0 {
                core.rng.range_u64(phys.submit_stagger_us * 1000 + 1)
            } else {
                0
            };
            core.push_event(
                epoch_start_ns + stagger_ns,
                NodeId::Worker(w),
                EventPayload::Submit {
                    epoch,
                    worker_id: w,
                },
            );
        }

        let mut epoch_events: u64 = 0;
        let mut timed_out = false;
        let mut event_cap_hit = false;

        while !core.completed_outputs.iter().all(|o| o.is_some()) {
            let Some(ev) = core.events.pop() else {
                // Event queue drained before all workers completed -> deadlock!
                timed_out = true;
                break;
            };
            if ev.time_ns > deadline_ns {
                // Re-insert so deadline is clean and mark timeout
                core.events.push(ev);
                timed_out = true;
                break;
            }
            if epoch_events >= MAX_EVENTS_PER_EPOCH {
                event_cap_hit = true;
                break;
            }
            if ev.time_ns > core.now_ns {
                core.now_ns = ev.time_ns;
            }

            let target = ev.target;
            let Some(target_idx) = core.node_index(target) else {
                continue;
            };

            if matches!(ev.payload, EventPayload::CpuDrain) {
                core.nodes[target_idx].cpu_wakeup_scheduled = false;
                while core.nodes[target_idx].cpu_busy_until_ns <= core.now_ns
                    && !core.completed_outputs.iter().all(|o| o.is_some())
                {
                    let Some(payload) = core.nodes[target_idx].cpu_queue.pop_front() else {
                        break;
                    };
                    if core.hca_model {
                        if let Some((src_id, msg_bytes, hw_wqes, _)) = rdma_deliver_meta(&payload) {
                            if let Some(src_idx) = core.node_index(src_id) {
                                if let Some(qp) = core.qp_hca.get_mut(&(src_idx, target_idx)) {
                                    qp.rx_queued_wqes = qp.rx_queued_wqes.saturating_sub(hw_wqes);
                                }
                            }
                            core.nodes[target_idx].rx_queued_bytes =
                                core.nodes[target_idx].rx_queued_bytes.saturating_sub(msg_bytes);
                        }
                    }
                    if epoch_events >= MAX_EVENTS_PER_EPOCH {
                        event_cap_hit = true;
                        break;
                    }
                    epoch_events += 1;
                    core.stats.total_events += 1;
                    dispatch_payload(
                        &mut core,
                        &mut workers,
                        &mut aggregators,
                        target,
                        target_idx,
                        payload,
                        inputs,
                    );
                }
                if event_cap_hit {
                    break;
                }
                if !core.nodes[target_idx].cpu_queue.is_empty()
                    && !core.completed_outputs.iter().all(|o| o.is_some())
                {
                    core.nodes[target_idx].cpu_wakeup_scheduled = true;
                    let wake_ns = core.nodes[target_idx].cpu_busy_until_ns.max(core.now_ns);
                    core.push_event(wake_ns, target, EventPayload::CpuDrain);
                }
                continue;
            }

            if let EventPayload::RdmaRnrRetry { src_idx } = ev.payload {
                if !core.hca_model {
                    continue;
                }
                let one_way = core.one_way_prop_ns();
                let mut cqes_to_emit: Vec<(NodeId, u64)> = Vec::new();
                let mut need_resched = false;
                let mut hard_full = false;
                let mut pushed_any = false;
                {
                    let qp = core.qp_hca.entry((src_idx, target_idx)).or_default();
                    qp.rnr_timer_scheduled = false;
                    let mut released = 0usize;
                    while let Some(front) = qp.rnr_hold_queue.front() {
                        let Some((src_id, msg_bytes, hw_wqes, wr_id)) = rdma_deliver_meta(front)
                        else {
                            qp.rnr_hold_queue.pop_front();
                            continue;
                        };
                        if qp.rx_queued_wqes + hw_wqes > HCA_RX_DEPTH {
                            hard_full = true;
                            break;
                        }
                        if released > 0
                            && core.nodes[target_idx]
                                .rx_queued_bytes
                                .saturating_add(msg_bytes)
                                > HCA_NIC_INGRESS_BYTES
                        {
                            break;
                        }
                        let held = qp.rnr_hold_queue.pop_front().unwrap();
                        qp.rx_queued_wqes += hw_wqes;
                        core.nodes[target_idx].rx_queued_bytes = core.nodes[target_idx]
                            .rx_queued_bytes
                            .saturating_add(msg_bytes);
                        core.nodes[target_idx].cpu_queue.push_back(held);
                        pushed_any = true;
                        released += 1;
                        if wr_id != 0 {
                            cqes_to_emit.push((src_id, wr_id));
                        }
                    }
                    if !qp.rnr_hold_queue.is_empty() {
                        need_resched = true;
                        qp.rnr_timer_scheduled = true;
                    }
                }
                for (src_id, wr_id) in cqes_to_emit {
                    core.push_event(
                        core.now_ns + one_way + 300,
                        src_id,
                        EventPayload::RdmaSendCqe { dst: target, wr_id },
                    );
                }
                if pushed_any && !core.nodes[target_idx].cpu_wakeup_scheduled {
                    core.nodes[target_idx].cpu_wakeup_scheduled = true;
                    let wake_ns = core.nodes[target_idx].cpu_busy_until_ns.max(core.now_ns);
                    core.push_event(wake_ns, target, EventPayload::CpuDrain);
                }
                if need_resched {
                    let backoff = if hard_full {
                        HCA_RNR_HARD_NS
                    } else {
                        HCA_RNR_SOFT_NS
                    };
                    let retry_ns = core.nodes[target_idx]
                        .cpu_busy_until_ns
                        .max(core.now_ns)
                        .saturating_add(backoff);
                    if let Some(qp) = core.qp_hca.get_mut(&(src_idx, target_idx)) {
                        qp.rnr_resume_ns = qp.rnr_resume_ns.max(retry_ns);
                    }
                    core.stats.rdma_rnr_events += 1;
                    core.stats.rdma_rnr_stall_ns += retry_ns.saturating_sub(core.now_ns);
                    core.push_event(retry_ns, target, EventPayload::RdmaRnrRetry { src_idx });
                }
                continue;
            }

            // Under HCA modeling, enforce finite per-QP RX ring (RX_DEPTH=128) & NIC ingress
            // RNR NAK backpressure when a receiver's CPU is busy draining callbacks.
            if core.hca_model {
                if let Some((src_id, msg_bytes, hw_wqes, wr_id)) = rdma_deliver_meta(&ev.payload) {
                    if let Some(src_idx) = core.node_index(src_id) {
                        let dst_busy = core.nodes[target_idx].cpu_busy_until_ns > core.now_ns
                            || !core.nodes[target_idx].cpu_queue.is_empty();
                        let (already_held, hard_rq_full, soft_rnr) = {
                            let qp = core.qp_hca.entry((src_idx, target_idx)).or_default();
                            let held = !qp.rnr_hold_queue.is_empty();
                            let hard = qp.rx_queued_wqes + hw_wqes > HCA_RX_DEPTH;
                            let soft = dst_busy
                                && (qp.rx_queued_wqes >= HCA_RX_RNR_SOFT
                                    || core.nodes[target_idx].rx_queued_bytes
                                        >= HCA_NIC_INGRESS_BYTES);
                            (held, hard, soft)
                        };
                        if already_held || hard_rq_full || soft_rnr {
                            let mut schedule_retry = false;
                            {
                                let qp = core.qp_hca.entry((src_idx, target_idx)).or_default();
                                qp.rnr_hold_queue.push_back(ev.payload);
                                if !qp.rnr_timer_scheduled {
                                    qp.rnr_timer_scheduled = true;
                                    schedule_retry = true;
                                }
                            }
                            if schedule_retry {
                                let backoff = if hard_rq_full {
                                    HCA_RNR_HARD_NS
                                } else {
                                    HCA_RNR_SOFT_NS
                                };
                                let retry_ns = core.nodes[target_idx]
                                    .cpu_busy_until_ns
                                    .max(core.now_ns)
                                    .saturating_add(backoff);
                                if let Some(qp) = core.qp_hca.get_mut(&(src_idx, target_idx)) {
                                    qp.rnr_resume_ns = qp.rnr_resume_ns.max(retry_ns);
                                }
                                core.stats.rdma_rnr_events += 1;
                                core.stats.rdma_rnr_stall_ns +=
                                    retry_ns.saturating_sub(core.now_ns);
                                core.push_event(
                                    retry_ns,
                                    target,
                                    EventPayload::RdmaRnrRetry { src_idx },
                                );
                            }
                            continue;
                        }
                        // Accepted by remote HCA RQ: emit sender RC ACK / CQE if signaled
                        if wr_id != 0 {
                            let ack_ns = core.now_ns + core.one_way_prop_ns() + 300;
                            core.push_event(
                                ack_ns,
                                src_id,
                                EventPayload::RdmaSendCqe { dst: target, wr_id },
                            );
                        }
                        if dst_busy {
                            let qp = core.qp_hca.entry((src_idx, target_idx)).or_default();
                            qp.rx_queued_wqes += hw_wqes;
                            core.nodes[target_idx].rx_queued_bytes = core.nodes[target_idx]
                                .rx_queued_bytes
                                .saturating_add(msg_bytes);
                            core.nodes[target_idx].cpu_queue.push_back(ev.payload);
                            if !core.nodes[target_idx].cpu_wakeup_scheduled {
                                core.nodes[target_idx].cpu_wakeup_scheduled = true;
                                let wake_ns =
                                    core.nodes[target_idx].cpu_busy_until_ns.max(core.now_ns);
                                core.push_event(wake_ns, target, EventPayload::CpuDrain);
                            }
                            continue;
                        }
                    }
                }
            }

            // Under host CPU modeling, queue arriving events in strict arrival-time FIFO
            // order per node while that node's single-core CPU is busy (O(1), preserves QP FIFO).
            if core.cpu_time_scale > 0.0
                && (core.nodes[target_idx].cpu_busy_until_ns > core.now_ns
                    || !core.nodes[target_idx].cpu_queue.is_empty())
            {
                core.nodes[target_idx].cpu_queue.push_back(ev.payload);
                if !core.nodes[target_idx].cpu_wakeup_scheduled {
                    core.nodes[target_idx].cpu_wakeup_scheduled = true;
                    let wake_ns = core.nodes[target_idx].cpu_busy_until_ns.max(core.now_ns);
                    core.push_event(wake_ns, target, EventPayload::CpuDrain);
                }
                continue;
            }

            epoch_events += 1;
            core.stats.total_events += 1;
            dispatch_payload(
                &mut core,
                &mut workers,
                &mut aggregators,
                target,
                target_idx,
                ev.payload,
                inputs,
            );
        }

        let max_finish_ns = core
            .worker_finish_ns
            .iter()
            .copied()
            .max()
            .unwrap_or(core.now_ns)
            .max(core.now_ns);
        let completion_ms = (max_finish_ns.saturating_sub(epoch_start_ns)) as f64 / 1_000_000.0;
        let completed =
            !timed_out && !event_cap_hit && core.completed_outputs.iter().all(|o| o.is_some());

        let mut numerical_ok = completed && core.completion_error.is_none();
        let mut max_abs_err = 0.0f64;
        let mut max_rel_err = 0.0f64;
        let mut detail = String::new();

        if let Some(ref cerr) = core.completion_error {
            detail = cerr.clone();
            if e_idx > 0 {
                multi_epoch_ok = false;
            }
        } else if !completed {
            let done_cnt = core.completed_outputs.iter().filter(|o| o.is_some()).count();
            detail = if event_cap_hit {
                format!(
                    "epoch {epoch} hit event cap ({MAX_EVENTS_PER_EPOCH}) — livelock ({done_cnt}/{} workers done)",
                    cfg.num_workers
                )
            } else {
                format!(
                    "epoch {epoch} deadlock/timeout after {completion_ms:.2} ms (limit {:.1} ms, {done_cnt}/{} workers done)",
                    phys.epoch_deadline_ms, cfg.num_workers
                )
            };
        } else {
            // Verify numerical exactness on EVERY worker
            'worker_check: for (w, slot) in core.completed_outputs.iter().enumerate() {
                let (_, ref actual) = slot.as_ref().unwrap();
                if actual.len() != tensor_len {
                    numerical_ok = false;
                    detail = format!(
                        "epoch {epoch} worker {w} returned len={} (expected {tensor_len})",
                        actual.len()
                    );
                    break 'worker_check;
                }
                for i in 0..tensor_len {
                    let a = actual[i] as f64;
                    let ex = expected[i];
                    if !a.is_finite() {
                        numerical_ok = false;
                        detail = format!(
                            "epoch {epoch} worker {w} idx {i} returned non-finite {a} (expected {ex:.6})"
                        );
                        break 'worker_check;
                    }
                    let abs_err = (a - ex).abs();
                    let rel_err = abs_err / ex.abs().max(1.0);
                    if abs_err > max_abs_err {
                        max_abs_err = abs_err;
                    }
                    if rel_err > max_rel_err {
                        max_rel_err = rel_err;
                    }
                    let tol = 1e-4 * sum_abs[i].max(ex.abs()) + 1e-5;
                    if abs_err > tol {
                        numerical_ok = false;
                        detail = format!(
                            "epoch {epoch} worker {w} idx {i}: got {a:.6}, expected {ex:.6} (abs_err={abs_err:.3e}, tol={tol:.3e})"
                        );
                        break 'worker_check;
                    }
                }
            }
        }

        if !completed {
            all_completed = false;
        }
        if !numerical_ok {
            all_numerical_ok = false;
            // Only flag multi-epoch contamination if epoch 0 itself succeeded cleanly
            // and a subsequent epoch was corrupted.
            if e_idx > 0 && epoch_outcomes[0].numerical_ok {
                multi_epoch_ok = false;
            }
        }
        if !detail.is_empty() && error_detail.is_empty() {
            error_detail = detail.clone();
        }
        total_completion_ms += completion_ms;
        epoch_outcomes.push(EpochOutcome {
            epoch,
            completed,
            numerical_ok,
            max_abs_err,
            max_rel_err,
            completion_ms,
            detail,
        });

        // Stop early on deadlock/timeout so we don't waste time on subsequent epochs
        if !completed {
            if e_idx > 0 {
                multi_epoch_ok = false;
            }
            break;
        }
    }

    // Record peak aggregator memory BEFORE dropping aggregators
    let agg_peak_bytes: Vec<usize> = (0..cfg.num_aggregators)
        .map(mem_tracker::peak_total_bytes)
        .collect();
    let agg_max_peak_bytes = agg_peak_bytes.iter().copied().max().unwrap_or(0);
    let agg_budget_ok = agg_max_peak_bytes <= cfg.agg_slot_budget_bytes;

    // Cleanly drop aggregators under their tracking context
    for (a, agg) in aggregators.into_iter().enumerate() {
        mem_tracker::with_aggregator(a, || drop(agg));
    }
    drop(workers);

    SimRunOutcome {
        epochs: epoch_outcomes,
        all_completed,
        all_numerical_ok,
        multi_epoch_ok,
        agg_peak_bytes,
        agg_max_peak_bytes,
        agg_budget_ok,
        total_completion_ms,
        stats: core.stats,
        error_detail,
    }
}

#[inline]
fn dispatch_payload(
    core: &mut FabricCore,
    workers: &mut [Box<dyn WorkerNode>],
    aggregators: &mut [Box<dyn AggregatorNode>],
    target: NodeId,
    target_idx: usize,
    payload: EventPayload,
    inputs: &[Vec<f32>],
) {
    match payload {
        EventPayload::Submit { epoch: ep, worker_id } => {
            let mut ctx = SimNodeCtx::new(core, NodeId::Worker(worker_id), worker_id);
            workers[worker_id].on_submit(ep, &inputs[worker_id], &mut ctx);
            ctx.finish();
        }
        EventPayload::Timer { timer_id, generation } => {
            let current_gen = core.nodes[target_idx]
                .timer_gens
                .get(&timer_id)
                .copied()
                .unwrap_or(0);
            if current_gen != generation {
                return; // Cancelled or rescheduled
            }
            match target {
                NodeId::Worker(w) => {
                    let mut ctx = SimNodeCtx::new(core, target, target_idx);
                    workers[w].on_timer(timer_id, &mut ctx);
                    ctx.finish();
                }
                NodeId::Aggregator(a) => {
                    mem_tracker::with_aggregator(a, || {
                        let mut ctx = SimNodeCtx::new(core, target, target_idx);
                        aggregators[a].on_timer(timer_id, &mut ctx);
                        ctx.finish();
                    });
                }
            }
        }
        EventPayload::UdpDeliver { src, payload } => {
            let net_ev = NetEvent::UdpRecv { src, payload };
            dispatch_net_event(core, workers, aggregators, target, target_idx, &net_ev);
        }
        EventPayload::RdmaWriteImmDeliver {
            src,
            mr_id,
            offset,
            data,
            imm,
            ..
        } => {
            // Copy bytes into target's MR at delivery time (preserves causal order!)
            let len = data.len();
            if let Some(mr) = core.nodes[target_idx].mrs.get_mut(&mr_id) {
                if offset.saturating_add(len) <= mr.len() {
                    mr[offset..offset + len].copy_from_slice(&data);
                } else {
                    return;
                }
            } else {
                return;
            }
            let net_ev = NetEvent::RdmaWriteImmRecv {
                src,
                mr_id,
                offset,
                len,
                imm,
            };
            dispatch_net_event(core, workers, aggregators, target, target_idx, &net_ev);
        }
        EventPayload::RdmaSendDeliver { src, payload, .. } => {
            let net_ev = NetEvent::RdmaSendRecv { src, payload };
            dispatch_net_event(core, workers, aggregators, target, target_idx, &net_ev);
        }
        EventPayload::RdmaSendCqe { dst, wr_id } => {
            let net_ev = NetEvent::RdmaSendComplete { dst, wr_id };
            dispatch_net_event(core, workers, aggregators, target, target_idx, &net_ev);
        }
        EventPayload::TcpDeliver { src, data } => {
            let net_ev = NetEvent::TcpRecv { src, data };
            dispatch_net_event(core, workers, aggregators, target, target_idx, &net_ev);
        }
        EventPayload::CpuDrain | EventPayload::RdmaRnrRetry { .. } => {}
    }
}

#[inline]
fn dispatch_net_event(
    core: &mut FabricCore,
    workers: &mut [Box<dyn WorkerNode>],
    aggregators: &mut [Box<dyn AggregatorNode>],
    target: NodeId,
    target_idx: usize,
    net_ev: &NetEvent,
) {
    match target {
        NodeId::Worker(w) => {
            let mut ctx = SimNodeCtx::new(core, target, target_idx);
            workers[w].on_net_event(net_ev, &mut ctx);
            ctx.finish();
        }
        NodeId::Aggregator(a) => {
            mem_tracker::with_aggregator(a, || {
                let mut ctx = SimNodeCtx::new(core, target, target_idx);
                aggregators[a].on_net_event(net_ev, &mut ctx);
                ctx.finish();
            });
        }
    }
}
