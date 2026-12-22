//! Locked exterior perimeter for Experiment E7 (`InNetAllReduce`).
//!
//! Defines the hardware-portable `WorkerNode`, `AggregatorNode`, `NodeCtx`, and
//! `InNetAllReduceInterior` traits shared identically by the deterministic cluster
//! fabric simulator and real cluster drivers (`UdpSocket` / `TcpStream` / `libibverbs`).

pub mod boundary_stub;
pub mod mem_tracker;
pub mod scenarios;
pub mod sim_fabric;

pub const DEFAULT_MTU_BYTES: usize = 1500;
pub const DEFAULT_MAX_UDP_PAYLOAD: usize = 1472;
pub const DEFAULT_AGG_SLOT_BUDGET_BYTES: usize = 4 * 1024 * 1024; // 4 MiB
pub const MAX_RDMA_MSG_BYTES: usize = 4 * 1024 * 1024; // 4 MiB max single WQE
pub const MAX_TCP_SEND_BYTES: usize = 4 * 1024 * 1024; // 4 MiB max single send call

/// Address of a cluster node (worker or in-network aggregator).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum NodeId {
    Worker(usize),
    Aggregator(usize),
}

/// Available cluster transports exposed by the fabric perimeter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TransportKind {
    Udp,
    RdmaRc,
    Tcp,
}

/// Network / fabric error returned by `NodeCtx` primitives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NetError {
    /// Destination node ID does not exist in this cluster.
    InvalidDestination,
    /// UDP datagram exceeded `ClusterConfig::max_udp_payload` (1472 bytes).
    MtuExceeded { len: usize, max: usize },
    /// RDMA or TCP payload exceeded single-call maximum or was empty where disallowed.
    InvalidPayloadSize { len: usize, max: usize },
    /// RDMA MR registration failed (e.g., exceeded aggregator memory cap or invalid size).
    MrRegistrationFailed(String),
    /// RDMA WRITE_WITH_IMM targeted a nonexistent MR or out-of-bounds offset+len.
    InvalidMrAccess,
    /// Local MR ID does not exist.
    UnknownMr(u32),
}

/// Static cluster configuration visible to workers and aggregators at creation time.
/// Note: exact per-scenario loss rates and tensor sparsities are NOT revealed here;
/// `max_udp_loss_rate` reflects the contract upper bound (`<= 0.01`).
#[derive(Debug, Clone)]
pub struct ClusterConfig {
    pub num_workers: usize,
    pub num_aggregators: usize,
    pub link_bandwidth_gbps: f64,
    pub base_rtt_us: u64,
    pub mtu_bytes: usize,
    pub max_udp_payload: usize,
    pub agg_slot_budget_bytes: usize,
    pub max_udp_loss_rate: f64,
    pub rdma_pmtu_bytes: usize,
    pub rdma_doorbell_ns: u64,
    pub rdma_wqe_interval_ns: u64,
}

impl Default for ClusterConfig {
    fn default() -> Self {
        Self {
            num_workers: 4,
            num_aggregators: 2,
            link_bandwidth_gbps: 100.0,
            base_rtt_us: 300,
            mtu_bytes: DEFAULT_MTU_BYTES,
            max_udp_payload: DEFAULT_MAX_UDP_PAYLOAD,
            agg_slot_budget_bytes: DEFAULT_AGG_SLOT_BUDGET_BYTES,
            max_udp_loss_rate: 0.01,
            rdma_pmtu_bytes: 1024,
            rdma_doorbell_ns: 1200,
            rdma_wqe_interval_ns: 600,
        }
    }
}

/// Incoming network event delivered to `WorkerNode::on_net_event` or `AggregatorNode::on_net_event`.
#[derive(Debug, Clone)]
pub enum NetEvent {
    /// Unreliable UDP datagram received from `src` (subject to <=1% drop, reorder, and dup).
    UdpRecv {
        src: NodeId,
        payload: Vec<u8>,
    },
    /// Lossless FIFO RDMA RC `WRITE_WITH_IMM` received from `src`.
    /// The bytes have already been placed in local registered MR `mr_id` at `offset..offset+len`.
    RdmaWriteImmRecv {
        src: NodeId,
        mr_id: u32,
        offset: usize,
        len: usize,
        imm: u32,
    },
    /// Lossless FIFO two-sided RDMA RC `SEND` message received from `src`.
    RdmaSendRecv {
        src: NodeId,
        payload: Vec<u8>,
    },
    /// Local RDMA RC send completion CQE (emitted when a posted WQE had `wr_id != 0`).
    RdmaSendComplete {
        dst: NodeId,
        wr_id: u64,
    },
    /// Reliable FIFO TCP byte stream chunk received from `src`.
    TcpRecv {
        src: NodeId,
        data: Vec<u8>,
    },
}

/// Fabric & timer interface passed to every node callback.
pub trait NodeCtx {
    /// Identity of the currently executing node.
    fn self_id(&self) -> NodeId;

    /// Current simulated (or cluster wall) time in microseconds.
    fn now_us(&self) -> u64;

    /// Schedule (or reschedule) a one-shot timer firing `on_timer(timer_id, ctx)` after `delay_us`.
    fn set_timer(&mut self, timer_id: u64, delay_us: u64);

    /// Cancel a previously scheduled timer (no-op if not pending).
    fn cancel_timer(&mut self, timer_id: u64);

    // ---- Transport 1: UDP (datagram, <= 1472 B, lossy/reordered/duplicated) ----

    /// Send a UDP datagram to `dst`. Fails with `MtuExceeded` if `payload.len() > max_udp_payload`.
    fn udp_send(&mut self, dst: NodeId, payload: &[u8]) -> Result<(), NetError>;

    // ---- Transport 2: RDMA RC (lossless, per-pair FIFO, doorbell/PCIe small-msg tax) ----

    /// Register a local zero-initialized Memory Region (MR) of `size_bytes`.
    /// On aggregators, MR memory counts directly against `agg_slot_budget_bytes` (4 MiB).
    /// Returns a sequential MR ID starting at 0 per node.
    fn rdma_register_mr(&mut self, size_bytes: usize) -> Result<u32, NetError>;

    /// Deregister a local MR and release its tracked memory.
    fn rdma_deregister_mr(&mut self, mr_id: u32) -> Result<(), NetError>;

    /// Read-only access to a local registered MR's byte buffer.
    fn rdma_mr_read(&self, mr_id: u32) -> Result<&[u8], NetError>;

    /// Mutable local access to a local registered MR's byte buffer.
    fn rdma_mr_write_local(&mut self, mr_id: u32) -> Result<&mut [u8], NetError>;

    /// One-sided RDMA RC `WRITE_WITH_IMM` into `dst`'s registered MR `remote_mr_id`
    /// at `remote_offset`. Delivers `RdmaWriteImmRecv` to `dst` in strict FIFO order per QP.
    /// If `wr_id != 0`, also emits `RdmaSendComplete { dst, wr_id }` on the sender.
    fn rdma_write_with_imm(
        &mut self,
        dst: NodeId,
        remote_mr_id: u32,
        remote_offset: usize,
        data: &[u8],
        imm: u32,
        wr_id: u64,
    ) -> Result<(), NetError>;

    /// Two-sided RDMA RC `SEND` to `dst` (lossless, strict FIFO per QP).
    /// If `wr_id != 0`, also emits `RdmaSendComplete { dst, wr_id }` on the sender.
    fn rdma_send(&mut self, dst: NodeId, data: &[u8], wr_id: u64) -> Result<(), NetError>;

    // ---- Transport 3: TCP (reliable ordered stream, cwnd backoff under packet loss) ----

    /// Enqueue bytes onto the reliable ordered TCP stream to `dst`.
    fn tcp_send(&mut self, dst: NodeId, data: &[u8]) -> Result<(), NetError>;

    // ---- Exterior Collective Completion (Workers only) ----

    /// Deliver the completed reduced tensor for `epoch` back to the exterior `Submit` port.
    fn complete_epoch(&mut self, epoch: u64, reduced: Vec<f32>);
}

/// Worker node interior trait.
pub trait WorkerNode {
    /// Called once at cluster initialization (before epoch 0) so nodes may register RDMA MRs.
    fn on_init(&mut self, _ctx: &mut dyn NodeCtx) {}

    /// Exterior `Submit(w, epoch, tensor)` port invocation.
    fn on_submit(&mut self, epoch: u64, tensor: &[f32], ctx: &mut dyn NodeCtx);

    /// Incoming network event from any worker or aggregator.
    fn on_net_event(&mut self, event: &NetEvent, ctx: &mut dyn NodeCtx);

    /// Fired when a timer scheduled via `ctx.set_timer` expires.
    fn on_timer(&mut self, timer_id: u64, ctx: &mut dyn NodeCtx);
}

/// In-network aggregator node interior trait.
/// All heap allocations and RDMA MRs created during any method of `AggregatorNode`
/// (including `create_aggregator`) are strictly metered against `agg_slot_budget_bytes`.
pub trait AggregatorNode {
    /// Called once at cluster initialization (before epoch 0) so aggregators may register RDMA MRs.
    fn on_init(&mut self, _ctx: &mut dyn NodeCtx) {}

    /// Incoming network event from any worker or aggregator.
    fn on_net_event(&mut self, event: &NetEvent, ctx: &mut dyn NodeCtx);

    /// Fired when a timer scheduled via `ctx.set_timer` expires.
    fn on_timer(&mut self, timer_id: u64, ctx: &mut dyn NodeCtx);
}

/// Top-level factory implemented by the synthesized interior (`candidate::CandidateInterior`)
/// and by each locked baseline.
pub trait InNetAllReduceInterior {
    fn name(&self) -> &'static str;
    fn create_worker(&self, worker_id: usize, cfg: &ClusterConfig) -> Box<dyn WorkerNode>;
    fn create_aggregator(&self, agg_id: usize, cfg: &ClusterConfig) -> Box<dyn AggregatorNode>;
}
