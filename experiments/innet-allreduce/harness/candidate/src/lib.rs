//! Writable interior crate for Experiment E7 (`InNetAllReduce`).
//!
//! Implement `CandidateInterior` (which implements `perimeter::InNetAllReduceInterior`)
//! using ONLY pure Rust `std` + `perimeter` (zero `unsafe`, zero OS/FS/net/thread
//! escapes, zero mutable globals).

use perimeter::{
    AggregatorNode, ClusterConfig, InNetAllReduceInterior, NetEvent, NodeCtx, WorkerNode,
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

    fn create_worker(&self, _worker_id: usize, _cfg: &ClusterConfig) -> Box<dyn WorkerNode> {
        Box::new(StubWorker)
    }

    fn create_aggregator(&self, _agg_id: usize, _cfg: &ClusterConfig) -> Box<dyn AggregatorNode> {
        Box::new(StubAggregator)
    }
}

struct StubWorker;

impl WorkerNode for StubWorker {
    fn on_submit(&mut self, epoch: u64, tensor: &[f32], ctx: &mut dyn NodeCtx) {
        // Starter stub: returns local tensor unreduced (fails G1 when N > 1).
        ctx.complete_epoch(epoch, tensor.to_vec());
    }

    fn on_net_event(&mut self, _event: &NetEvent, _ctx: &mut dyn NodeCtx) {}

    fn on_timer(&mut self, _timer_id: u64, _ctx: &mut dyn NodeCtx) {}
}

struct StubAggregator;

impl AggregatorNode for StubAggregator {
    fn on_net_event(&mut self, _event: &NetEvent, _ctx: &mut dyn NodeCtx) {}

    fn on_timer(&mut self, _timer_id: u64, _ctx: &mut dyn NodeCtx) {}
}
