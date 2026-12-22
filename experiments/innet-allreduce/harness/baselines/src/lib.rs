//! Locked steelmanned baselines for Experiment E7 (`InNetAllReduce`).
//!
//! All baselines implement the exact same `perimeter::InNetAllReduceInterior` trait
//! and run inside the exact same `SimFabric` physics environment as synthesized candidates:
//!   1. `ring_dense_rdma` / `ring_dense_tcp`: bandwidth-optimal dense Ring AllReduce.
//!   2. `switchml_like`: dense streaming 2-version slot-pool aggregator over UDP.
//!   3. `omnireduce_udp` / `omnireduce_rdma`: sparse streaming block aggregation with
//!      `next`-pointer look-ahead and Block Fusion (UDP and RDMA-RC variants).

pub mod omnireduce_like;
pub mod ring_dense;
pub mod switchml_like;

use perimeter::InNetAllReduceInterior;

pub fn by_name(name: &str) -> Option<Box<dyn InNetAllReduceInterior>> {
    match name {
        "ring_dense" | "ring_dense_rdma" => Some(Box::new(ring_dense::RingDenseInterior::rdma())),
        "ring_dense_tcp" => Some(Box::new(ring_dense::RingDenseInterior::tcp())),
        "switchml_like" => Some(Box::new(switchml_like::SwitchMlLikeInterior)),
        "omnireduce_udp" | "omnireduce_like" => {
            Some(Box::new(omnireduce_like::OmniReduceLikeInterior::udp()))
        }
        "omnireduce_rdma" => Some(Box::new(omnireduce_like::OmniReduceLikeInterior::rdma())),
        _ => None,
    }
}

pub fn all_baseline_names() -> &'static [&'static str] {
    &[
        "ring_dense_rdma",
        "ring_dense_tcp",
        "switchml_like",
        "omnireduce_udp",
        "omnireduce_rdma",
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use perimeter::scenarios::{generate_epoch_tensors, EpochSpec, SparsityPattern};
    use perimeter::sim_fabric::{run_sim, FabricPhysics};
    use perimeter::{AggregatorNode, ClusterConfig, NetEvent, NodeCtx, WorkerNode};

    #[test]
    fn all_baselines_pass_small_lossy_multiepoch() {
        let cfg = ClusterConfig {
            num_workers: 4,
            num_aggregators: 2,
            link_bandwidth_gbps: 100.0,
            base_rtt_us: 300,
            ..ClusterConfig::default()
        };
        let phys = FabricPhysics {
            udp_loss_rate: 0.01,
            udp_reorder_jitter_us: 40,
            udp_dup_rate: 0.005,
            burst_loss_prob: 0.0,
            submit_stagger_us: 10,
            epoch_deadline_ms: 4000.0,
            seed: 42,
        };
        let epochs = vec![
            generate_epoch_tensors(
                4,
                &EpochSpec {
                    tensor_len: 12_345,
                    pattern: SparsityPattern::ClusteredSparse {
                        density: 0.15,
                        cluster_len: 64,
                        shared_hot_frac: 0.4,
                    },
                    seed: 101,
                },
            ),
            generate_epoch_tensors(
                4,
                &EpochSpec {
                    tensor_len: 12_345,
                    pattern: SparsityPattern::AllZero,
                    seed: 102,
                },
            ),
            generate_epoch_tensors(
                4,
                &EpochSpec {
                    tensor_len: 12_345,
                    pattern: SparsityPattern::DisjointSparse {
                        density: 0.25,
                        block_len: 37,
                    },
                    seed: 103,
                },
            ),
        ];

        for &name in all_baseline_names() {
            let interior = by_name(name).expect("baseline exists");
            let out = run_sim(interior.as_ref(), &cfg, &phys, &epochs);
            assert!(out.all_completed, "{name} failed liveness: {}", out.error_detail);
            assert!(out.all_numerical_ok, "{name} failed numerical: {}", out.error_detail);
            assert!(out.agg_budget_ok, "{name} exceeded agg budget: {}", out.agg_max_peak_bytes);
            assert!(out.multi_epoch_ok, "{name} failed multi-epoch: {}", out.error_detail);
        }
    }

    #[test]
    fn rdma_mr_over_budget_is_caught_by_g3() {
        struct GreedyMrInterior;
        struct W;
        struct A {
            _mr: Option<u32>,
        }
        impl WorkerNode for W {
            fn on_submit(&mut self, epoch: u64, tensor: &[f32], ctx: &mut dyn NodeCtx) {
                ctx.complete_epoch(epoch, tensor.to_vec());
            }
            fn on_net_event(&mut self, _: &NetEvent, _: &mut dyn NodeCtx) {}
            fn on_timer(&mut self, _: u64, _: &mut dyn NodeCtx) {}
        }
        impl AggregatorNode for A {
            fn on_init(&mut self, ctx: &mut dyn NodeCtx) {
                // Allocate 6 MiB RDMA MR > 4 MiB cap
                self._mr = ctx.rdma_register_mr(6 * 1024 * 1024).ok();
            }
            fn on_net_event(&mut self, _: &NetEvent, _: &mut dyn NodeCtx) {}
            fn on_timer(&mut self, _: u64, _: &mut dyn NodeCtx) {}
        }
        impl InNetAllReduceInterior for GreedyMrInterior {
            fn name(&self) -> &'static str {
                "greedy_mr"
            }
            fn create_worker(&self, _: usize, _: &ClusterConfig) -> Box<dyn WorkerNode> {
                Box::new(W)
            }
            fn create_aggregator(&self, _: usize, _: &ClusterConfig) -> Box<dyn AggregatorNode> {
                Box::new(A { _mr: None })
            }
        }

        let cfg = ClusterConfig {
            num_workers: 1,
            num_aggregators: 1,
            ..ClusterConfig::default()
        };
        let phys = FabricPhysics::default();
        let epochs = vec![vec![vec![1.0f32; 16]]];
        let out = run_sim(&GreedyMrInterior, &cfg, &phys, &epochs);
        assert!(out.all_completed);
        assert!(!out.agg_budget_ok, "expected 6 MiB MR to violate 4 MiB cap");
        assert!(out.agg_max_peak_bytes >= 6 * 1024 * 1024);
    }
}
