//! Tier-0 (`4W+2A`) and Tier-1 (`6W+3A`, `8W+4A`, OmniReduce Table 1/2 DNN profiles)
//! workload generators, scenario runners, and guarantee/objective evaluators.

use crate::sim_fabric::{run_sim_with_model, FabricModel, FabricPhysics, Rng, SimRunOutcome};
use crate::{ClusterConfig, InNetAllReduceInterior};

#[derive(Debug, Clone, Copy)]
pub enum SparsityPattern {
    /// 0% sparsity — every element non-zero.
    Dense,
    /// 100% zeros — zero non-zero elements across all workers.
    AllZero,
    /// Disjoint sparse: worker `w` owns non-overlapping blocks/indices.
    DisjointSparse { density: f64, block_len: usize },
    /// Clustered block sparsity (models DNN embedding tables: DeepLight, NCF, LSTM, sBERT).
    /// `shared_hot_frac` fraction of active blocks are hot/shared across workers; the rest are random per worker.
    ClusteredSparse {
        density: f64,
        cluster_len: usize,
        shared_hot_frac: f64,
    },
    /// Element-wise random sparsity (partial/unstructured overlap).
    RandomElementSparse { density: f64 },
}

#[derive(Debug, Clone)]
pub struct EpochSpec {
    pub tensor_len: usize,
    pub pattern: SparsityPattern,
    pub seed: u64,
}

#[derive(Debug, Clone)]
pub struct ScenarioSpec {
    pub name: &'static str,
    pub description: &'static str,
    pub cfg: ClusterConfig,
    pub phys: FabricPhysics,
    pub epochs: Vec<EpochSpec>,
    /// Whether this scenario contributes to the composite Phase-2 objective.
    pub in_objective: bool,
    /// Whether this scenario tests multi-epoch isolation (G4).
    pub tests_multi_epoch: bool,
}

#[derive(Debug, Clone)]
pub struct ScenarioReport {
    pub name: String,
    pub description: String,
    pub in_objective: bool,
    pub num_workers: usize,
    pub num_aggregators: usize,
    pub link_gbps: f64,
    pub udp_loss_rate: f64,
    pub tensor_bytes: usize,
    pub num_epochs: usize,
    pub completion_ms: f64,
    pub ref_dense_ms: f64,
    pub norm_completion_ms: f64,
    pub wire_bytes: u64,
    pub ref_dense_wire_bytes: u64,
    pub wire_bytes_ratio: f64,
    pub udp_wire_bytes: u64,
    pub rdma_wire_bytes: u64,
    pub tcp_wire_bytes: u64,
    pub worker_cpu_ms: f64,
    pub agg_cpu_ms: f64,
    pub rdma_tx_stall_ms: f64,
    pub rdma_tx_full_events: u64,
    pub rdma_rnr_stall_ms: f64,
    pub rdma_rnr_events: u64,
    pub agg_max_peak_bytes: usize,
    pub numerical_ok: bool,
    pub liveness_ok: bool,
    pub agg_budget_ok: bool,
    pub multi_epoch_ok: bool,
    pub error_detail: String,
}

#[derive(Debug, Clone)]
pub struct SuiteReport {
    pub suite_name: String,
    pub interior_name: String,
    pub passed: bool,
    pub g1_numerical_ok: bool,
    pub g2_liveness_ok: bool,
    pub g3_agg_budget_ok: bool,
    pub g4_multi_epoch_ok: bool,
    pub g1_detail: String,
    pub g2_detail: String,
    pub g3_detail: String,
    pub g4_detail: String,
    pub norm_completion_ms: f64,
    pub wire_bytes_ratio: f64,
    pub primary_metric: f64,
    pub agg_max_peak_bytes: usize,
    pub total_udp_wire_bytes: u64,
    pub total_rdma_wire_bytes: u64,
    pub total_tcp_wire_bytes: u64,
    pub total_worker_cpu_ms: f64,
    pub total_agg_cpu_ms: f64,
    pub total_rdma_tx_stall_ms: f64,
    pub total_rdma_tx_full_events: u64,
    pub total_rdma_rnr_stall_ms: f64,
    pub total_rdma_rnr_events: u64,
    pub scenarios: Vec<ScenarioReport>,
}

fn gen_val(rng: &mut Rng) -> f32 {
    // Non-zero signed values in [-50.0, -0.05] U [0.05, 50.0]
    let mag = 0.05 + rng.next_f64() * 49.95;
    if (rng.next_u64() & 1) == 0 {
        mag as f32
    } else {
        -(mag as f32)
    }
}

pub fn generate_epoch_tensors(num_workers: usize, spec: &EpochSpec) -> Vec<Vec<f32>> {
    let n = spec.tensor_len;
    let mut tensors = vec![vec![0.0f32; n]; num_workers];
    match spec.pattern {
        SparsityPattern::AllZero => tensors,
        SparsityPattern::Dense => {
            for (w, t) in tensors.iter_mut().enumerate() {
                let mut rng =
                    Rng::new(spec.seed ^ (w as u64 + 1).wrapping_mul(0xA5A5_5A5A_1234_5678));
                for x in t.iter_mut() {
                    *x = gen_val(&mut rng);
                }
            }
            tensors
        }
        SparsityPattern::DisjointSparse { density, block_len } => {
            let bl = block_len.max(1);
            let num_blocks = (n + bl - 1) / bl;
            let mut rng = Rng::new(spec.seed);
            for b in 0..num_blocks {
                if rng.next_f64() < density {
                    let owner = b % num_workers;
                    let start = b * bl;
                    let end = (start + bl).min(n);
                    for i in start..end {
                        tensors[owner][i] = gen_val(&mut rng);
                    }
                }
            }
            tensors
        }
        SparsityPattern::ClusteredSparse {
            density,
            cluster_len,
            shared_hot_frac,
        } => {
            let cl = cluster_len.max(1);
            let num_clusters = (n + cl - 1) / cl;
            let mut hot_rng = Rng::new(spec.seed ^ 0x1111_2222_3333_4444);
            let hot_density = (density * shared_hot_frac).clamp(0.0, 1.0);
            let priv_density = (density * (1.0 - shared_hot_frac)).clamp(0.0, 1.0);

            // Pick shared hot clusters (popular embeddings updated by most workers)
            let mut hot_clusters = Vec::new();
            for c in 0..num_clusters {
                if hot_rng.next_f64() < hot_density {
                    hot_clusters.push(c);
                }
            }
            for (w, t) in tensors.iter_mut().enumerate() {
                let mut rng =
                    Rng::new(spec.seed ^ (w as u64 + 1).wrapping_mul(0x5555_AAAA_9999_6666));
                for &c in &hot_clusters {
                    // 80% chance each worker touches each hot cluster
                    if rng.next_f64() < 0.80 {
                        let start = c * cl;
                        let end = (start + cl).min(n);
                        for i in start..end {
                            t[i] = gen_val(&mut rng);
                        }
                    }
                }
                if priv_density > 0.0 {
                    for c in 0..num_clusters {
                        if rng.next_f64() < priv_density {
                            let start = c * cl;
                            let end = (start + cl).min(n);
                            for i in start..end {
                                t[i] = gen_val(&mut rng);
                            }
                        }
                    }
                }
            }
            tensors
        }
        SparsityPattern::RandomElementSparse { density } => {
            for (w, t) in tensors.iter_mut().enumerate() {
                let mut rng =
                    Rng::new(spec.seed ^ (w as u64 + 1).wrapping_mul(0xDEAD_BEEF_CAFE_BABE));
                let p = density.clamp(0.0, 1.0);
                if p >= 0.25 {
                    for x in t.iter_mut() {
                        if rng.next_f64() < p {
                            *x = gen_val(&mut rng);
                        }
                    }
                } else if p > 0.0 {
                    // Fast geometric skip for very sparse element-wise tensors
                    let log_q = (1.0 - p).ln();
                    let mut idx = 0usize;
                    while idx < n {
                        let u = rng.next_f64().max(1e-12);
                        let skip = (u.ln() / log_q).floor() as usize;
                        idx = idx.saturating_add(skip);
                        if idx >= n {
                            break;
                        }
                        t[idx] = gen_val(&mut rng);
                        idx += 1;
                    }
                }
            }
            tensors
        }
    }
}

fn cfg_for(workers: usize, aggs: usize, gbps: f64) -> ClusterConfig {
    ClusterConfig {
        num_workers: workers,
        num_aggregators: aggs,
        link_bandwidth_gbps: gbps,
        base_rtt_us: 300,
        ..ClusterConfig::default()
    }
}

/// Tier-0 evaluation suite (`4W+2A`): fast (~0.5–1.5s), covers all guarantees G1..G4
/// plus mixed dense & sparse benchmark scenarios.
/// If `lossless_only` is true, overrides UDP loss to 0.0 (verifier-fidelity ablation arm).
pub fn tier0_scenarios(lossless_only: bool) -> Vec<ScenarioSpec> {
    let loss = |p: f64| if lossless_only { 0.0 } else { p };
    vec![
        // 1. Edge correctness + multi-epoch isolation (non-aligned length, all-zero, disjoint, negative)
        ScenarioSpec {
            name: "t0_edge_correctness",
            description: "4W+2A 10G 1% loss: non-aligned len=33337, mixed 50% -> all-zero -> disjoint sparse (3 epochs)",
            cfg: cfg_for(4, 2, 10.0),
            phys: FabricPhysics {
                udp_loss_rate: loss(0.01),
                udp_reorder_jitter_us: 40,
                udp_dup_rate: if lossless_only { 0.0 } else { 0.005 },
                burst_loss_prob: 0.0,
                submit_stagger_us: 15,
                epoch_deadline_ms: 4000.0,
                seed: 0x7001,
            },
            epochs: vec![
                EpochSpec {
                    tensor_len: 33_337,
                    pattern: SparsityPattern::RandomElementSparse { density: 0.50 },
                    seed: 0xA001,
                },
                EpochSpec {
                    tensor_len: 33_337,
                    pattern: SparsityPattern::AllZero,
                    seed: 0xA002,
                },
                EpochSpec {
                    tensor_len: 33_337,
                    pattern: SparsityPattern::DisjointSparse {
                        density: 0.35,
                        block_len: 37,
                    },
                    seed: 0xA003,
                },
            ],
            in_objective: false,
            tests_multi_epoch: true,
        },
        // 2. Dense streaming (24 MB > A*4 MB = 8 MB! Forces true streaming within 4 MiB agg RAM)
        ScenarioSpec {
            name: "t0_dense_stream_24m",
            description: "4W+2A 100G 0.5% loss: 24 MB dense (0% sparse, exceeds A*4MB agg RAM)",
            cfg: cfg_for(4, 2, 100.0),
            phys: FabricPhysics {
                udp_loss_rate: loss(0.005),
                udp_reorder_jitter_us: 30,
                udp_dup_rate: if lossless_only { 0.0 } else { 0.002 },
                burst_loss_prob: 0.0,
                submit_stagger_us: 10,
                epoch_deadline_ms: 8000.0,
                seed: 0x7002,
            },
            epochs: vec![EpochSpec {
                tensor_len: 6_291_456, // 24 MiB
                pattern: SparsityPattern::Dense,
                seed: 0xB001,
            }],
            in_objective: true,
            tests_multi_epoch: false,
        },
        // 3. Medium sparsity (50% sparse, 8 MB, 2 epochs)
        ScenarioSpec {
            name: "t0_sparse_50_8m",
            description: "4W+2A 100G 1% loss: 8 MB 50% clustered sparse (2 epochs)",
            cfg: cfg_for(4, 2, 100.0),
            phys: FabricPhysics {
                udp_loss_rate: loss(0.01),
                udp_reorder_jitter_us: 40,
                udp_dup_rate: if lossless_only { 0.0 } else { 0.002 },
                burst_loss_prob: 0.0,
                submit_stagger_us: 10,
                epoch_deadline_ms: 6000.0,
                seed: 0x7003,
            },
            epochs: vec![
                EpochSpec {
                    tensor_len: 2_097_152, // 8 MiB
                    pattern: SparsityPattern::ClusteredSparse {
                        density: 0.50,
                        cluster_len: 64,
                        shared_hot_frac: 0.50,
                    },
                    seed: 0xC001,
                },
                EpochSpec {
                    tensor_len: 2_097_152,
                    pattern: SparsityPattern::ClusteredSparse {
                        density: 0.50,
                        cluster_len: 64,
                        shared_hot_frac: 0.40,
                    },
                    seed: 0xC002,
                },
            ],
            in_objective: true,
            tests_multi_epoch: true,
        },
        // 4. High sparsity (85% sparse, 12 MB, 2 epochs)
        ScenarioSpec {
            name: "t0_sparse_85_12m",
            description: "4W+2A 100G 1% loss: 12 MB 85% clustered sparse (2 epochs)",
            cfg: cfg_for(4, 2, 100.0),
            phys: FabricPhysics {
                udp_loss_rate: loss(0.01),
                udp_reorder_jitter_us: 40,
                udp_dup_rate: if lossless_only { 0.0 } else { 0.002 },
                burst_loss_prob: 0.0,
                submit_stagger_us: 10,
                epoch_deadline_ms: 6000.0,
                seed: 0x7004,
            },
            epochs: vec![
                EpochSpec {
                    tensor_len: 3_145_728, // 12 MiB
                    pattern: SparsityPattern::ClusteredSparse {
                        density: 0.15,
                        cluster_len: 64,
                        shared_hot_frac: 0.40,
                    },
                    seed: 0xD001,
                },
                EpochSpec {
                    tensor_len: 3_145_728,
                    pattern: SparsityPattern::ClusteredSparse {
                        density: 0.15,
                        cluster_len: 64,
                        shared_hot_frac: 0.30,
                    },
                    seed: 0xD002,
                },
            ],
            in_objective: true,
            tests_multi_epoch: true,
        },
        // 5. Very high sparsity (95% sparse, 16 MB, 2 epochs)
        ScenarioSpec {
            name: "t0_sparse_95_16m",
            description: "4W+2A 100G 1% loss: 16 MB 95% clustered sparse (2 epochs)",
            cfg: cfg_for(4, 2, 100.0),
            phys: FabricPhysics {
                udp_loss_rate: loss(0.01),
                udp_reorder_jitter_us: 40,
                udp_dup_rate: if lossless_only { 0.0 } else { 0.002 },
                burst_loss_prob: 0.0,
                submit_stagger_us: 10,
                epoch_deadline_ms: 6000.0,
                seed: 0x7005,
            },
            epochs: vec![
                EpochSpec {
                    tensor_len: 4_194_304, // 16 MiB
                    pattern: SparsityPattern::ClusteredSparse {
                        density: 0.05,
                        cluster_len: 64,
                        shared_hot_frac: 0.35,
                    },
                    seed: 0xE001,
                },
                EpochSpec {
                    tensor_len: 4_194_304,
                    pattern: SparsityPattern::ClusteredSparse {
                        density: 0.05,
                        cluster_len: 64,
                        shared_hot_frac: 0.25,
                    },
                    seed: 0xE002,
                },
            ],
            in_objective: true,
            tests_multi_epoch: true,
        },
        // 6. Extreme sparsity (99% sparse, 24 MB, 2 epochs)
        ScenarioSpec {
            name: "t0_sparse_99_24m",
            description: "4W+2A 100G 1% loss: 24 MB 99% clustered sparse (2 epochs)",
            cfg: cfg_for(4, 2, 100.0),
            phys: FabricPhysics {
                udp_loss_rate: loss(0.01),
                udp_reorder_jitter_us: 40,
                udp_dup_rate: if lossless_only { 0.0 } else { 0.002 },
                burst_loss_prob: 0.0,
                submit_stagger_us: 10,
                epoch_deadline_ms: 6000.0,
                seed: 0x7006,
            },
            epochs: vec![
                EpochSpec {
                    tensor_len: 6_291_456, // 24 MiB
                    pattern: SparsityPattern::ClusteredSparse {
                        density: 0.01,
                        cluster_len: 64,
                        shared_hot_frac: 0.30,
                    },
                    seed: 0xF001,
                },
                EpochSpec {
                    tensor_len: 6_291_456,
                    pattern: SparsityPattern::ClusteredSparse {
                        density: 0.01,
                        cluster_len: 64,
                        shared_hot_frac: 0.20,
                    },
                    seed: 0xF002,
                },
            ],
            in_objective: true,
            tests_multi_epoch: true,
        },
        // 7. 10 Gbps lossy stress (90% sparse, 4 MB, 3 epochs)
        ScenarioSpec {
            name: "t0_10g_lossy_sparse90",
            description: "4W+2A 10G 1% loss: 4 MB 90% sparse across 3 consecutive epochs",
            cfg: cfg_for(4, 2, 10.0),
            phys: FabricPhysics {
                udp_loss_rate: loss(0.01),
                udp_reorder_jitter_us: 40,
                udp_dup_rate: if lossless_only { 0.0 } else { 0.003 },
                burst_loss_prob: 0.0,
                submit_stagger_us: 15,
                epoch_deadline_ms: 8000.0,
                seed: 0x7007,
            },
            epochs: vec![
                EpochSpec {
                    tensor_len: 1_048_576, // 4 MiB
                    pattern: SparsityPattern::ClusteredSparse {
                        density: 0.10,
                        cluster_len: 64,
                        shared_hot_frac: 0.35,
                    },
                    seed: 0x1011,
                },
                EpochSpec {
                    tensor_len: 1_048_576,
                    pattern: SparsityPattern::ClusteredSparse {
                        density: 0.10,
                        cluster_len: 64,
                        shared_hot_frac: 0.30,
                    },
                    seed: 0x1012,
                },
                EpochSpec {
                    tensor_len: 1_048_576,
                    pattern: SparsityPattern::DisjointSparse {
                        density: 0.10,
                        block_len: 64,
                    },
                    seed: 0x1013,
                },
            ],
            in_objective: true,
            tests_multi_epoch: true,
        },
    ]
}

/// Tier-1 held-out evaluation suite (`6W+3A`, `8W+4A`, + OmniReduce SIGCOMM '21 Table 1/2
/// DNN profiles: ResNet152, BERT, sBERT, LSTM, NCF, DeepLight, always with real 0.5–1% loss!).
pub fn tier1_scenarios() -> Vec<ScenarioSpec> {
    vec![
        // 1. ResNet152 (dense CNN gradients, 6W+3A, 24 MB > 3*4 MB = 12 MB!)
        ScenarioSpec {
            name: "t1_6w3a_resnet152_dense",
            description: "6W+3A 100G 0.5% loss: ResNet152 dense gradients (0% sparse, 24 MB)",
            cfg: cfg_for(6, 3, 100.0),
            phys: FabricPhysics {
                udp_loss_rate: 0.005,
                udp_reorder_jitter_us: 35,
                udp_dup_rate: 0.002,
                burst_loss_prob: 0.0,
                submit_stagger_us: 12,
                epoch_deadline_ms: 10000.0,
                seed: 0x8101,
            },
            epochs: vec![EpochSpec {
                tensor_len: 6_291_456, // 24 MiB
                pattern: SparsityPattern::Dense,
                seed: 0x9101,
            }],
            in_objective: true,
            tests_multi_epoch: false,
        },
        // 2. BERT (mixed dense / moderate sparsity ~20%, 6W+3A, 16 MB)
        ScenarioSpec {
            name: "t1_6w3a_bert_sparse20",
            description: "6W+3A 100G 1% loss: BERT gradient profile (~20% sparse, 16 MB)",
            cfg: cfg_for(6, 3, 100.0),
            phys: FabricPhysics {
                udp_loss_rate: 0.01,
                udp_reorder_jitter_us: 40,
                udp_dup_rate: 0.002,
                burst_loss_prob: 0.0,
                submit_stagger_us: 12,
                epoch_deadline_ms: 10000.0,
                seed: 0x8102,
            },
            epochs: vec![EpochSpec {
                tensor_len: 4_194_304, // 16 MiB
                pattern: SparsityPattern::ClusteredSparse {
                    density: 0.80,
                    cluster_len: 64,
                    shared_hot_frac: 0.70,
                },
                seed: 0x9102,
            }],
            in_objective: true,
            tests_multi_epoch: false,
        },
        // 3. sBERT (Top-K sparsified Transformer ~92% sparse, 6W+3A, 24 MB)
        ScenarioSpec {
            name: "t1_6w3a_sbert_sparse92",
            description: "6W+3A 100G 1% loss: sBERT sparse gradients (92% sparse, 24 MB, 2 epochs)",
            cfg: cfg_for(6, 3, 100.0),
            phys: FabricPhysics {
                udp_loss_rate: 0.01,
                udp_reorder_jitter_us: 40,
                udp_dup_rate: 0.002,
                burst_loss_prob: 0.0,
                submit_stagger_us: 12,
                epoch_deadline_ms: 8000.0,
                seed: 0x8103,
            },
            epochs: vec![
                EpochSpec {
                    tensor_len: 6_291_456, // 24 MiB
                    pattern: SparsityPattern::ClusteredSparse {
                        density: 0.08,
                        cluster_len: 64,
                        shared_hot_frac: 0.35,
                    },
                    seed: 0x9103,
                },
                EpochSpec {
                    tensor_len: 6_291_456,
                    pattern: SparsityPattern::ClusteredSparse {
                        density: 0.08,
                        cluster_len: 64,
                        shared_hot_frac: 0.30,
                    },
                    seed: 0x9104,
                },
            ],
            in_objective: true,
            tests_multi_epoch: true,
        },
        // 4. LSTM (language model embeddings ~95% sparse, 6W+3A, 24 MB)
        ScenarioSpec {
            name: "t1_6w3a_lstm_sparse95",
            description: "6W+3A 100G 1% loss: LSTM embedding gradients (95% sparse, 24 MB, 2 epochs)",
            cfg: cfg_for(6, 3, 100.0),
            phys: FabricPhysics {
                udp_loss_rate: 0.01,
                udp_reorder_jitter_us: 40,
                udp_dup_rate: 0.002,
                burst_loss_prob: 0.0,
                submit_stagger_us: 12,
                epoch_deadline_ms: 8000.0,
                seed: 0x8104,
            },
            epochs: vec![
                EpochSpec {
                    tensor_len: 6_291_456,
                    pattern: SparsityPattern::ClusteredSparse {
                        density: 0.05,
                        cluster_len: 64,
                        shared_hot_frac: 0.45,
                    },
                    seed: 0x9105,
                },
                EpochSpec {
                    tensor_len: 6_291_456,
                    pattern: SparsityPattern::ClusteredSparse {
                        density: 0.05,
                        cluster_len: 64,
                        shared_hot_frac: 0.40,
                    },
                    seed: 0x9106,
                },
            ],
            in_objective: true,
            tests_multi_epoch: true,
        },
        // 5. NCF (recommendation embeddings ~98% sparse, 6W+3A, 24 MB)
        ScenarioSpec {
            name: "t1_6w3a_ncf_sparse98",
            description: "6W+3A 100G 1% loss: NCF recommendation gradients (98% sparse, 24 MB, 2 epochs)",
            cfg: cfg_for(6, 3, 100.0),
            phys: FabricPhysics {
                udp_loss_rate: 0.01,
                udp_reorder_jitter_us: 40,
                udp_dup_rate: 0.002,
                burst_loss_prob: 0.0,
                submit_stagger_us: 12,
                epoch_deadline_ms: 8000.0,
                seed: 0x8105,
            },
            epochs: vec![
                EpochSpec {
                    tensor_len: 6_291_456,
                    pattern: SparsityPattern::ClusteredSparse {
                        density: 0.02,
                        cluster_len: 64,
                        shared_hot_frac: 0.30,
                    },
                    seed: 0x9107,
                },
                EpochSpec {
                    tensor_len: 6_291_456,
                    pattern: SparsityPattern::ClusteredSparse {
                        density: 0.02,
                        cluster_len: 64,
                        shared_hot_frac: 0.25,
                    },
                    seed: 0x9108,
                },
            ],
            in_objective: true,
            tests_multi_epoch: true,
        },
        // 6. DeepLight (CTR embedding table ~99.5% sparse, 6W+3A, 32 MB)
        ScenarioSpec {
            name: "t1_6w3a_deeplight_sparse995",
            description: "6W+3A 100G 1% loss: DeepLight CTR embeddings (99.5% sparse, 32 MB, 2 epochs)",
            cfg: cfg_for(6, 3, 100.0),
            phys: FabricPhysics {
                udp_loss_rate: 0.01,
                udp_reorder_jitter_us: 40,
                udp_dup_rate: 0.002,
                burst_loss_prob: 0.0,
                submit_stagger_us: 12,
                epoch_deadline_ms: 8000.0,
                seed: 0x8106,
            },
            epochs: vec![
                EpochSpec {
                    tensor_len: 8_388_608, // 32 MiB
                    pattern: SparsityPattern::ClusteredSparse {
                        density: 0.005,
                        cluster_len: 64,
                        shared_hot_frac: 0.25,
                    },
                    seed: 0x9109,
                },
                EpochSpec {
                    tensor_len: 8_388_608,
                    pattern: SparsityPattern::ClusteredSparse {
                        density: 0.005,
                        cluster_len: 64,
                        shared_hot_frac: 0.20,
                    },
                    seed: 0x910A,
                },
            ],
            in_objective: true,
            tests_multi_epoch: true,
        },
        // 7. 8W+4A scaling + multi-epoch regime-switching + non-aligned length
        ScenarioSpec {
            name: "t1_8w4a_mixed_multiepoch",
            description: "8W+4A 100G 1% loss: non-aligned 16.8 MB alternating 95% -> 99% -> all-zero -> disjoint (4 epochs)",
            cfg: cfg_for(8, 4, 100.0),
            phys: FabricPhysics {
                udp_loss_rate: 0.01,
                udp_reorder_jitter_us: 40,
                udp_dup_rate: 0.003,
                burst_loss_prob: 0.0005,
                submit_stagger_us: 15,
                epoch_deadline_ms: 10000.0,
                seed: 0x8107,
            },
            epochs: vec![
                EpochSpec {
                    tensor_len: 4_194_319, // non-aligned (~16.8 MB)
                    pattern: SparsityPattern::ClusteredSparse {
                        density: 0.05,
                        cluster_len: 64,
                        shared_hot_frac: 0.30,
                    },
                    seed: 0x9201,
                },
                EpochSpec {
                    tensor_len: 4_194_319,
                    pattern: SparsityPattern::ClusteredSparse {
                        density: 0.01,
                        cluster_len: 64,
                        shared_hot_frac: 0.20,
                    },
                    seed: 0x9202,
                },
                EpochSpec {
                    tensor_len: 4_194_319,
                    pattern: SparsityPattern::AllZero,
                    seed: 0x9203,
                },
                EpochSpec {
                    tensor_len: 4_194_319,
                    pattern: SparsityPattern::DisjointSparse {
                        density: 0.05,
                        block_len: 64,
                    },
                    seed: 0x9204,
                },
            ],
            in_objective: true,
            tests_multi_epoch: true,
        },
        // 8. 6W+3A 10G lossy burst stress (96% sparse, 16 MB, 2 epochs)
        ScenarioSpec {
            name: "t1_6w3a_10g_lossy_burst",
            description: "6W+3A 10G 1% bursty loss: 16 MB 96% sparse (2 epochs)",
            cfg: cfg_for(6, 3, 10.0),
            phys: FabricPhysics {
                udp_loss_rate: 0.01,
                udp_reorder_jitter_us: 45,
                udp_dup_rate: 0.003,
                burst_loss_prob: 0.001,
                submit_stagger_us: 15,
                epoch_deadline_ms: 15000.0,
                seed: 0x8108,
            },
            epochs: vec![
                EpochSpec {
                    tensor_len: 4_194_304, // 16 MiB
                    pattern: SparsityPattern::ClusteredSparse {
                        density: 0.04,
                        cluster_len: 64,
                        shared_hot_frac: 0.30,
                    },
                    seed: 0x9301,
                },
                EpochSpec {
                    tensor_len: 4_194_304,
                    pattern: SparsityPattern::ClusteredSparse {
                        density: 0.04,
                        cluster_len: 64,
                        shared_hot_frac: 0.25,
                    },
                    seed: 0x9302,
                },
            ],
            in_objective: true,
            tests_multi_epoch: true,
        },
    ]
}

/// Evaluate an interior implementation across a suite of scenarios (`cpu_time_scale = 0.0`).
pub fn run_suite(
    suite_name: &str,
    interior: &dyn InNetAllReduceInterior,
    scenarios: &[ScenarioSpec],
) -> SuiteReport {
    run_suite_with_cpu(suite_name, interior, scenarios, 0.0)
}

/// Evaluate an interior implementation across a suite of scenarios with optional
/// host CPU callback metering (`cpu_time_scale > 0.0`).
pub fn run_suite_with_cpu(
    suite_name: &str,
    interior: &dyn InNetAllReduceInterior,
    scenarios: &[ScenarioSpec],
    cpu_time_scale: f64,
) -> SuiteReport {
    run_suite_with_model(
        suite_name,
        interior,
        scenarios,
        FabricModel {
            cpu_time_scale,
            hca_model: false,
        },
    )
}

/// Evaluate an interior implementation across a suite of scenarios under a full `FabricModel`.
pub fn run_suite_with_model(
    suite_name: &str,
    interior: &dyn InNetAllReduceInterior,
    scenarios: &[ScenarioSpec],
    model: FabricModel,
) -> SuiteReport {
    let mut reports = Vec::with_capacity(scenarios.len());

    let mut g1_ok = true;
    let mut g2_ok = true;
    let mut g3_ok = true;
    let mut g4_ok = true;
    let mut g1_msgs = Vec::new();
    let mut g2_msgs = Vec::new();
    let mut g3_msgs = Vec::new();
    let mut g4_msgs = Vec::new();

    let mut norm_ms_sum = 0.0f64;
    let mut wire_ratio_sum = 0.0f64;
    let mut obj_count = 0usize;
    let mut max_agg_peak = 0usize;
    let mut total_udp = 0u64;
    let mut total_rdma = 0u64;
    let mut total_tcp = 0u64;
    let mut total_worker_cpu_ms = 0.0f64;
    let mut total_agg_cpu_ms = 0.0f64;
    let mut total_rdma_tx_stall_ms = 0.0f64;
    let mut total_rdma_tx_full_events = 0u64;
    let mut total_rdma_rnr_stall_ms = 0.0f64;
    let mut total_rdma_rnr_events = 0u64;

    for sc in scenarios {
        let epoch_inputs: Vec<Vec<Vec<f32>>> = sc
            .epochs
            .iter()
            .map(|ep| generate_epoch_tensors(sc.cfg.num_workers, ep))
            .collect();

        let out: SimRunOutcome = run_sim_with_model(
            interior,
            &sc.cfg,
            &sc.phys,
            &epoch_inputs,
            model,
        );

        // Physics dense-transfer lower bounds (baseline-free!)
        let n_f = sc.cfg.num_workers as f64;
        let bytes_per_ms = (sc.cfg.link_bandwidth_gbps * 1e9 / 8.0) / 1000.0;
        let rtt_ms = sc.cfg.base_rtt_us as f64 / 1000.0;
        let mut ref_dense_ms = 0.0f64;
        let mut ref_dense_wire_bytes = 0u64;
        for ep in &sc.epochs {
            let s_bytes = (ep.tensor_len * 4) as f64;
            let dense_ring_per_worker = 2.0 * (n_f - 1.0) / n_f * s_bytes;
            ref_dense_ms += (dense_ring_per_worker / bytes_per_ms) + rtt_ms;
            ref_dense_wire_bytes += (2.0 * (n_f - 1.0) * s_bytes).round() as u64;
        }
        let wire_bytes = out.stats.total_wire_bytes();
        let norm_ms = if ref_dense_ms > 0.0 {
            out.total_completion_ms / ref_dense_ms
        } else {
            1.0
        };
        let wire_ratio = if ref_dense_wire_bytes > 0 {
            (wire_bytes as f64) / (ref_dense_wire_bytes as f64)
        } else {
            1.0
        };

        if !out.all_numerical_ok {
            g1_ok = false;
            g1_msgs.push(format!("[{}] {}", sc.name, out.error_detail));
        }
        if !out.all_completed {
            g2_ok = false;
            g2_msgs.push(format!("[{}] {}", sc.name, out.error_detail));
        }
        if !out.agg_budget_ok {
            g3_ok = false;
            g3_msgs.push(format!(
                "[{}] peak aggregator memory {} B > budget {} B",
                sc.name, out.agg_max_peak_bytes, sc.cfg.agg_slot_budget_bytes
            ));
        }
        if sc.tests_multi_epoch && (!out.multi_epoch_ok || !out.all_completed || !out.all_numerical_ok) {
            if !out.multi_epoch_ok {
                g4_ok = false;
                g4_msgs.push(format!("[{}] multi-epoch contamination: {}", sc.name, out.error_detail));
            }
        }

        if sc.in_objective {
            norm_ms_sum += norm_ms;
            wire_ratio_sum += wire_ratio;
            obj_count += 1;
        }
        max_agg_peak = max_agg_peak.max(out.agg_max_peak_bytes);
        total_udp += out.stats.udp_wire_bytes;
        total_rdma += out.stats.rdma_wire_bytes;
        total_tcp += out.stats.tcp_wire_bytes;
        let worker_cpu_ms = (out.stats.worker_cpu_ns as f64) / 1_000_000.0;
        let agg_cpu_ms = (out.stats.agg_cpu_ns as f64) / 1_000_000.0;
        let rdma_tx_stall_ms = (out.stats.rdma_tx_stall_ns as f64) / 1_000_000.0;
        let rdma_rnr_stall_ms = (out.stats.rdma_rnr_stall_ns as f64) / 1_000_000.0;
        total_worker_cpu_ms += worker_cpu_ms;
        total_agg_cpu_ms += agg_cpu_ms;
        total_rdma_tx_stall_ms += rdma_tx_stall_ms;
        total_rdma_tx_full_events += out.stats.rdma_tx_full_events;
        total_rdma_rnr_stall_ms += rdma_rnr_stall_ms;
        total_rdma_rnr_events += out.stats.rdma_rnr_events;

        let tensor_bytes = sc.epochs.first().map(|e| e.tensor_len * 4).unwrap_or(0);
        reports.push(ScenarioReport {
            name: sc.name.to_string(),
            description: sc.description.to_string(),
            in_objective: sc.in_objective,
            num_workers: sc.cfg.num_workers,
            num_aggregators: sc.cfg.num_aggregators,
            link_gbps: sc.cfg.link_bandwidth_gbps,
            udp_loss_rate: sc.phys.udp_loss_rate,
            tensor_bytes,
            num_epochs: sc.epochs.len(),
            completion_ms: out.total_completion_ms,
            ref_dense_ms,
            norm_completion_ms: norm_ms,
            wire_bytes,
            ref_dense_wire_bytes,
            wire_bytes_ratio: wire_ratio,
            udp_wire_bytes: out.stats.udp_wire_bytes,
            rdma_wire_bytes: out.stats.rdma_wire_bytes,
            tcp_wire_bytes: out.stats.tcp_wire_bytes,
            worker_cpu_ms,
            agg_cpu_ms,
            rdma_tx_stall_ms,
            rdma_tx_full_events: out.stats.rdma_tx_full_events,
            rdma_rnr_stall_ms,
            rdma_rnr_events: out.stats.rdma_rnr_events,
            agg_max_peak_bytes: out.agg_max_peak_bytes,
            numerical_ok: out.all_numerical_ok,
            liveness_ok: out.all_completed,
            agg_budget_ok: out.agg_budget_ok,
            multi_epoch_ok: out.multi_epoch_ok,
            error_detail: out.error_detail,
        });
    }

    let norm_completion_ms = if obj_count > 0 {
        norm_ms_sum / obj_count as f64
    } else {
        0.0
    };
    let wire_bytes_ratio = if obj_count > 0 {
        wire_ratio_sum / obj_count as f64
    } else {
        0.0
    };
    let primary_metric = 0.65 * norm_completion_ms + 0.35 * wire_bytes_ratio;
    let passed = g1_ok && g2_ok && g3_ok && g4_ok;

    SuiteReport {
        suite_name: suite_name.to_string(),
        interior_name: interior.name().to_string(),
        passed,
        g1_numerical_ok: g1_ok,
        g2_liveness_ok: g2_ok,
        g3_agg_budget_ok: g3_ok,
        g4_multi_epoch_ok: g4_ok,
        g1_detail: if g1_msgs.is_empty() {
            "all epochs matched exact f64 sum within tolerance".to_string()
        } else {
            g1_msgs.join("; ")
        },
        g2_detail: if g2_msgs.is_empty() {
            "all epochs completed within deadline under packet loss/reorder/dup".to_string()
        } else {
            g2_msgs.join("; ")
        },
        g3_detail: if g3_msgs.is_empty() {
            format!("peak aggregator memory {} B <= 4194304 B", max_agg_peak)
        } else {
            g3_msgs.join("; ")
        },
        g4_detail: if g4_msgs.is_empty() {
            "all multi-epoch runs isolated with zero straggler contamination".to_string()
        } else {
            g4_msgs.join("; ")
        },
        norm_completion_ms,
        wire_bytes_ratio,
        primary_metric,
        agg_max_peak_bytes: max_agg_peak,
        total_udp_wire_bytes: total_udp,
        total_rdma_wire_bytes: total_rdma,
        total_tcp_wire_bytes: total_tcp,
        total_worker_cpu_ms,
        total_agg_cpu_ms,
        total_rdma_tx_stall_ms,
        total_rdma_tx_full_events,
        total_rdma_rnr_stall_ms,
        total_rdma_rnr_events,
        scenarios: reports,
    }
}
