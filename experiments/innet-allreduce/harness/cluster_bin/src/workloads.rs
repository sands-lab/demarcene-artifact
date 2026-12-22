//! Benchmark workloads for real-cluster evaluation (using the exact same deterministic
//! `perimeter::scenarios::generate_epoch_tensors` generator as `SimFabric`).

use perimeter::scenarios::{generate_epoch_tensors, EpochSpec, SparsityPattern};

#[derive(Debug, Clone)]
pub struct WorkloadDef {
    pub name: &'static str,
    pub description: &'static str,
    pub tensor_len: usize,
    pub pattern: SparsityPattern,
    pub base_seed: u64,
}

/// 24 MiB (6,291,456 f32s) Tier-1-aligned workload suite spanning 0% to 99% sparsity.
pub fn suite_by_name(suite: &str) -> Result<Vec<WorkloadDef>, String> {
    let n24m = 6_291_456usize; // 24 MiB of f32
    let n1m = 262_144usize; // 1 MiB of f32 (fast smoke test)
    let all_24m = vec![
        WorkloadDef {
            name: "dense_0%",
            description: "24 MiB dense (ResNet152-like, 0% sparse)",
            tensor_len: n24m,
            pattern: SparsityPattern::Dense,
            base_seed: 0xC100_0001,
        },
        WorkloadDef {
            name: "sparse_50%",
            description: "24 MiB 50% clustered sparse (cluster=64, hot=0.50)",
            tensor_len: n24m,
            pattern: SparsityPattern::ClusteredSparse {
                density: 0.50,
                cluster_len: 64,
                shared_hot_frac: 0.50,
            },
            base_seed: 0xC100_0002,
        },
        WorkloadDef {
            name: "sparse_90%",
            description: "24 MiB 90% clustered sparse (sBERT-like, cluster=64, hot=0.35)",
            tensor_len: n24m,
            pattern: SparsityPattern::ClusteredSparse {
                density: 0.10,
                cluster_len: 64,
                shared_hot_frac: 0.35,
            },
            base_seed: 0xC100_0003,
        },
        WorkloadDef {
            name: "sparse_95%",
            description: "24 MiB 95% clustered sparse (LSTM-like, cluster=64, hot=0.45)",
            tensor_len: n24m,
            pattern: SparsityPattern::ClusteredSparse {
                density: 0.05,
                cluster_len: 64,
                shared_hot_frac: 0.45,
            },
            base_seed: 0xC100_0004,
        },
        WorkloadDef {
            name: "sparse_99%",
            description: "24 MiB 99% clustered sparse (DeepLight-like, cluster=64, hot=0.30)",
            tensor_len: n24m,
            pattern: SparsityPattern::ClusteredSparse {
                density: 0.01,
                cluster_len: 64,
                shared_hot_frac: 0.30,
            },
            base_seed: 0xC100_0005,
        },
    ];

    match suite {
        "full" | "24m" | "all" => Ok(all_24m),
        "smoke" => Ok(vec![
            WorkloadDef {
                name: "smoke_dense_1m",
                description: "1 MiB dense smoke test",
                tensor_len: n1m,
                pattern: SparsityPattern::Dense,
                base_seed: 0x5000_0001,
            },
            WorkloadDef {
                name: "smoke_sparse95_1m",
                description: "1 MiB 95% clustered sparse smoke test",
                tensor_len: n1m,
                pattern: SparsityPattern::ClusteredSparse {
                    density: 0.05,
                    cluster_len: 64,
                    shared_hot_frac: 0.40,
                },
                base_seed: 0x5000_0002,
            },
        ]),
        other => {
            if let Some(found) = all_24m.into_iter().find(|w| w.name == other) {
                Ok(vec![found])
            } else {
                Err(format!(
                    "Unknown workload `{other}` (expected full, smoke, dense_0%, sparse_50%, sparse_90%, sparse_95%, sparse_99%)"
                ))
            }
        }
    }
}

/// Generate worker `worker_id`'s input tensor AND the exact f64 sum + sum_abs across all workers
/// for a given workload and epoch variant (rotating a tiny pool of distinct epoch tensors keeps
/// warmup/timed epochs fast to set up while exercising multi-epoch isolation with fresh data).
pub fn generate_worker_and_expected(
    num_workers: usize,
    worker_id: usize,
    wl: &WorkloadDef,
    variant_idx: u64,
) -> (Vec<f32>, Vec<f64>, Vec<f64>) {
    let spec = EpochSpec {
        tensor_len: wl.tensor_len,
        pattern: wl.pattern,
        seed: wl.base_seed ^ variant_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15),
    };
    let all = generate_epoch_tensors(num_workers, &spec);
    let n = wl.tensor_len;
    let mut expected = vec![0.0f64; n];
    let mut sum_abs = vec![0.0f64; n];
    for w_vec in &all {
        for (i, &v) in w_vec.iter().enumerate() {
            let vf = v as f64;
            expected[i] += vf;
            sum_abs[i] += vf.abs();
        }
    }
    let mine = all.into_iter().nth(worker_id).expect("worker_id in range");
    (mine, expected, sum_abs)
}

/// Check numerical accuracy using the exact contract tolerance from `SimFabric`:
/// `|actual - expected| <= 1e-4 * max(sum_abs, |expected|) + 1e-5`.
pub fn verify_numerical(
    actual: &[f32],
    expected: &[f64],
    sum_abs: &[f64],
) -> (bool, f64, f64, String) {
    if actual.len() != expected.len() {
        return (
            false,
            f64::INFINITY,
            f64::INFINITY,
            format!("len mismatch: got {}, expected {}", actual.len(), expected.len()),
        );
    }
    let mut max_abs = 0.0f64;
    let mut max_rel = 0.0f64;
    for i in 0..actual.len() {
        let a = actual[i] as f64;
        let ex = expected[i];
        if !a.is_finite() {
            return (
                false,
                f64::INFINITY,
                f64::INFINITY,
                format!("idx {i}: non-finite {a} (expected {ex:.6})"),
            );
        }
        let abs_err = (a - ex).abs();
        let rel_err = abs_err / ex.abs().max(1.0);
        if abs_err > max_abs {
            max_abs = abs_err;
        }
        if rel_err > max_rel {
            max_rel = rel_err;
        }
        let tol = 1e-4 * sum_abs[i].max(ex.abs()) + 1e-5;
        if abs_err > tol {
            return (
                false,
                max_abs,
                max_rel,
                format!("idx {i}: got {a:.6}, expected {ex:.6} (abs_err={abs_err:.3e}, tol={tol:.3e})"),
            );
        }
    }
    (true, max_abs, max_rel, String::new())
}
