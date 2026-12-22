//! Verbatim untouched E7 (`InNetAllReduce`) synthesized interiors from `claude-opus-5-5`.
//!
//! Each submodule is a byte-for-byte copy of the corresponding snapshot `candidate/src/lib.rs`
//! evaluated by the real-cluster driver (`cluster_bin`) through the exact same
//! `perimeter::InNetAllReduceInterior` trait as the locked baselines.

#![allow(dead_code, unused_imports, unused_variables, clippy::all)]

pub mod e7_cpu_aware_fp;
pub mod e7_cpu_aware_opt;
pub mod e7_hca_aware_fp;
pub mod e7_hca_aware_opt;
pub mod e7_hca_aware_warm_opt;
pub mod e7_hca_aware_warm_nortt_opt;
pub mod e7_hca_aware_15us_warm_opt;
pub mod e7_lossless_opt;
pub mod e7_standard_fp;
pub mod e7_standard_opt;

use perimeter::InNetAllReduceInterior;

struct NamedWrapper<T> {
    label: &'static str,
    inner: T,
}

impl<T: InNetAllReduceInterior> InNetAllReduceInterior for NamedWrapper<T> {
    fn name(&self) -> &'static str {
        self.label
    }

    fn create_worker(
        &self,
        worker_id: usize,
        cfg: &perimeter::ClusterConfig,
    ) -> Box<dyn perimeter::WorkerNode> {
        self.inner.create_worker(worker_id, cfg)
    }

    fn create_aggregator(
        &self,
        agg_id: usize,
        cfg: &perimeter::ClusterConfig,
    ) -> Box<dyn perimeter::AggregatorNode> {
        self.inner.create_aggregator(agg_id, cfg)
    }
}

pub fn by_name(name: &str) -> Option<Box<dyn InNetAllReduceInterior>> {
    match name {
        "e7_standard_fp" => Some(Box::new(NamedWrapper {
            label: "e7_standard_fp",
            inner: e7_standard_fp::CandidateInterior::new(),
        })),
        "e7_standard_opt" => Some(Box::new(NamedWrapper {
            label: "e7_standard_opt",
            inner: e7_standard_opt::CandidateInterior::new(),
        })),
        "e7_lossless_opt" => Some(Box::new(NamedWrapper {
            label: "e7_lossless_opt",
            inner: e7_lossless_opt::CandidateInterior::new(),
        })),
        "e7_cpu_aware_fp" => Some(Box::new(NamedWrapper {
            label: "e7_cpu_aware_fp",
            inner: e7_cpu_aware_fp::CandidateInterior::new(),
        })),
        "e7_cpu_aware_opt" => Some(Box::new(NamedWrapper {
            label: "e7_cpu_aware_opt",
            inner: e7_cpu_aware_opt::CandidateInterior::new(),
        })),
        "e7_hca_aware_fp" => Some(Box::new(NamedWrapper {
            label: "e7_hca_aware_fp",
            inner: e7_hca_aware_fp::CandidateInterior::new(),
        })),
        "e7_hca_aware_opt" => Some(Box::new(NamedWrapper {
            label: "e7_hca_aware_opt",
            inner: e7_hca_aware_opt::CandidateInterior::new(),
        })),
        "e7_hca_aware_warm_opt" => Some(Box::new(NamedWrapper {
            label: "e7_hca_aware_warm_opt",
            inner: e7_hca_aware_warm_opt::CandidateInterior::new(),
        })),
        "e7_hca_aware_warm_nortt_opt" => Some(Box::new(NamedWrapper {
            label: "e7_hca_aware_warm_nortt_opt",
            inner: e7_hca_aware_warm_nortt_opt::CandidateInterior::new(),
        })),
        "e7_hca_aware_15us_warm_opt" => Some(Box::new(NamedWrapper {
            label: "e7_hca_aware_15us_warm_opt",
            inner: e7_hca_aware_15us_warm_opt::CandidateInterior::new(),
        })),
        _ => None,
    }
}

pub fn all_synthesized_names() -> &'static [&'static str] {
    &[
        "e7_standard_fp",
        "e7_standard_opt",
        "e7_lossless_opt",
        "e7_cpu_aware_fp",
        "e7_cpu_aware_opt",
        "e7_hca_aware_fp",
        "e7_hca_aware_opt",
        "e7_hca_aware_warm_opt",
        "e7_hca_aware_warm_nortt_opt",
        "e7_hca_aware_15us_warm_opt",
    ]
}
