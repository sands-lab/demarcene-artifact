//! Exterior persistent-memory harness for Experiment E2 (verus-kv).
//!
//! Provides:
//! - `pm_region`: `PmRegion` trait, `VolatilePmMock`, `FileBackedPm` (mmap+msync),
//!   and `AdversarialPmRegion` (cacheline-granular dirty tracking + crash-subset replay + bit-flip).
//! - `flat_kv_trait`: 9-method Flat-KV exterior API (`FlatKvApi`), `SetupParams`, `KvError`, CRC64.
//! - `candidate`: Candidate implementation module (overwritten in staged build dirs during eval).

pub mod candidate;
pub mod flat_kv_trait;
pub mod flat_spec_v;
pub mod pm_region;

#[cfg(test)]
mod tier0_tests;

#[cfg(test)]
mod tier1_adversarial_tests;
