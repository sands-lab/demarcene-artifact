# `demarcene-artifact`

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25531212.svg)](https://doi.org/10.5281/zenodo.25531212)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Companion experimental artifact for:

> **Abstraction Is Dead. Long Live Abstraction.**
> *Systems Design in the Demarcene*
> Marco Canini (KAUST)

This repository contains the complete exterior boundary contracts, grounding manifests, static confinement auditors, two-phase synthesis harness, reference baselines, verbatim synthesized interior snapshots, and structured experimental results across all seven evaluated systems domains (**E1–E7**).

The standalone exterior boundary language compiler **`demarca`** is published separately at:
- **Compiler repository:** [`https://github.com/demarca-lang/demarca`](https://github.com/demarca-lang/demarca) (pinned release tag **`v0.2.0`**, Apache-2.0).

---

## 1. Two Reproduction Modes

This artifact supports two distinct workflows:

1. **Fast Deterministic Verification (No LLM API Key Required)** — Recommended for artifact evaluation and independent verification. Compiles all `.dmc` boundary contracts with `demarca v0.2.0`, verifies canonical SHA-256 contract digests, runs the static confinement auditors, validates all unit/harness test suites, evaluates the locked baselines and archived synthesized interiors (including E2 Rust crash-replay tests, E4 Z3 verification, E5 Go simulator + synthesized interiors, and E7 Rust discrete-event simulator $\widehat{E}/\widehat{E}'/\widehat{E}''$), and regenerates cross-domain summary tables from `results/`. Runs in **~1–2 minutes** inside Docker on macOS or Linux.
2. **Full Two-Phase Synthesis Loop (Requires LLM API Key)** — Re-runs Phase 1 (correctness against $\widehat{E}_{\mathrm{loop}}$) and Phase 2 (optimization under tamper-guarded perimeters) followed by symmetric held-out promotion-gate evaluation ($\widehat{E}_{\mathrm{gate}}$) on both `first_pass` and `best_opt` snapshots. Supports Claude CLI (`ANTHROPIC_API_KEY`) or any Anthropic/OpenAI-compatible endpoint configured in `common/model_config.yaml`, plus a zero-cost `--dry-run-mock` mode.

---

## 2. Environment & Hardware Compatibility Matrix

We explicitly distinguish what runs inside a standard container from what requires host kernel features or RDMA hardware:

| Domain | Standard Docker (macOS / Linux, x86_64 & arm64) | Linux Host + `--device /dev/fuse --cap-add SYS_ADMIN` | RDMA Cluster (`libibverbs`, ConnectX-5 / RoCE v2) |
|---|---|---|---|
| **Contracts (`demarca v0.2.0`)** | Full `check`, `compile`, `emit-stub`, SHA-256 verification | Same | Same |
| **`common/` Harness** | Full tamper-guard, confinement, telemetry, mock runner, & `aggregate.py` | Same | Same |
| **E1: SpecFS (C / FUSE)** | Static confinement auditor, strace parser, mount-flag & adapter tests | Full FUSE mount, POSIX conformance (`tier0`/`tier1`), & FUSE microbenchmarks | Not needed |
| **E2: Verus-KV (Rust)** | Static auditor, adapter tests, & full Rust crash-replay / bit-flip / linearizability suite (`cargo test`); optional Verus binary for `arm_b0` | Same | Not needed |
| **E3: Maelstrom-KV (Go)** | Go static confinement auditor, fault-proxy/Porcupine builds, & adapter tests | Same | Not needed |
| **E4: Cocoon (Python / Z3)** | Full Python confinement auditor, F10/Purdue topologies, layered baseline, & Z3 SMT verification | Same | Not needed |
| **E5: NetCompose (Go)** | Full `demarca` B1/B2/B3 compilation, Go simulator (`go test`), baselines, & archived `best_opt` synthesized interiors | Same | Not needed |
| **E6: $\partial\text{Box}$ / $\Omega\text{Box}$ (Rust / FUSE / Landlock)** | Full `demarca` contract compilation, Rust stub compilation, static auditor, & wrapper/harness unit tests | Live FUSE + Linux 5.13+ Landlock sandbox execution & trace replay (`delbox_2way`, `collapsed_rust`) | Not needed |
| **E7: InNetAllReduce (Rust / RDMA)** | Full `demarca` check/compile/stub match (`d8b42203...`), pure-Rust confinement auditor, & standalone discrete-event simulator (`runner_bin`) reproducing $\widehat{E} \to \widehat{E}' \to \widehat{E}''$ across all 5 baselines & all 10 verbatim synthesized interiors | Same | Live 100 Gbps multi-node RoCE v2 benchmark (`harness/cluster_bin`) |

---

## 3. Quickstart: Mode 1 (Deterministic Verification, No API Key)

### Option A: Docker (Recommended)

Build the self-contained Ubuntu 24.04 image (installs Rust stable, Go 1.23.6, Python 3 + Z3 + pytest, GCC + `libfuse3-dev`, and pinned `demarca v0.2.0`):

```bash
docker build -t demarcene-artifact .
docker run --rm demarcene-artifact
```

> **Note (Offline / Local `demarca` Build):** If you have a local checkout of `demarca` (e.g., at `../demarca`), you can build without fetching from GitHub via Docker BuildKit:
> ```bash
> docker build --build-context demarca_src=../demarca -t demarcene-artifact .
> ```

To open an interactive shell inside the container (optionally passing `/dev/fuse` on a Linux host for E1/E6 live FUSE tests):

```bash
# Portable interactive shell (macOS or Linux)
docker run --rm -it demarcene-artifact bash

# Linux host with FUSE + Landlock support (E1 / E6 live benchmarks)
docker run --rm -it --device /dev/fuse --cap-add SYS_ADMIN demarcene-artifact bash
```

### Option B: Native Host (macOS or Linux)

Prerequisites: Rust (stable), Go 1.23+, Python 3.10+ (`pip install z3-solver pytest pyyaml`), and `demarca v0.2.0`:

```bash
cargo install --git https://github.com/demarca-lang/demarca --tag v0.2.0 --locked
bash scripts/verify_artifact.sh
```

### Regenerating Summary Tables from Archived Results

```bash
python3 -m common.eval.aggregate --results-dir results \
  --md-out /tmp/summary.md \
  --tex-out /tmp/summary.tex \
  --csv-out /tmp/summary.csv
```

### Running E7 (InNetAllReduce) Simulator Locally ($\widehat{E} \to \widehat{E}' \to \widehat{E}''$)

The standalone Rust discrete-event simulator (`experiments/innet-allreduce/harness/runner_bin`) reproduces the full physics-refinement loop without RDMA hardware:

```bash
# 1. Evaluate all 5 locked baselines on Tier-0 under standard (E-hat), CPU-aware (E-hat'), and HCA-aware (E-hat'') models
cargo run --release --manifest-path experiments/innet-allreduce/harness/Cargo.toml \
  --bin runner_bin -- --mode baseline --baseline all --tier 0

cargo run --release --manifest-path experiments/innet-allreduce/harness/Cargo.toml \
  --bin runner_bin -- --mode baseline --baseline all --tier 1 --hca-model

# 2. Evaluate any verbatim synthesized interior (e.g., e7_hca_aware_warm_opt or e7_hca_aware_15us_warm_opt)
#    by copying it into a temporary workspace or candidate/src/lib.rs:
cp experiments/innet-allreduce/harness/synthesized/src/e7_hca_aware_warm_opt.rs \
   experiments/innet-allreduce/harness/candidate/src/lib.rs
cargo run --release --manifest-path experiments/innet-allreduce/harness/Cargo.toml \
  --bin runner_bin -- --mode tier1 --hca-model

# 3. 15us-RTT sensitivity check (E7-v3'')
cp experiments/innet-allreduce/harness/synthesized/src/e7_hca_aware_15us_warm_opt.rs \
   experiments/innet-allreduce/harness/candidate/src/lib.rs
cargo run --release --manifest-path experiments/innet-allreduce/harness/Cargo.toml \
  --bin runner_bin -- --mode tier1 --hca-model --base-rtt-us 15
```

If you have a multi-node Linux cluster with ConnectX-5/RoCE v2 NICs and `libibverbs-dev`, build and run the live RDMA driver in `experiments/innet-allreduce/harness/cluster_bin`:

```bash
cargo build --release --manifest-path experiments/innet-allreduce/harness/cluster_bin/Cargo.toml
# Run worker/aggregator ranks with --role worker|agg --interior <baseline_or_e7_snapshot> --rdma-dev mlx5_1 ...
```

---

## 4. Quickstart: Mode 2 (Full Synthesis Loop, Requires LLM API Key)

The unified two-phase synthesis harness lives in `common/synth/runner.py`, driven by `common/model_config.yaml`.

### Zero-Cost Pipeline Dry Run (Mock Backend)

```bash
PYTHONPATH=. python3 -m common.synth.runner \
  --adapter experiments/net-compose/compiled_adapter.py:NetComposeCompiledAdapter \
  --arm b2_unified \
  --config common/model_config.yaml \
  --out-dir /tmp/mock_e5_run \
  --dry-run-mock
```

### Live Synthesis Run (Claude CLI / Anthropic-Compatible API)

1. Install Claude Code CLI (`claude`) and export your API key (and optional base URL if using an Anthropic-compatible proxy):
   ```bash
   export ANTHROPIC_API_KEY="your-key-here"
   # Optional overrides:
   export WHATLIVES_BACKEND="claude-cli"
   export WHATLIVES_CLAUDE_MODEL="claude-opus-5-5"
   ```
2. Configure iteration, wall-clock, and USD spend caps in `common/model_config.yaml` (`budgets:` and per-experiment `overrides:`).
3. Launch any experiment arm via `common.synth.runner`:
   ```bash
   # Example: E5 NetCompose B2 (demarca-compiled adapter)
   PYTHONPATH=. python3 -m common.synth.runner \
     --adapter experiments/net-compose/compiled_adapter.py:NetComposeCompiledAdapter \
     --arm b2_unified \
     --config common/model_config.yaml \
     --out-dir out/net-compose/b2_unified

   # Example: E7 InNetAllReduce HCA-aware (warm-started from e7_cpu_aware_opt)
   PYTHONPATH=. python3 -m common.synth.runner \
     --adapter experiments/innet-allreduce/compiled_adapter.py:E7CompiledAdapter \
     --arm hca_aware \
     --config common/model_config.yaml \
     --out-dir out/innet-allreduce/hca_aware_warm
   ```

---

## 5. Artifact Layout & Paper Traceability (Table 10 Map)

### Top-Level Layout

```text
demarcene-artifact/
├── README.md                     # This guide
├── Dockerfile                    # Reproducible Ubuntu 24.04 container (Rust, Go, Python/Z3, demarca v0.2.0)
├── LICENSE / NOTICE              # Apache-2.0 license and attribution
├── CITATION.cff                  # Machine-readable citation metadata
├── scripts/
│   └── verify_artifact.sh        # Single-command deterministic verification suite
├── common/
│   ├── model_config.yaml         # Unified LLM backend & budget configuration
│   ├── synth/                    # Two-phase runner, compiled_adapter (demarca bridge), ManifestGuard, telemetry
│   ├── eval/aggregate.py         # Cross-domain table generator (Markdown / LaTeX / CSV)
│   └── tests/                    # Harness & tamper-guard unit tests
├── experiments/
│   ├── specfs/                   # E1: SpecFS (POSIX/FUSE boundary, static & strace auditors, baselines)
│   ├── verus-kv/                 # E2: Verus-KV (flat_spec_v.rs, crash-replay Rust harness, Verus auditor)
│   ├── maelstrom-kv/             # E3: Maelstrom-KV (fault-proxy, Porcupine checker, etcd/raft baseline)
│   ├── cocoon/                   # E4: Cocoon (F10/Purdue topologies, layered ref, Z3 verifier, py_audit)
│   ├── net-compose/              # E5: NetCompose (B1/B2/B3 .dmc contracts, Go simulator, baselines)
│   ├── omegabox/                 # E6: DelBox / OmegaBox (.dmc contracts, Rust/FUSE/Landlock harness)
│   └── innet-allreduce/          # E7: InNetAllReduce (innet_allreduce.dmc, Rust simulator, cluster_bin, 10 snapshots)
└── results/
    ├── aggregate/                # Regenerated summary.{csv,md,tex}
    ├── constraints.jsonl         # Empirical constraint ledger across E1–E7
    ├── attribution/              # Structured attribution JSONs (e1–e5)
    ├── exclusive/                # Exclusive-node latency/throughput comparison JSONs
    ├── _wave4b_pilot/            # E2 crash-replay pilot (`arm_a_pilot`)
    ├── specfs/ & specfs_opus55/  # E1 summaries, run logs, baselines, & snapshots (incl. SpecFS-Opus55)
    ├── verus-kv/                 # E2 summaries, run logs, baselines, & FLATKV01/FLATKV05 snapshots
    ├── maelstrom-kv/             # E3 summaries, run logs, baselines, & snapshots
    ├── cocoon/                   # E4 summaries, run logs, baselines, & snapshots
    ├── net-compose/              # E5 summaries, run logs, & snapshots (B1/B2/B3 + 3 ablations)
    ├── omegabox/                 # E6 snapshots (`delbox_2way`, `collapsed_rust`, `ablation_no_isolation`) & Linux 6.8 JSONs
    └── innet_allreduce_rocs*/    # E7 simulator + 100 Gbps RoCE v2 cluster JSONs (v1, v2, v3, v3', v3'')
```

### 1-to-1 Paper Terminology $\longrightarrow$ Repository Identifier Map (Paper Table 10)

| Scope / Domain | Paper Terminology $\longrightarrow$ Repository Identifier & Path |
|---|---|
| **Global harness** | In-loop proxy verifier ($\widehat{E}_{\mathrm{loop}}$) $\to$ `tier0`; held-out promotion gate ($\widehat{E}_{\mathrm{gate}}$) $\to$ `tier1`; initial passing build $\to$ `first_pass`; optimized build $\to$ `best_opt`; empirical constraint ledger $\to$ `results/constraints.jsonl`. |
| **E1: SpecFS** (`experiments/specfs/`, `results/specfs/`) | metadata-optimized $\to$ `i_meta`; I/O-optimized $\to$ `i_io`; general-purpose $\to$ `i_general`; no-invariants ablation $\to$ `i_ablation_b0`; same-model SpecFS control $\to$ `SpecFS-Opus55` (`results/specfs_opus55/snapshots/`); no-op FUSE ceiling $\to$ `baseline/null_fuse.c`; open-file unlink edge case $\to$ `unlink_while_open_rw_and_nlink`. |
| **E2: Verus-KV** (`experiments/verus-kv/`, `results/verus-kv/`) | crash-replay pilot / arm $\to$ `arm_a_pilot` (`results/_wave4b_pilot/verus-kv_arm_a/`) / `arm_a`; initial four-flush redo log $\to$ `FLATKV01` (`arm_a/snapshots/first_pass/`); optimized single-flush redo ring $\to$ `FLATKV05` (`arm_a/snapshots/best_opt/`); Verus formal-proof arm $\to$ `arm_b0`; layered shadow-copy reference $\to$ `baseline_ref`; held-out checks $\to$ `crash_prefix`, `multi_crash`, `bit_flip`, `linearizability`. |
| **E3: Maelstrom-KV** (`experiments/maelstrom-kv/`, `results/maelstrom-kv/`) | full-chaos verifier $\to$ `e2_full_nemesis`; crash-and-drop verifier $\to$ `e1_crash_drop`; benign-only verifier $\to$ `e0_benign`; safety-only (no-liveness) verifier $\to$ `b_no_live`. |
| **E4: Cocoon** (`experiments/cocoon/`, `results/cocoon/`) | F10 datacenter failover $\to$ `f10_collapsed`; Purdue enterprise security $\to$ `purdue_collapsed`; weak-proxy ablation $\to$ `e4_hack_ablation`; core switch $\to$ `core_0`; DMZ-to-guest leak $\to$ `h_dmz_0 -> h_guest_0`. |
| **E5: NetCompose** (`experiments/net-compose/`, `results/net-compose/`) | $B_1$ survivable data plane $\to$ `b1_survivable` (`b1_survivable.dmc`); $B_2$ unified single-domain $\to$ `b2_unified` (`b2_unified.dmc`); $B_3$ inter-domain $\to$ `b3_interdomain` (`b3_interdomain.dmc`); no-corruption / no-flood / no-legacy-transit ablations $\to$ `ablation_no_corrupt` / `ablation_no_flood` / `ablation_no_legacy`; naive black-box stacking $\to$ `ren_over_ddc_naive`; hand-patched modular reference $\to$ `modular_union`; 57-switch ISP topology $\to$ `telstra57`. |
| **E6: $\partial\text{Box}$ / $\Omega\text{Box}$** (`experiments/omegabox/`, `results/omegabox/`) | 2-way $\partial\text{Box}$ ($\text{SpecFS}\times\text{DeltaBox}$, external Pi harness) $\to$ `delbox_2way` (`delbox.dmc`, `results/omegabox/delbox_2way/`); 3-way $\Omega\text{Box}$ ($\text{SpecFS}\times\text{DeltaBox}\times\text{Pi}$) $\to$ `collapsed_rust` (`omegabox.dmc`, `results/omegabox/collapsed_rust/`); weak-proxy isolation ablation $\to$ `ablation_no_isolation` (`results/omegabox/ablation_no_isolation/`). |
| **E7: InNetAllReduce** (`experiments/innet-allreduce/`, `results/innet_allreduce_rocs*/`) | contract $\to$ `innet_allreduce.dmc` (canonical IR SHA-256 `d8b422038231f533...`); E7-v1 (CPU-blind $\widehat{E}$) $\to$ `standard` (`e7_standard_opt`); lossless-fabric ablation $\to$ `lossless_only` (`e7_lossless_opt`); E7-v2 (CPU-aware $\widehat{E}'$) $\to$ `cpu_aware` (`e7_cpu_aware_opt`); E7-v3 (blank-slate HCA-aware $\widehat{E}''$) $\to$ `hca_aware` (`e7_hca_aware_opt`); E7-v3$'$ (warm-started HCA-aware $\widehat{E}''$) $\to$ `hca_aware_warm` (`e7_hca_aware_warm_opt`); E7-v3$''$ (15\,$\mu$s-RTT sensitivity check) $\to$ `hca_aware_15us` (`e7_hca_aware_15us_warm_opt`); initial passing snapshots $\to$ `e7_*_fp`; all 10 verbatim Rust snapshots live in `experiments/innet-allreduce/harness/synthesized/src/`; 5 baselines $\to$ `ring_dense_rdma`, `ring_dense_tcp`, `switchml_like`, `omnireduce_udp`, `omnireduce_rdma`. |

---

## 6. Verified `demarca` Canonical Contract Digests

All six `.dmc` contracts compile cleanly under `demarca v0.2.0` with the following deterministic canonical IR SHA-256 hashes (verified automatically by `scripts/verify_artifact.sh`):

| Domain | Contract File | Target Boundary | Canonical IR SHA-256 Prefix |
|---|---|---|---|
| E5 | `experiments/net-compose/spec/b1_survivable.dmc` | `SurvivableDataPlane` | `04662f5f` |
| E5 | `experiments/net-compose/spec/b2_unified.dmc` | `SelfStabilizingDomain` | `0d0419bb` |
| E5 | `experiments/net-compose/spec/b3_interdomain.dmc` | `ExtensibleInterDomain` | `236a26a6` |
| E6 | `experiments/omegabox/spec/delbox.dmc` | `DelBox` | `a2de0195` |
| E6 | `experiments/omegabox/spec/omegabox.dmc` | `OmegaBox` | `77ee7e56` |
| E7 | `experiments/innet-allreduce/spec/innet_allreduce.dmc` | `InNetAllReduce` | `d8b42203` |

---

## 7. License & Citation

This artifact is released under the **Apache License, Version 2.0** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)), matching the [`demarca`](https://github.com/demarca-lang/demarca) compiler.

```bibtex
@misc{canini2026demarceneartifact,
  author       = {Marco Canini},
  title        = {{demarcene-artifact}: Companion Artifacts for ``Abstraction Is Dead. Long Live Abstraction. Systems Design in the Demarcene''},
  howpublished = {Zenodo},
  year         = {2026},
  doi          = {10.5281/zenodo.25531212},
  url          = {https://github.com/sands-lab/demarcene-artifact}
}

@misc{canini2026demarca,
  author = {Marco Canini},
  title  = {{demarca}: Exterior Boundary Language Compiler (v0.2.0)},
  year   = {2026},
  url    = {https://github.com/demarca-lang/demarca}
}
```
