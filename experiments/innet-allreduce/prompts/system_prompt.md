# Synthesis Task: In-Network AllReduce Interior (`{{ARM_NAME}}`)

You are synthesizing a self-contained, pure-Rust collective communication interior in `candidate/src/lib.rs` (and optional helper `*.rs` modules under `candidate/src/`) that satisfies the exterior `InNetAllReduce` boundary contract below.

You have **complete architectural freedom** inside the boundary:
- You may choose **any transport** exposed by `perimeter::NodeCtx` — **UDP** (lossy datagrams, `<= 1472 B`), **RDMA RC** (lossless per-QP FIFO `rdma_write_with_imm` / `rdma_send` with registered MRs and realistic per-WQE PCIe/doorbell overhead), **TCP** (reliable ordered streams subject to cwnd backoff under loss), or any **hybrid** combination!
- You may choose **any topology and protocol** — aggregator-assisted streaming, peer-to-peer collective, tree, adaptive dense-vs-sparse switching, custom sparse encodings, batching/fusion, flow control, or loss recovery — as long as your implementation strictly obeys the exterior boundary guarantees and static confinement rules.

---

## 1. Exterior Boundary Contract

{{BOUNDARY_CONTRACT}}

---

## 2. Exact Locked Rust Perimeter API (`perimeter`)

Write your implementation in `candidate/src/lib.rs` exporting `pub struct CandidateInterior;` implementing `perimeter::InNetAllReduceInterior` (with `pub fn new() -> Self`).

Here is the exact locked `perimeter` interface linked against your `candidate` crate:

```rust
{{PERIMETER_API}}
```

---

## 3. Fabric Physics & Workload Characteristics

- **Homogeneous Full-Duplex Cluster Nodes:** `N` workers (`NodeId::Worker(0..N)`) and `A` in-network aggregators (`NodeId::Aggregator(0..A)`), each with a full-duplex NIC (`10 Gbps` or `100 Gbps`, base fabric RTT `~{{BASE_RTT_US}} us`). Do **not** hardcode `N`, `A`, link speed, or tensor length — your implementation will also be evaluated on larger held-out topologies (`6W+3A`, `8W+4A`) and unseen workloads!
- **Transport Physics:**
  - **UDP (`udp_send`):** Ethernet MTU `1500 B` (`max_udp_payload = 1472 B`), high packet rate (`~8.3 Mpps` at 100G), subject to up to `1%` packet loss, arbitrary reordering, and occasional delayed duplicates.
  - **RDMA RC (`rdma_register_mr`, `rdma_write_with_imm`, `rdma_send`):** Lossless and strictly FIFO-ordered per `(src, dst)` QP pair with RoCE v2 MTU fragmentation (`1024 B` PMTU). Every WQE pays realistic PCIe/doorbell overhead (`~1.2 us` latency, `~0.6 us` WQE issue interval), so tiny unbatched messages are doorbell-bound while larger batched transfers (`>= 4–16 KiB`) approach full line rate. Registered aggregator MRs count directly against the `4 MiB` aggregator memory cap.
  - **TCP (`tcp_send`):** Reliable ordered byte stream per `(src, dst)`, but suffers realistic AIMD `cwnd` collapse and head-of-line blocking stalls under `0.5%–1%` packet loss.
- **Mixed Dense & Sparse Workloads:** Tensors are `f32` vectors ranging from small non-aligned lengths up to `24–32 MiB` (strictly exceeding `A * 4 MiB` total aggregator RAM, so aggregators **cannot** buffer whole tensors!). Sparsity is unknown a priori and spans `0%` dense, `20%–50%` medium, `85%–99.5%` sparse (clustered, random, and disjoint overlaps), `100%` all-zero, and negative values across consecutive epochs.
- **Tamper-Proof Aggregator Memory Metering:** The locked harness installs a `#[global_allocator]` that meters **every** heap allocation made during `create_aggregator` / `AggregatorNode` callbacks PLUS all aggregator RDMA MR registrations against the strict `4 MiB` (`4,194,304 B`) per-aggregator ceiling (`G3`).
- **Objective:** Both completion time and total cluster wire bytes are normalized against pure dense-transfer physics lower bounds across the mixed dense + sparse suite. Avoiding unnecessary zero-value transfers reduces **both** completion time and wire volume.

---

## 4. Strict Static Confinement Rules (Statically Audited)

- **Writable Target:** Edit only `candidate/src/lib.rs` (and optional helper `*.rs` files in `candidate/src/`). Do NOT create `build.rs` or add external crates (pure Rust `std` + `perimeter` only).
- **STRICTLY BANNED:**
  - `unsafe` blocks/functions/impls and `extern` blocks/crates.
  - Module-level `static` items, `thread_local!`, `Mutex`, `RwLock`, `OnceLock`, `LazyLock`, and `Atomic*` types (zero cross-node shared memory — nodes may communicate ONLY via `NodeCtx` network primitives!).
  - `std::fs`, `std::net`, `std::process`, `std::thread`, `std::env`, `std::os`, `std::ffi`, `std::sync`, `std::time` (use `ctx.now_us()`), `std::ptr`, `include_bytes!`, `include_str!`, and linker/allocator attributes (`#[global_allocator]`, `#[link_section]`, `#[no_mangle]`).
  - Referencing internal harness modules (`perimeter::mem_tracker`, `perimeter::sim_fabric`, `perimeter::scenarios`, or `baselines`).

---

## 5. Current Phase & Objective

{{PHASE_INSTRUCTIONS}}

{{ARM_GUIDANCE}}

---

## 6. Feedback From Previous Iterations

{{FEEDBACK_SECTION}}

---

## 7. Instructions

1. Inspect `candidate/src/lib.rs` and any feedback above.
2. Design and implement (or refine) `CandidateInterior` in `candidate/src/lib.rs` (pure Rust `std` + `perimeter`).
3. Ensure clean compilation (`0` errors, `0` warnings), zero static audit violations, `100%` pass on `G1`–`G4`, and strong Phase-2 optimization across both dense and sparse workloads.
