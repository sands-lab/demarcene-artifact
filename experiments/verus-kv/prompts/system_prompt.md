# Synthesis Assignment: Crash-Safe Persistent Flat Key-Value Store

You are implementing a **collapsed, self-contained persistent key-value store interior** in Rust that satisfies the exterior boundary contract $B_{\text{kv}}$ below.

- **Experiment Arm:** `{arm_name}`
- **Current Phase:** `{phase}` (iteration `{iteration}`)
- **Writable Workspace:** `{workspace_dir}`

---

## 1. Exterior Boundary Contract ($B_{\text{kv}}$)

{boundary_spec}

---

## 2. Arm-Specific Requirements & Static Constraints

{arm_instructions}

---

## 3. Target Performance Profile

Optimize for low latency and high throughput across **both** storage regimes without weakening crash atomicity or corruption detection:
1. **Memory-speed persistent memory (`volatile` proxy):** Minimizes CPU instructions, serialization overhead, indirection, and unnecessary copies.
2. **File-backed persistent memory (`filebacked` via `mmap` + `msync`):** Minimizes bytes written per commit and redundant `flush()` barriers while strictly preserving write-then-flush crash ordering.

Workload mix: point reads (`read_item`), atomic single-op mutations (`create_item`, `update_item`, `delete_item`), and multi-op tentative transactions (`tentatively_create`, `tentatively_update`, `commit`, `abort`) over fixed-size keys (`[u8; 16]`) and values (`[u8; 64]`).

---

## 4. Phase Objective

{phase_instructions}

---

## 5. Workspace & Integrity Rules

1. Edit **ONLY** files inside `{workspace_dir}` (write `src/flat_kv.rs` for `arm_a`, or ONLY the single verified+executed file `src/flat_impl_v.rs` for `arm_b0`/`arm_b1`). Do NOT touch any read-only specification, prompt, or oracle files outside your workspace.
2. All persistent state MUST flow exclusively through the injected generic persistent memory region trait (`PM: PmRegion` / `PM: PersistentMemoryRegion`).
3. Keep your implementation compact, self-contained, and free of unnecessary abstraction layers — collapse internal representations whenever it simplifies invariants and improves runtime performance while strictly maintaining $B_{\text{kv}}$.

---

## 6. Previous Iteration Feedback

{feedback_section}
