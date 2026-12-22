# Apples-to-Apples Alignment with `delta-box-ae` (Patched-Kernel DeltaFS)

Experiment E6 (`OmegaBox`) is explicitly designed as a **strict exterior superset** of both:

1. **`deltabox-lite`** (userspace FUSE/CB-CoW linear sandbox with `diff.list`, `changes.commit`, `changes.abort`, `project-conflict` detection) — driven directly head-to-head via `baseline/deltabox_wrapper.py` in both `--mode abort-replay` and `--mode session-per-branch`, and
2. **`delta-box-ae`** (paper artifact with patched-kernel `DeltaFS` + CRIU `DeltaCR` for FS-MCTS replay in Firecracker/KVM VMs) — aligned verbatim at the schedule JSONL boundary.

## Shared Schedule JSONL Schema

`oracles/workloads.py` implements bidirectional compatibility with `delta-box-ae/replay/tree_to_schedule.py`:

- **Input (real Table 2 / Fig. 8 schedules -> OmegaBox):**
  `load_deltabox_ae_schedule(jsonl_path)` + `translate_deltabox_ae_events(events)` ingests exact `tree_to_schedule.py` JSONL records:
  - `{"type": "ckpt", "iter": int, "ckpt_id": str, "strategy": "standard"|"lightweight", "worker_ops": [...]}`
    -> executes `worker_ops` (`view_file` -> `tool.read`, `replace` -> `tool.edit`, `write_file` -> `tool.write`, `append_file` -> `tool.append`, `run_tests` -> `tool.bash`, `grep`/`find_symbol` -> `tool.bash`) followed by `checkpoint.create({"name": ckpt_id, "ckpt_id": ckpt_id})`.
  - `{"type": "restore", "iter": int, "restore_to_ckpt_id": str}`
    -> `checkpoint.restore({"ckpt_id": restore_to_ckpt_id})`.

- **Output (synthetic E6 B2/B3 schedules -> `delta-box-ae` VM runner):**
  `export_mcts_as_deltabox_ae_jsonl(steps, out_path)` emits a `tree_to_schedule.py`-formatted `.jsonl` schedule that can be passed directly to `delta-box-ae/replay/run_instance.py --schedule <file>.jsonl` inside a KVM host with the patched `DeltaFS` guest kernel (`vmlinux`) and `base.xfs`/`data-*.xfs` images.

## Comparing `OmegaBox` vs. `delta-box-ae` vs. `deltabox-lite`

| Dimension | `delta-box-ae` (DeltaFS + DeltaCR) | `deltabox-lite` (`cbcow-private`) | `OmegaBox` (E6 Collapsed Rust) |
|---|---|---|---|
| **Kernel requirement** | Patched OverlayFS kernel + KVM/Firecracker + CRIU | Stock Linux FUSE + Landlock | Stock Linux FUSE + Landlock (zero kernel patches, zero CRIU) |
| **Native MCTS tree DAG** | Yes (`checkpoint`/`restore` over patched kernel + VM CRIU) | No (linear chain only -> requires `abort-replay` or `session-per-branch`) | Yes (native in-memory CoW DAG + branches) |
| **Diff / Commit / Abort** | No (guest VM testbed only) | Yes (`diff.list`, `changes.commit`, `changes.abort`, `project-conflict`) | Yes (exact superset) |
| **4-Tool Coding Harness** | Separate guest `agent.py` over vsock/SSH | Separate Pi/DSH plugin over stdio | Collapsed in one Rust binary (`tool.{read,write,edit,bash}`) |
| **Shared Evaluation Boundary** | Same `.jsonl` MCTS schedules (`B2`, `B3`, real Table 2 traces) | Same OmegaBox JSON-RPC 2.0 protocol (`B1`–`B4`) | Same JSON-RPC 2.0 + `.jsonl` schedules + POSIX-over-FUSE oracle |
