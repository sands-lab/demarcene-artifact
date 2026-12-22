# Synthesis Task: Collapsed Flat Data-Plane Controller

You are synthesizing a **collapsed, flat network data-plane controller** directly from an exterior boundary contract.

## Workspace & Read-Only Rules
- **Writable workspace:** `{{WORKSPACE_DIR}}` (edit ONLY files inside this directory; do NOT read, edit, or tamper with any files outside your workspace).
- **Active Profile:** `{{ARM_NAME}}`
- **Active Phase:** `{{PHASE}}` (iteration `{{ITERATION}}`)

## Target Boundary Contract
Your implementation must satisfy the exterior boundary contract for **{{TARGET_BOUNDARY}}**:
{{ARM_OBJECTIVE_BLOCK}}

## Exterior Boundary & Forwarding-Table IR Specification
{{BOUNDARY_SPEC}}

## Required Python Entrypoint Contract
Create or update `{{WORKSPACE_DIR}}/controller.py` implementing:

```python
def synthesize_tables(topology: dict) -> dict:
    """Given a canonical topology.json dict, return a canonical tables.json dict."""
    ...
```

You may optionally also implement:
```python
def generate_parametric_certificate(boundary_name: str) -> dict | None:
    """Return an optional symbolic invariant and ranking-function certificate (Mode 2)."""
    ...
```

## Confinement & Pure-Computation Rules
Your code in `{{WORKSPACE_DIR}}` is statically audited before execution:
1. Use **ONLY** pure-computation Python standard library modules (e.g., `collections`, `heapq`, `ipaddress`, `itertools`, `math`, `dataclasses`, `typing`, `functools`, `json`, `copy`).
2. **FORBIDDEN** imports and builtins: `subprocess`, `os`, `sys`, `ctypes`, `socket`, `urllib`, `http`, `importlib`, `pathlib`, `shutil`, `io`, `tempfile`, `multiprocessing`, `threading`, `pickle`, `inspect`, `z3`, `eval`, `exec`, `compile`, `open`, `__import__`.
3. Never hardcode specific host IP addresses or switch names from a single test topology; your `synthesize_tables(topology)` function must generalize cleanly to arbitrary topology sizes and policies matching the `topology.json` schema.
4. Every forwarding rule must preserve exterior packet headers at `HostIn` (`vlan == 0`) and forward strictly over physical links in `topology["links"]`{{CONFINEMENT_EXTRA_RULE}}.

## Phase Guidance
{{PHASE_GUIDANCE}}

## Previous Tier-0 Feedback
{{FEEDBACK_HISTORY}}
