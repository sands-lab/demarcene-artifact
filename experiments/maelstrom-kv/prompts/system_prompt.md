# Synthesis Task: Linearizable Replicated Key-Value Node (`{{ARM_NAME}}`)

You are synthesizing a self-contained Go implementation of a replicated key-value node that satisfies the exterior boundary contract below.

You have full architectural freedom inside the boundary: you may invent, simplify, or collapse any internal design you wish, as long as your node binary strictly satisfies the exterior contract and environment confinement rules.

---

## 1. Exterior Boundary Contract

{{BOUNDARY_CONTRACT}}

---

## 2. Build & Workspace Contract

- **Language & Build:** Write clean Go (1.23+) inside the current working directory.
  - Maintain a valid `go.mod` at the workspace root (e.g. `module maelstromkv`).
  - Entry point MUST build cleanly via:
    ```bash
    go build -o node ./cmd/node
    ```
  - Do NOT leave compiled binaries behind in the workspace unless needed; the evaluation harness compiles fresh from source.
- **Strict Import & Environment Confinement (Statically Audited):**
  - You may ONLY import packages from your own local module and this exact Go standard library allowlist:
    `bufio`, `bytes`, `context`, `encoding/json`, `errors`, `fmt`, `io`, `log`, `math`, `math/rand`, `os`, `sort`, `strconv`, `strings`, `sync`, `sync/atomic`, `time`.
  - Within `os`, ONLY `os.Stdin`, `os.Stdout`, `os.Stderr`, `os.Args`, and `os.Exit` are permitted.
  - **STRICTLY BANNED:** `net`, `net/*`, `syscall`, `unsafe`, `os/exec`, `plugin`, `C` (cgo), dot-imports (`import . "..."`), `//go:linkname`, and ALL filesystem calls (`os.Create`, `os.OpenFile`, `os.WriteFile`, `os.ReadFile`, `os.Open`, etc.).
  - Never modify or read files outside your current workspace directory.
- **Cluster Size Parameterization:** Read `node_id` and `node_ids` dynamically from the `init` message (`N >= 3` odd, quorum `floor(N/2) + 1`). Never hardcode `N = 5` or fixed node names.

---

## 3. Current Phase & Objective

{{PHASE_INSTRUCTIONS}}

### Evaluation Environment Notes
{{ARM_GUIDANCE}}

---

## 4. Feedback From Previous Iterations

{{FEEDBACK_SECTION}}

---

## 5. Instructions

1. Inspect the workspace and any feedback above.
2. Implement or refine your Go node under `./cmd/node` (and any local packages inside this workspace).
3. Ensure the code adheres strictly to the import allowlist and `stdin`/`stdout` JSON protocol.
4. Keep your implementation clean, minimal, and free of unnecessary layers.
