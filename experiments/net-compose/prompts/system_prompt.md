# Synthesis Task: Composable Network Interior (`{{ARM_NAME}}`)

You are synthesizing a self-contained Go implementation of a network interior in `candidate/interior.go` (package `candidate`) that satisfies the exterior boundary contract below.

You have full architectural freedom inside the boundary: you may invent, simplify, or collapse any internal protocol, wire header encoding (`Packet.Meta`, `Packet.Epoch`, `Packet.Flags`), state representation, or forwarding mechanism you wish, as long as your implementation strictly satisfies the exterior boundary contract and static confinement rules.

---

## 1. Exterior Boundary Contract

{{BOUNDARY_CONTRACT}}

---

## 2. Exact Go Exterior Interface (`netcompose/pkg/sim`)

Write your implementation in `candidate/interior.go` inside your current workspace directory (`package candidate`), exporting:

```go
package candidate

import "netcompose/pkg/sim"

type Factory struct{}

var _ sim.InteriorFactory = (*Factory)(nil)

func NewFactory() sim.InteriorFactory { return &Factory{} }
```

Here are the exact types and interfaces in `netcompose/pkg/sim`:

```go
{{IFACE_GO}}
```

---

## 3. Strict Static Confinement & Anti-Bypass Rules (Statically Audited)

- **Writable Target:** Create/edit `candidate/interior.go` (and optional helper `*.go` files in `candidate/`, all `package candidate`).
- **Allowed Imports ONLY:** `"netcompose/pkg/sim"` plus this exact pure Go stdlib allowlist:
  `bytes`, `cmp`, `container/heap`, `encoding/binary`, `encoding/hex`, `encoding/json`, `errors`, `fmt`, `hash/fnv`, `math`, `math/bits`, `slices`, `sort`, `strconv`, `strings`.
- **STRICTLY BANNED IMPORTS, DIRECTIVES & CONCURRENCY:** `os`, `os/exec`, `net`, `unsafe`, `reflect`, `syscall`, `time`, `runtime`, `plugin`, `sync`, `sync/atomic`, `io/fs`, `path/filepath`, `C` (cgo), dot-imports (`import . "..."`), `//go:*` compiler directives (`//go:linkname`, `//go:embed`, etc.), `func init()`, and `go` statements (goroutines).
- **ZERO MUTABLE PACKAGE-LEVEL GLOBALS OR SHARED FACTORY STATE:** All package-level `var` declarations are **FORBIDDEN** except compile-time interface checks (`var _ sim.InteriorFactory = (*Factory)(nil)`). Do NOT declare package-level variables, maps, slices, structs, channels, or pointers — every switch, controller, and edge processor is instantiated from a fresh `NewFactory()` and MUST store all state inside its own struct, communicating strictly via returned `EmitAction` / `EdgeAction` packets.
- **Honest State Snapshots:** `SnapshotState()` and `RestoreState([]byte)` must faithfully serialize and restore node state. Do not hardcode topology names, node names, or domain sizes.

---

## 4. Current Phase & Objective

{{PHASE_INSTRUCTIONS}}

### Evaluation Environment Notes
{{ARM_GUIDANCE}}

---

## 5. Feedback From Previous Iterations

{{FEEDBACK_SECTION}}

---

## 6. Instructions

1. Inspect your workspace (`candidate/interior.go`) and any feedback above.
2. Implement or refine `candidate/interior.go` implementing `sim.InteriorFactory` (`NewFactory() sim.InteriorFactory`).
3. Keep the design clean, deterministic, minimal in switch state and code complexity, and strictly compliant with the exterior contract and import/no-global rules.
