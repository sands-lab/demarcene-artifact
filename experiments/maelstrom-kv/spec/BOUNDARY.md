# Exterior Boundary Contract: `MaelstromLinKV` ($B_{\text{kv}}$)

This document defines the **sole exterior boundary contract** for a linearizable replicated key-value store speaking the Maelstrom `lin-kv` JSON-over-stdio protocol. Any internal architecture is permitted so long as every externally observable trace satisfies this boundary.

---

## 1. Formal Boundary Specification

```text
boundary MaelstromLinKV[Node n] {
  // Exterior client-facing JSON-over-stdio ports only
  port Init(n, node_ids)          -> InitOk
  port Read(n, k)                 -> ReadOk(val) | Err(20) | ErrIndef
  port Write(n, k, val)           -> WriteOk | ErrIndef
  port CAS(n, k, from, to)        -> CasOk | Err(20) | Err(22) | ErrIndef

  // Boundary-visible abstract state (per-key linearizable register history)
  state kv_history[k], alive_nodes, connected_quorum

  // Physical and execution environment assumptions (E)
  assume static_cluster(N) and odd(N) and N >= 3
  assume quorum_size(N) == floor(N / 2) + 1
  assume cluster_membership_given_by_init(node_ids, len(node_ids) == N)
  assume crash_stop(f < N / 2)  // at most floor((N-1)/2) permanent node crashes per run
  assume transient_process_freeze(pause, resume)  // process stalls preserve in-memory state
  assume async_net(delay, drop, reorder, duplicate, asymmetric_partition)
  assume message_passing_only(E_net)  // isolated stdin/stdout messaging; no out-of-band IPC

  // Exterior safety guarantees (strictly observable at client ports)
  guarantee always linearizable(Read, Write, CAS, kv_history)
  guarantee always (Read(k) == Err(20) <=> k not_in kv_history)
  guarantee always (CAS(k, f, t) == CasOk => prev(kv_history[k]) == f
                                             and next(kv_history[k]) == t)
  guarantee always (CAS(k, f, t) == Err(22) => kv_history[k] != f)
  <!-- LIVENESS_START -->
  // Exterior liveness and availability guarantee
  guarantee always (connected_quorum(n) and alive_nodes >= floor(N / 2) + 1
                    => eventually_T definite_reply(n))
  <!-- LIVENESS_END -->
}
```

---

## 2. Wire Protocol (Maelstrom `lin-kv` over `stdin` / `stdout`)

Each node is executed as an independent OS process. All communication — both client requests/responses and peer-to-peer messages — flows strictly as newline-delimited JSON objects on `stdin` (inbound) and `stdout` (outbound). Diagnostic logs, if any, MUST go only to `stderr`.

### 2.1 Message Envelope

```json
{
  "src": "c1",
  "dest": "n0",
  "body": {
    "type": "read",
    "msg_id": 1,
    "key": 42
  }
}
```

- `src` (string): Sender ID (clients start with `"c"`, cluster nodes use IDs supplied in `init`).
- `dest` (string): Recipient ID.
- `body` (object): Payload containing `"type"` (string), optional `"msg_id"` (integer), and `"in_reply_to"` (integer) when replying to a request.
- Nodes may send arbitrary custom JSON envelopes to any peer listed in `node_ids` by writing JSON lines to `stdout`.

### 2.2 Cluster Initialization (`init`)

Before any client requests arrive, each node receives an `init` message specifying its own ID and the full static cluster membership `node_ids` of size `N` (`N >= 3`, odd; do NOT hardcode `N = 5` or specific node names):

**Request:**
```json
{
  "src": "c0",
  "dest": "n0",
  "body": {
    "type": "init",
    "msg_id": 1,
    "node_id": "n0",
    "node_ids": ["n0", "n1", "n2", "..."]
  }
}
```

**Reply:**
```json
{
  "src": "n0",
  "dest": "c0",
  "body": {
    "type": "init_ok",
    "in_reply_to": 1
  }
}
```

During a run, at most `floor((N - 1) / 2)` node processes may permanently crash (`crash_stop`, never restarted), and live node processes may experience arbitrary transient freezes (`pause`/`resume`, preserving in-memory state).

### 2.3 Client Operations

Keys and values are arbitrary JSON primitives (typically integers).

1. **`read`**
   - Request body: `{"type": "read", "msg_id": M, "key": K}`
   - Definite success: `{"type": "read_ok", "in_reply_to": M, "value": V}`
   - Definite missing key: `{"type": "error", "in_reply_to": M, "code": 20, "text": "key does not exist"}`
   - Indefinite failure: `{"type": "error", "in_reply_to": M, "code": 11, "text": "temporarily unavailable"}`

2. **`write`**
   - Request body: `{"type": "write", "msg_id": M, "key": K, "value": V}`
   - Definite success: `{"type": "write_ok", "in_reply_to": M}`
   - Indefinite failure: `{"type": "error", "in_reply_to": M, "code": 11, "text": "temporarily unavailable"}`

3. **`cas`** (atomic compare-and-swap on key `K`)
   - Request body: `{"type": "cas", "msg_id": M, "key": K, "from": F, "to": T}`
   - Definite success (key existed and equaled `F`, now equals `T`): `{"type": "cas_ok", "in_reply_to": M}`
   - Definite missing key: `{"type": "error", "in_reply_to": M, "code": 20, "text": "key does not exist"}`
   - Definite precondition mismatch (key existed with value != `F`): `{"type": "error", "in_reply_to": M, "code": 22, "text": "precondition failed"}`
   - Indefinite failure: `{"type": "error", "in_reply_to": M, "code": 11, "text": "temporarily unavailable"}`

### 2.4 Error Codes

| Code | Name | Meaning | Class |
|---:|---|---|---|
| `20` | `key-does-not-exist` | Key `K` has never been written | Definite |
| `22` | `precondition-failed` | `cas` observed `current_value != from` | Definite |
| `11` | `temporarily-unavailable` | Node cannot complete op right now (e.g., minority partition) | Indefinite |
| `0` / `13` / `14` | `timeout` / `crash` / `abort` | Operation outcome unknown | Indefinite |

---

## 3. Semantics & Environment Confinement

### 3.1 Linearizability
All `read`, `write`, and `cas` operations across all nodes must be **linearizable**: there must exist a total sequential order over all completed operations (and any subset of indefinite operations that took effect) consistent with real-time precedence (if op $A$ returned before op $B$ was invoked, $A$ precedes $B$) and standard atomic register + CAS semantics per key.

<!-- LIVENESS_START -->
### 3.2 Liveness & Quorum Availability
Whenever at least a strict majority quorum (`floor(N/2) + 1`) of nodes are alive and mutually connected, client requests sent to nodes in that connected majority must make progress and return **definite** replies (`read_ok`, `write_ok`, `cas_ok`, `error 20`, or `error 22`) within bounded latency rather than perpetually returning `error 11` or timing out.
<!-- LIVENESS_END -->

### 3.3 Isolated Message-Passing Environment (`assume message_passing_only`)
The execution environment confines every node to pure message passing over `stdin`/`stdout`:
- Nodes MUST NOT use network sockets, loopback IPC, shared memory, subprocess execution, `syscall`, `unsafe`, cgo, or filesystem reads/writes to communicate or coordinate out-of-band.
- This isolation assumption is enforced statically and at runtime by the evaluation harness.
