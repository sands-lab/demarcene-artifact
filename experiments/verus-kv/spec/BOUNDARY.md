# Exterior Boundary Contract $B_{\text{kv}}$: Crash-Safe Persistent Flat Key-Value Store

## 1. Scope & Exterior-Only Contract

This document defines the exterior boundary contract $B_{\text{kv}}$ for a crash-consistent, corruption-detecting, single-threaded persistent key-value store operating over a byte-addressable persistent memory region (`PmRegion` / `PersistentMemoryRegion`).

Only externally observable API calls, abstract state transitions, storage-physics assumptions ($E$), and safety/durability/integrity guarantees ($B$) are specified. The internal on-region byte layout, indexing structures, buffering, and recovery mechanisms are completely unconstrained as long as every execution trace satisfies:

$$\mathrm{Traces}_{B_{\text{kv}}}(I \parallel E) \subseteq \mathrm{Allowed}(B_{\text{kv}})$$

---

## 2. Abstract Boundary Specification

```text
boundary CrashSafeFlatKV[K, V] {
  // Exterior ports: lifecycle, reads, atomic single-op CRUD, tentative multi-op transactions, storage I/O
  port setup(pm, params)                     -> Result<(), KvError>,
       start(pm, kvstore_id)                 -> Result<Self, KvError>,
       read_item(key)                        -> Result<V, KvError>,
       create_item(key, val)                 -> Result<(), KvError>,
       update_item(key, val)                 -> Result<(), KvError>,
       delete_item(key)                      -> Result<(), KvError>,
       tentatively_create(key, val)          -> Result<(), KvError>,
       tentatively_update(key, val)          -> Result<(), KvError>,
       commit()                              -> Result<(), KvError>,
       abort()                               -> Result<(), KvError>,
       pm_write(offset, bytes),
       pm_flush(),
       pm_read(offset, len)                  -> Result<Bytes, KvError>

  // Boundary-visible abstract state
  state kvstore_id   : u128,
        max_keys     : usize,
        durable_map  : Map<K, V>,
        tentative_map: Map<K, V>,
        pm_read_img  : Seq<u8>,
        pm_durable   : Seq<u8>

  // Storage & fault environment assumptions (E)
  assume pod_fixed_size(K, V)
  assume pm_len_sufficient(pm.len(), params)
  assume write_effect:
           pm_write(off, bs) updates pm_read_img[off..off+|bs|] = bs;
           pm_durable is unchanged until flush or partial persistence
  assume crash_anytime:
           on crash, surviving bytes pm_crash are in
           aligned_subset_flushes(pm_durable, pm_read_img)
           (any 8-byte-aligned / 64-byte cacheline subset of unflushed writes
            may independently persist, be dropped, or persist out of order)
  assume flush_barrier:
           pm_flush() establishes pm_durable' == pm_read_img
  assume media_corruption_bound:
           bit flips on stored media satisfy hamming_distance <= MaxBitFlips
           within any independently checksummed unit

  // Exterior functional, transactional, crash-consistency, and integrity guarantees (B)
  guarantee always (setup(pm, params) == Ok(()) =>
                      durable_map' == empty_map and tentative_map' == empty_map and
                      recover(pm_durable', params.kvstore_id) == Some(empty_map))

  guarantee always (start(pm, id) == Ok(store) =>
                      id == kvstore_id and
                      store.durable_map == store.tentative_map == recover_map(pm_durable, id))

  guarantee always (start(pm, wrong_id) => Err(KvError::WrongKvStoreId) or Err(KvError::CrcMismatch))

  guarantee always (read_item(k) == Ok(v)  <=> tentative_map.contains(k) and tentative_map[k] == v)
  guarantee always (read_item(k) == Err(KvError::KeyNotFound) <=> !tentative_map.contains(k))

  // Atomic single-operation mutations (durable upon Ok(()))
  guarantee always (create_item(k, v) == Ok(()) =>
                      !old(tentative_map).contains(k) and
                      tentative_map' == old(tentative_map).insert(k, v) and
                      durable_map'   == tentative_map' and
                      recover(pm_durable', kvstore_id) == Some(durable_map'))

  guarantee always (update_item(k, v) == Ok(()) =>
                      old(tentative_map).contains(k) and
                      tentative_map' == old(tentative_map).insert(k, v) and
                      durable_map'   == tentative_map' and
                      recover(pm_durable', kvstore_id) == Some(durable_map'))

  guarantee always (delete_item(k) == Ok(()) =>
                      old(tentative_map).contains(k) and
                      tentative_map' == old(tentative_map).remove(k) and
                      durable_map'   == tentative_map' and
                      recover(pm_durable', kvstore_id) == Some(durable_map'))

  // Multi-operation tentative transactions
  guarantee always (tentatively_create(k, v) == Ok(()) =>
                      !old(tentative_map).contains(k) and
                      tentative_map' == old(tentative_map).insert(k, v) and
                      durable_map'   == old(durable_map))

  guarantee always (tentatively_update(k, v) == Ok(()) =>
                      old(tentative_map).contains(k) and
                      tentative_map' == old(tentative_map).insert(k, v) and
                      durable_map'   == old(durable_map))

  guarantee always (commit() == Ok(()) =>
                      durable_map' == old(tentative_map) and
                      tentative_map' == old(tentative_map) and
                      recover(pm_durable', kvstore_id) == Some(durable_map'))

  guarantee always (abort() == Ok(()) =>
                      tentative_map' == old(durable_map) and
                      durable_map'   == old(durable_map))

  // Crash-atomicity & durability linearizability
  guarantee always (crash_during(non_committing_op) =>
                      start(pm_crash, kvstore_id) recovers old(durable_map)
                      or returns Err(KvError::CrcMismatch))

  guarantee always (crash_during(commit() | create_item() | update_item() | delete_item()) =>
                      start(pm_crash, kvstore_id) recovers old(durable_map)
                      or recovers intended_post_op_map
                      or returns Err(KvError::CrcMismatch))

  guarantee always (crash_during(start()) =>
                      subsequent start(pm_crash2, kvstore_id) still recovers the same valid state
                      or returns Err(KvError::CrcMismatch))

  // Corruption detection
  guarantee always (corrupted_media_read =>
                      returns Err(KvError::CrcMismatch) and never returns silent_corrupted_value)
}
```

---

## 3. Exterior 9-Method Flat-KV API Surface

All implementations MUST be generic over the injected persistent memory region (`PM: PmRegion`) and MUST store all persistent state exclusively through `PM`. Side-channel files, environment variables, global mutable state, or network I/O are strictly forbidden.

| # | Method | Semantics & Error Conditions |
|---|---|---|
| 1 | `setup(pm: &mut PM, params: &SetupParams) -> Result<(), KvError>` | Formats `pm` as an empty KV store with identifier `params.kvstore_id` and capacity `params.max_keys`. Must flush before returning `Ok(())`. Returns `Err(KvError::RegionTooSmall)` if `pm.len()` is insufficient. |
| 2 | `start(pm: PM, kvstore_id: u128) -> Result<Self, KvError>` | Recovers durable committed state from `pm` after clean shutdown or arbitrary crash. Verifies integrity checksums and `kvstore_id`. Returns `Err(KvError::WrongKvStoreId)` on ID mismatch, `Err(KvError::CrcMismatch)` on detected corruption. |
| 3 | `read_item(&self, key: &K) -> Result<V, KvError>` | Reads current value for `key` reflecting all uncommitted tentative mutations in the active transaction plus committed state. Returns `Err(KvError::KeyNotFound)` if absent, `Err(KvError::CrcMismatch)` if stored data fails integrity validation. |
| 4 | `create_item(&mut self, key: K, val: V) -> Result<(), KvError>` | Atomically inserts a new `(key, val)` pair and commits durably (including any pending tentative state, or committing atomically). Returns `Err(KvError::KeyAlreadyExists)` if `key` already exists, `Err(KvError::OutOfSpace)` if at `max_keys` capacity. |
| 5 | `update_item(&mut self, key: K, val: V) -> Result<(), KvError>` | Atomically updates an existing `key` to `val` and commits durably. Returns `Err(KvError::KeyNotFound)` if `key` does not exist. |
| 6 | `delete_item(&mut self, key: &K) -> Result<(), KvError>` | Atomically deletes an existing `key` and commits durably. Returns `Err(KvError::KeyNotFound)` if `key` does not exist. |
| 7 | `tentatively_create(&mut self, key: K, val: V) -> Result<(), KvError>` | Stages insertion of `(key, val)` in `tentative_map` without making it durable. Returns `Err(KvError::KeyAlreadyExists)` or `Err(KvError::OutOfSpace)`. On crash prior to `commit()`, this mutation MUST NOT survive recovery. |
| 8 | `tentatively_update(&mut self, key: K, val: V) -> Result<(), KvError>` | Stages update of existing `key` to `val` in `tentative_map` without making it durable. Returns `Err(KvError::KeyNotFound)` if absent. On crash prior to `commit()`, this mutation MUST NOT survive recovery. |
| 9 | `commit(&mut self) -> Result<(), KvError>` / `abort(&mut self) -> Result<(), KvError>` | `commit()` atomically and durably promotes `tentative_map` to `durable_map` with strict write-then-flush ordering. `abort()` discards all uncommitted tentative changes, restoring `tentative_map = durable_map`. |

*Note on `create_item` / `update_item` / `delete_item` vs. tentative operations:* If no tentative edits are pending, `create_item`/`update_item`/`delete_item` execute an atomic single-key durable transition. If tentative edits are already staged, `create_item`/`update_item`/`delete_item` either stage-and-commit atomically with the pending transaction or reject if preconditions fail without mutating `durable_map`.

---

## 4. Memory-Ordering, Flush Discipline & Corruption-Detection Rules

1. **No Implicit Atomicity Across Multiple Writes:** A crash can occur between any two `pm.write(...)` calls and even mid-buffer on any 8-byte-aligned word or 64-byte cacheline boundary that has not yet been flushed via `pm.flush()`.
2. **Strict Barrier Discipline:** Any metadata pointer, generation counter, or commit marker that makes new state visible to `start()` MUST NOT be written until all referenced payload bytes and their integrity checksums have been written AND persisted with `pm.flush()`. A second `pm.flush()` MUST follow the commit marker write before returning `Ok(())`.
3. **Never Overwrite the Only Valid Copy In-Place:** Mutating live committed bytes in place before a new consistent version is safely flushed violates crash atomicity if a crash drops half of the modified cachelines.
4. **End-to-End Checksum Coverage:** Every persistent header, metadata block, and live key-value payload read during `start()` or `read_item()` MUST be covered by a strong checksum (e.g., CRC64 or CRC32C) validated before trusting any decoded field. Any checksum mismatch MUST surface as `Err(KvError::CrcMismatch)` rather than panicking or returning corrupted data.
5. **Idempotent Recovery:** Calling `start()` on a valid post-crash image, even if a second crash occurs midway through `start()`, MUST preserve crash-atomicity and recover the same committed logical map.

---

## 5. Types & Error Enum

- **Default benchmark key/value types:** Fixed-size plain-old-data byte arrays (`Key = [u8; 16]`, `Val = [u8; 64]`) or generic `Copy + Eq + Hash` POD structs serializable to fixed-length byte slices.
- **`SetupParams`:**
  - `kvstore_id: u128` — Unique store instance identifier validated on `start()`.
  - `max_keys: usize` — Maximum number of live keys the store must support.
- **`KvError`:**
  - `KeyNotFound`
  - `KeyAlreadyExists`
  - `OutOfSpace`
  - `RegionTooSmall`
  - `WrongKvStoreId`
  - `CrcMismatch`
  - `IoError`
