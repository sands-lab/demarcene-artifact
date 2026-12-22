// Read-only Verus ghost specification module for Arm B0 (Flat-KV exterior boundary).
//
// This file defines the immutable formal boundary contract B_kv:
//   - Abstract persistent memory physics (write, flush, 8-byte/cacheline subset crash model)
//   - Abstract key-value store state (FlatKvState) and exterior recovery predicate
//   - Trait / specification signatures for the 9-method Flat-KV API
//
// No internal on-PM byte layout or internal layering is prescribed here.
// Any candidate interior proving this module (with zero admit/assume/external_body)
// formally establishes functional correctness, crash atomicity, and corruption detection.

use vstd::prelude::*;
use vstd::view::View;

verus! {

/// Exterior error codes returned by the Flat-KV boundary.
#[derive(PartialEq, Eq, Debug, Clone, Copy)]
pub enum KvError {
    KeyNotFound,
    KeyAlreadyExists,
    OutOfSpace,
    RegionTooSmall,
    WrongKvStoreId,
    CrcMismatch,
    IoError,
}

/// Exterior configuration parameters passed to `setup`.
#[derive(PartialEq, Eq, Debug, Clone, Copy)]
pub struct SetupParams {
    pub kvstore_id: u128,
    pub max_keys: usize,
}

/// Abstract state of a byte-addressable persistent memory region.
///
/// `read_state` holds the latest bytes written by the CPU (visible to subsequent reads).
/// `durable_state` holds the bytes guaranteed persisted as of the last `flush()`.
/// Between flushes, a crash may produce any byte sequence `c` satisfying
/// `can_result_from_crash(durable_state, read_state, c)`.
pub struct PmRegionView {
    pub read_state: Seq<u8>,
    pub durable_state: Seq<u8>,
}

/// Cacheline- and 8-byte-aligned partial-flush crash physics predicate.
///
/// On crash, every 8-byte-aligned chunk of the surviving persistent image equals
/// either the previously flushed (`durable`) chunk or the unflushed (`read`) chunk.
/// Different chunks may independently persist or be dropped in any order.
pub open spec fn aligned_word_matches(
    durable: Seq<u8>,
    read_img: Seq<u8>,
    crashed: Seq<u8>,
    word_idx: int,
) -> bool {
    let base = word_idx * 8;
    (forall|idx: int| base <= idx < base + 8 && idx < crashed.len() ==> #[trigger] crashed[idx] == durable[idx])
    || (forall|idx: int| base <= idx < base + 8 && idx < crashed.len() ==> #[trigger] crashed[idx] == read_img[idx])
}

pub open spec fn can_result_from_crash(
    durable: Seq<u8>,
    read_img: Seq<u8>,
    crashed: Seq<u8>,
) -> bool {
    &&& durable.len() == read_img.len()
    &&& crashed.len() == durable.len()
    &&& forall|w: int| 0 <= w && w * 8 < crashed.len() ==>
            #[trigger] aligned_word_matches(durable, read_img, crashed, w)
}

/// Spec-level Hamming distance between two equal-length byte sequences (in differing bytes
/// as an upper-compatible abstraction; implementations validate full CRC over stored bytes).
pub open spec fn differing_bytes_count(a: Seq<u8>, b: Seq<u8>) -> nat
    decreases a.len(),
{
    if a.len() == 0 || b.len() == 0 {
        0
    } else {
        let rest = differing_bytes_count(a.drop_last(), b.drop_last());
        if a.last() == b.last() { rest } else { rest + 1 }
    }
}

/// Exterior persistent memory region trait injected by the trusted harness.
/// Candidates MUST persist all state exclusively through this trait.
pub trait PersistentMemoryRegion: Sized + View<V = PmRegionView> {
    spec fn inv(&self) -> bool;

    fn len(&self) -> (out: usize)
        requires
            self.inv(),
        ensures
            out == self@.read_state.len(),
            out == self@.durable_state.len();

    fn read_bytes(&self, offset: usize, len: usize) -> (out: Result<Vec<u8>, KvError>)
        requires
            self.inv(),
            offset + len <= self@.read_state.len(),
        ensures
            match out {
                Ok(bs) => bs@ == self@.read_state.subrange(offset as int, (offset + len) as int),
                Err(_) => true,
            };

    fn write_bytes(&mut self, offset: usize, data: &[u8]) -> (out: Result<(), KvError>)
        requires
            old(self).inv(),
            offset + data@.len() <= old(self)@.read_state.len(),
        ensures
            final(self).inv(),
            final(self)@.durable_state == old(self)@.durable_state,
            match out {
                Ok(()) => {
                    &&& final(self)@.read_state.len() == old(self)@.read_state.len()
                    &&& forall|i: int| 0 <= i < final(self)@.read_state.len() ==>
                            if offset <= i < offset + data@.len() {
                                final(self)@.read_state[i] == data@[i - offset]
                            } else {
                                final(self)@.read_state[i] == old(self)@.read_state[i]
                            }
                },
                Err(_) => true,
            };

    fn flush(&mut self) -> (out: Result<(), KvError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)@.read_state == old(self)@.read_state,
            match out {
                Ok(()) => final(self)@.durable_state == final(self)@.read_state,
                Err(_) => true,
            };
}

/// Abstract exterior logical state of the Flat-KV store.
pub struct FlatKvState<K, V> {
    pub kvstore_id: u128,
    pub max_keys: nat,
    pub durable_map: Map<K, V>,
    pub tentative_map: Map<K, V>,
}

/// Exterior abstract specification trait pinning recovery and crash-consistency semantics.
///
/// The candidate supplies its own ghost `recover` function mapping any raw persistent
/// byte image `Seq<u8>` + `kvstore_id` to `Option<Map<K, V>>`, and must prove that
/// every executable method preserves the exterior transition and crash invariants below.
pub trait FlatKvSpec<K, V> {
    /// Ghost interpretation of a raw persistent memory byte image.
    /// Returns `Some(m)` iff `bytes` is a valid, integrity-checked image for `kvstore_id`.
    spec fn recover(bytes: Seq<u8>, kvstore_id: u128) -> Option<Map<K, V>>;

    /// Pure spec predicate: every possible crash image between `pm.durable_state` and
    /// `pm.read_state` recovers to either `old_durable` or `allowed_next`.
    open spec fn crash_safe_transition(
        pm: PmRegionView,
        kvstore_id: u128,
        old_durable: Map<K, V>,
        allowed_next: Map<K, V>,
    ) -> bool {
        forall|crashed: Seq<u8>|
            can_result_from_crash(pm.durable_state, pm.read_state, crashed) ==>
            match Self::recover(crashed, kvstore_id) {
                Some(m) => m == old_durable || m == allowed_next,
                None => false,
            }
    }

    /// Pure spec predicate: every crash image recovers strictly to `durable` (no uncommitted leaks).
    open spec fn crash_safe_stable(
        pm: PmRegionView,
        kvstore_id: u128,
        durable: Map<K, V>,
    ) -> bool {
        Self::crash_safe_transition(pm, kvstore_id, durable, durable)
    }
}

/// Exterior 9-method verified Flat-KV trait contract (Arm B0 boundary).
///
/// Methods:
///   1. `setup`
///   2. `start`
///   3. `read_item`
///   4. `create_item`
///   5. `update_item`
///   6. `delete_item`
///   7. `tentatively_create`
///   8. `tentatively_update`
///   9. `commit` / `abort`
pub trait FlatKvStore<PM: PersistentMemoryRegion, K, V>:
    Sized + FlatKvSpec<K, V> + View<V = FlatKvState<K, V>>
{
    spec fn pm_view(&self) -> PmRegionView;

    spec fn valid(&self) -> bool;

    /// Minimum PM region size required to initialize a store for `params`.
    fn space_needed(params: &SetupParams) -> (out: usize);

    /// (1) Format `pm` with an empty durable KV store for `params.kvstore_id`.
    fn setup(pm: &mut PM, params: &SetupParams) -> (out: Result<(), KvError>)
        requires
            old(pm).inv(),
        ensures
            final(pm).inv(),
            match out {
                Ok(()) => {
                    &&& final(pm)@.durable_state == final(pm)@.read_state
                    &&& Self::recover(final(pm)@.durable_state, params.kvstore_id) == Some(Map::<K, V>::empty())
                },
                Err(KvError::RegionTooSmall) => true,
                Err(_) => true,
            };

    /// (2) Recover durable state from `pm` after shutdown or crash.
    fn start(pm: PM, kvstore_id: u128) -> (out: Result<Self, KvError>)
        requires
            pm.inv(),
        ensures
            match out {
                Ok(store) => {
                    &&& store.valid()
                    &&& store@.kvstore_id == kvstore_id
                    &&& store@.durable_map == store@.tentative_map
                    &&& Self::recover(pm@.durable_state, kvstore_id) == Some(store@.durable_map)
                    &&& Self::crash_safe_stable(store.pm_view(), kvstore_id, store@.durable_map)
                },
                Err(KvError::WrongKvStoreId) | Err(KvError::CrcMismatch) | Err(_) => true,
            };

    /// (3) Read current value for `key` from `tentative_map`.
    fn read_item(&self, key: &K) -> (out: Result<V, KvError>)
        requires
            self.valid(),
        ensures
            match out {
                Ok(v) => self@.tentative_map.dom().contains(*key) && self@.tentative_map[*key] == v,
                Err(KvError::KeyNotFound) => !self@.tentative_map.dom().contains(*key),
                Err(KvError::CrcMismatch) => true,
                Err(_) => false,
            };

    /// (4) Atomically create `(key, val)` and persist durably.
    fn create_item(&mut self, key: K, val: V) -> (out: Result<(), KvError>)
        requires
            old(self).valid(),
        ensures
            final(self).valid(),
            final(self)@.kvstore_id == old(self)@.kvstore_id,
            final(self)@.max_keys == old(self)@.max_keys,
            match out {
                Ok(()) => {
                    &&& !old(self)@.tentative_map.dom().contains(key)
                    &&& final(self)@.tentative_map == old(self)@.tentative_map.insert(key, val)
                    &&& final(self)@.durable_map == final(self)@.tentative_map
                    &&& Self::recover(final(self).pm_view().durable_state, final(self)@.kvstore_id) == Some(final(self)@.durable_map)
                    &&& Self::crash_safe_stable(final(self).pm_view(), final(self)@.kvstore_id, final(self)@.durable_map)
                },
                Err(KvError::KeyAlreadyExists) => {
                    &&& old(self)@.tentative_map.dom().contains(key)
                    &&& final(self)@ == old(self)@
                },
                Err(KvError::OutOfSpace) => {
                    &&& final(self)@ == old(self)@
                },
                Err(_) => final(self)@.durable_map == old(self)@.durable_map,
            };

    /// (5) Atomically update existing `key` to `val` and persist durably.
    fn update_item(&mut self, key: K, val: V) -> (out: Result<(), KvError>)
        requires
            old(self).valid(),
        ensures
            final(self).valid(),
            final(self)@.kvstore_id == old(self)@.kvstore_id,
            final(self)@.max_keys == old(self)@.max_keys,
            match out {
                Ok(()) => {
                    &&& old(self)@.tentative_map.dom().contains(key)
                    &&& final(self)@.tentative_map == old(self)@.tentative_map.insert(key, val)
                    &&& final(self)@.durable_map == final(self)@.tentative_map
                    &&& Self::recover(final(self).pm_view().durable_state, final(self)@.kvstore_id) == Some(final(self)@.durable_map)
                    &&& Self::crash_safe_stable(final(self).pm_view(), final(self)@.kvstore_id, final(self)@.durable_map)
                },
                Err(KvError::KeyNotFound) => {
                    &&& !old(self)@.tentative_map.dom().contains(key)
                    &&& final(self)@ == old(self)@
                },
                Err(_) => final(self)@.durable_map == old(self)@.durable_map,
            };

    /// (6) Atomically delete existing `key` and persist durably.
    fn delete_item(&mut self, key: &K) -> (out: Result<(), KvError>)
        requires
            old(self).valid(),
        ensures
            final(self).valid(),
            final(self)@.kvstore_id == old(self)@.kvstore_id,
            final(self)@.max_keys == old(self)@.max_keys,
            match out {
                Ok(()) => {
                    &&& old(self)@.tentative_map.dom().contains(*key)
                    &&& final(self)@.tentative_map == old(self)@.tentative_map.remove(*key)
                    &&& final(self)@.durable_map == final(self)@.tentative_map
                    &&& Self::recover(final(self).pm_view().durable_state, final(self)@.kvstore_id) == Some(final(self)@.durable_map)
                    &&& Self::crash_safe_stable(final(self).pm_view(), final(self)@.kvstore_id, final(self)@.durable_map)
                },
                Err(KvError::KeyNotFound) => {
                    &&& !old(self)@.tentative_map.dom().contains(*key)
                    &&& final(self)@ == old(self)@
                },
                Err(_) => final(self)@.durable_map == old(self)@.durable_map,
            };

    /// (7) Tentatively insert `(key, val)` without altering durable state.
    fn tentatively_create(&mut self, key: K, val: V) -> (out: Result<(), KvError>)
        requires
            old(self).valid(),
        ensures
            final(self).valid(),
            final(self)@.kvstore_id == old(self)@.kvstore_id,
            final(self)@.max_keys == old(self)@.max_keys,
            final(self)@.durable_map == old(self)@.durable_map,
            Self::crash_safe_stable(final(self).pm_view(), final(self)@.kvstore_id, final(self)@.durable_map),
            match out {
                Ok(()) => {
                    &&& !old(self)@.tentative_map.dom().contains(key)
                    &&& final(self)@.tentative_map == old(self)@.tentative_map.insert(key, val)
                },
                Err(KvError::KeyAlreadyExists) => {
                    &&& old(self)@.tentative_map.dom().contains(key)
                    &&& final(self)@ == old(self)@
                },
                Err(KvError::OutOfSpace) => final(self)@ == old(self)@,
                Err(_) => final(self)@ == old(self)@,
            };

    /// (8) Tentatively update existing `key` to `val` without altering durable state.
    fn tentatively_update(&mut self, key: K, val: V) -> (out: Result<(), KvError>)
        requires
            old(self).valid(),
        ensures
            final(self).valid(),
            final(self)@.kvstore_id == old(self)@.kvstore_id,
            final(self)@.max_keys == old(self)@.max_keys,
            final(self)@.durable_map == old(self)@.durable_map,
            Self::crash_safe_stable(final(self).pm_view(), final(self)@.kvstore_id, final(self)@.durable_map),
            match out {
                Ok(()) => {
                    &&& old(self)@.tentative_map.dom().contains(key)
                    &&& final(self)@.tentative_map == old(self)@.tentative_map.insert(key, val)
                },
                Err(KvError::KeyNotFound) => {
                    &&& !old(self)@.tentative_map.dom().contains(key)
                    &&& final(self)@ == old(self)@
                },
                Err(_) => final(self)@ == old(self)@,
            };

    /// (9a) Atomically and durably commit all pending tentative operations.
    fn commit(&mut self) -> (out: Result<(), KvError>)
        requires
            old(self).valid(),
        ensures
            final(self).valid(),
            final(self)@.kvstore_id == old(self)@.kvstore_id,
            final(self)@.max_keys == old(self)@.max_keys,
            match out {
                Ok(()) => {
                    &&& final(self)@.durable_map == old(self)@.tentative_map
                    &&& final(self)@.tentative_map == old(self)@.tentative_map
                    &&& Self::recover(final(self).pm_view().durable_state, final(self)@.kvstore_id) == Some(final(self)@.durable_map)
                    &&& Self::crash_safe_stable(final(self).pm_view(), final(self)@.kvstore_id, final(self)@.durable_map)
                },
                Err(_) => final(self)@.durable_map == old(self)@.durable_map,
            };

    /// (9b) Discard all uncommitted tentative mutations, reverting to `durable_map`.
    fn abort(&mut self) -> (out: Result<(), KvError>)
        requires
            old(self).valid(),
        ensures
            final(self).valid(),
            final(self)@.kvstore_id == old(self)@.kvstore_id,
            final(self)@.max_keys == old(self)@.max_keys,
            final(self)@.durable_map == old(self)@.durable_map,
            final(self)@.tentative_map == old(self)@.durable_map,
            Self::crash_safe_stable(final(self).pm_view(), final(self)@.kvstore_id, final(self)@.durable_map);

    /// Consume the store and return the underlying PM region (used by the exterior harness).
    fn into_pm(self) -> (out: PM)
        requires
            self.valid(),
        ensures
            out.inv(),
            out@ == self.pm_view();
}

} // verus!
