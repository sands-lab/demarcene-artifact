//! Exterior 9-method Flat-KV API contract, types, and CRC64 helper.

use crate::pm_region::PmRegion;

/// Default fixed-size key type (16 bytes).
pub type Key = [u8; 16];

/// Default fixed-size value type (64 bytes).
pub type Val = [u8; 64];

/// Exterior error codes mandated by boundary contract B_kv.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SetupParams {
    pub kvstore_id: u128,
    pub max_keys: usize,
}

/// Exterior 9-method Flat-KV API generic over any persistent memory region `PM`.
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
pub trait FlatKvApi<PM: PmRegion>: Sized {
    /// Minimum PM region size in bytes required for `params`.
    fn space_needed(params: &SetupParams) -> usize;

    /// (1) Format `pm` as an empty KV store and flush durably.
    fn setup(pm: &mut PM, params: &SetupParams) -> Result<(), KvError>;

    /// (2) Recover durable committed state from `pm`, validating `kvstore_id` and CRCs.
    fn start(pm: PM, kvstore_id: u128) -> Result<Self, KvError>;

    /// (3) Read value for `key` from current tentative view.
    fn read_item(&self, key: &Key) -> Result<Val, KvError>;

    /// (4) Atomically create `(key, val)` and persist durably.
    fn create_item(&mut self, key: Key, val: Val) -> Result<(), KvError>;

    /// (5) Atomically update existing `key` to `val` and persist durably.
    fn update_item(&mut self, key: Key, val: Val) -> Result<(), KvError>;

    /// (6) Atomically delete existing `key` and persist durably.
    fn delete_item(&mut self, key: &Key) -> Result<(), KvError>;

    /// (7) Tentatively insert `(key, val)` without changing durable state.
    fn tentatively_create(&mut self, key: Key, val: Val) -> Result<(), KvError>;

    /// (8) Tentatively update existing `key` to `val` without changing durable state.
    fn tentatively_update(&mut self, key: Key, val: Val) -> Result<(), KvError>;

    /// (9a) Atomically and durably commit all pending tentative operations.
    fn commit(&mut self) -> Result<(), KvError>;

    /// (9b) Discard all pending tentative operations, reverting to durable state.
    fn abort(&mut self) -> Result<(), KvError>;

    /// Consume the store and return the underlying PM region (used by test harness).
    fn into_pm(self) -> PM;
}

/// Standard ECMA-182 CRC-64 checksum helper (pure Rust, zero dependencies).
pub fn crc64(data: &[u8]) -> u64 {
    const POLY: u64 = 0xC96C_5795_D787_0F42;
    let mut crc: u64 = !0u64;
    for &byte in data {
        crc ^= byte as u64;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (POLY & mask);
        }
    }
    !crc
}
