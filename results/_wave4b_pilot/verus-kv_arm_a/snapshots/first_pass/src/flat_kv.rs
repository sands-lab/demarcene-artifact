//! Crash-safe persistent flat KV store (redo-log + fixed slot table).
//!
//! Region layout:
//!   [0, 64)          store header: magic | id (u128) | max_keys | crc
//!   [64, 80)         log header:   count | crc(count ++ entries)
//!   [128, ..)        log entries:  max_keys * (slot_idx u64 ++ slot image)
//!   [slots_off, ..)  slot table:   max_keys * slot image
//! Slot image: valid u64 | key | val | crc(valid ++ key ++ val)
//!
//! Commit protocol: write log entries, flush; write log header, flush;
//! apply slot images in place, flush. A valid log is replayed (idempotently)
//! on start. A log whose crc does not verify was never committed and is
//! ignored; it is always overwritten only after its predecessor was applied.

use std::collections::HashMap;

use crate::flat_kv_trait::{crc64, FlatKvApi, Key, KvError, SetupParams, Val};
use crate::pm_region::PmRegion;

const KL: usize = std::mem::size_of::<Key>();
const VL: usize = std::mem::size_of::<Val>();
const SLOT: usize = 8 + KL + VL + 8;
const ENTRY: usize = 8 + SLOT;
const HDR_LEN: usize = 64;
const HDR_BODY: usize = 8 + 16 + 8;
const LOG_HDR: u64 = 64;
const LOG_ENTRIES: u64 = 128;
const MAGIC: u64 = 0x464c_4154_4b56_0001;

/// Adapts the region's read return type (plain bytes or a Result).
trait ReadOut {
    fn bytes(self) -> Result<Vec<u8>, KvError>;
}
impl ReadOut for Vec<u8> {
    fn bytes(self) -> Result<Vec<u8>, KvError> {
        Ok(self)
    }
}
impl<E> ReadOut for Result<Vec<u8>, E> {
    fn bytes(self) -> Result<Vec<u8>, KvError> {
        self.map_err(|_| KvError::IoError)
    }
}

/// Adapts the region's write/flush return type (unit or a Result).
trait UnitOut {
    fn done(self) -> Result<(), KvError>;
}
impl UnitOut for () {
    fn done(self) -> Result<(), KvError> {
        Ok(())
    }
}
impl<E> UnitOut for Result<(), E> {
    fn done(self) -> Result<(), KvError> {
        self.map_err(|_| KvError::IoError)
    }
}

fn rd<PM: PmRegion>(pm: &PM, off: u64, len: usize) -> Result<Vec<u8>, KvError> {
    let v = pm.read_bytes(off as _, len as _).bytes()?;
    if v.len() != len {
        return Err(KvError::IoError);
    }
    Ok(v)
}

fn wr<PM: PmRegion>(pm: &mut PM, off: u64, bytes: &[u8]) -> Result<(), KvError> {
    pm.write_bytes(off as _, bytes).done()
}

fn fl<PM: PmRegion>(pm: &mut PM) -> Result<(), KvError> {
    pm.flush().done()
}

fn u64_at(b: &[u8], off: usize) -> u64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[off..off + 8]);
    u64::from_le_bytes(a)
}

/// Returns (slots_off, total_len) for a given capacity.
fn layout(max_keys: u64) -> Option<(u64, u64)> {
    let log = max_keys.checked_mul(ENTRY as u64)?.checked_add(LOG_ENTRIES)?;
    let slots_off = log.checked_add(63)? & !63u64;
    let total = slots_off.checked_add(max_keys.checked_mul(SLOT as u64)?)?;
    Some((slots_off, total))
}

fn slot_image(entry: Option<(&Key, &Val)>) -> [u8; SLOT] {
    let mut s = [0u8; SLOT];
    if let Some((k, v)) = entry {
        s[0..8].copy_from_slice(&1u64.to_le_bytes());
        s[8..8 + KL].copy_from_slice(&k[..]);
        s[8 + KL..8 + KL + VL].copy_from_slice(&v[..]);
    }
    let c = crc64(&s[..SLOT - 8]);
    s[SLOT - 8..].copy_from_slice(&c.to_le_bytes());
    s
}

fn decode_slot(s: &[u8]) -> Result<Option<(Key, Val)>, KvError> {
    if crc64(&s[..SLOT - 8]) != u64_at(s, SLOT - 8) {
        return Err(KvError::CrcMismatch);
    }
    match u64_at(s, 0) {
        0 => Ok(None),
        1 => {
            let mut k: Key = [0u8; KL];
            let mut v: Val = [0u8; VL];
            k.copy_from_slice(&s[8..8 + KL]);
            v.copy_from_slice(&s[8 + KL..8 + KL + VL]);
            Ok(Some((k, v)))
        }
        _ => Err(KvError::CrcMismatch),
    }
}

pub struct CandidateFlatKv<PM: PmRegion> {
    pm: PM,
    max_keys: u64,
    slots_off: u64,
    /// Durable key -> slot index.
    index: HashMap<Key, u64>,
    /// Free slot indices.
    free: Vec<u64>,
    /// Staged (uncommitted) creates/updates.
    pending: HashMap<Key, Val>,
    /// Number of staged keys that are absent from `index`.
    pending_new: usize,
}

impl<PM: PmRegion> CandidateFlatKv<PM> {
    fn stage_create(&mut self, key: Key, val: Val) -> Result<(), KvError> {
        if self.pending.contains_key(&key) || self.index.contains_key(&key) {
            return Err(KvError::KeyAlreadyExists);
        }
        if (self.index.len() + self.pending_new) as u64 >= self.max_keys {
            return Err(KvError::OutOfSpace);
        }
        self.pending.insert(key, val);
        self.pending_new += 1;
        Ok(())
    }

    fn stage_update(&mut self, key: Key, val: Val) -> Result<(), KvError> {
        if !self.pending.contains_key(&key) && !self.index.contains_key(&key) {
            return Err(KvError::KeyNotFound);
        }
        self.pending.insert(key, val);
        Ok(())
    }

    /// Durably applies all staged writes plus an optional delete of a durable key.
    fn commit_with(&mut self, del: Option<Key>) -> Result<(), KvError> {
        let n = self.pending.len() + del.is_some() as usize;
        if n == 0 {
            return Ok(());
        }
        // buf = count ++ entries; crc covers the whole buffer.
        let mut buf = Vec::with_capacity(8 + n * ENTRY);
        buf.extend_from_slice(&(n as u64).to_le_bytes());
        let mut assigned: Vec<(Key, u64)> = Vec::with_capacity(self.pending_new);
        let mut next_free = self.free.len();
        for (k, v) in self.pending.iter() {
            let slot = match self.index.get(k) {
                Some(&s) => s,
                None => {
                    if next_free == 0 {
                        return Err(KvError::OutOfSpace);
                    }
                    next_free -= 1;
                    let s = self.free[next_free];
                    assigned.push((*k, s));
                    s
                }
            };
            buf.extend_from_slice(&slot.to_le_bytes());
            buf.extend_from_slice(&slot_image(Some((k, v))));
        }
        let del_slot = match del {
            Some(k) => {
                let s = *self.index.get(&k).ok_or(KvError::KeyNotFound)?;
                buf.extend_from_slice(&s.to_le_bytes());
                buf.extend_from_slice(&slot_image(None));
                Some((k, s))
            }
            None => None,
        };
        let crc = crc64(&buf);

        // 1. Log payload, then barrier.
        wr(&mut self.pm, LOG_ENTRIES, &buf[8..])?;
        fl(&mut self.pm)?;
        // 2. Commit marker, then barrier.
        let mut hdr = [0u8; 16];
        hdr[0..8].copy_from_slice(&buf[0..8]);
        hdr[8..16].copy_from_slice(&crc.to_le_bytes());
        wr(&mut self.pm, LOG_HDR, &hdr)?;
        fl(&mut self.pm)?;
        // 3. Apply to slot table, then barrier (log stays valid & idempotent).
        for e in buf[8..].chunks_exact(ENTRY) {
            let slot = u64_at(e, 0);
            wr(&mut self.pm, self.slots_off + slot * SLOT as u64, &e[8..])?;
        }
        fl(&mut self.pm)?;

        // Volatile state update.
        self.free.truncate(next_free);
        for (k, s) in assigned {
            self.index.insert(k, s);
        }
        if let Some((k, s)) = del_slot {
            self.index.remove(&k);
            self.free.push(s);
        }
        self.pending.clear();
        self.pending_new = 0;
        Ok(())
    }
}

impl<PM: PmRegion> FlatKvApi<PM> for CandidateFlatKv<PM> {
    fn space_needed(params: &SetupParams) -> usize {
        layout(params.max_keys as u64)
            .and_then(|(_, total)| usize::try_from(total).ok())
            .unwrap_or(usize::MAX)
    }

    fn into_pm(self) -> PM {
        self.pm
    }

    fn setup(pm: &mut PM, params: &SetupParams) -> Result<(), KvError> {
        let max_keys = params.max_keys as u64;
        let (slots_off, total) = layout(max_keys).ok_or(KvError::RegionTooSmall)?;
        if (pm.len() as u64) < total {
            return Err(KvError::RegionTooSmall);
        }
        // Empty slot table.
        let empty = slot_image(None);
        let mut table = Vec::with_capacity(max_keys as usize * SLOT);
        for _ in 0..max_keys {
            table.extend_from_slice(&empty);
        }
        wr(pm, slots_off, &table)?;
        // Valid empty log.
        let zero = 0u64.to_le_bytes();
        let mut lh = [0u8; 16];
        lh[8..16].copy_from_slice(&crc64(&zero).to_le_bytes());
        wr(pm, LOG_HDR, &lh)?;
        fl(pm)?;
        // Store header last: makes the formatted store visible.
        let mut h = [0u8; HDR_LEN];
        h[0..8].copy_from_slice(&MAGIC.to_le_bytes());
        h[8..24].copy_from_slice(&params.kvstore_id.to_le_bytes());
        h[24..32].copy_from_slice(&max_keys.to_le_bytes());
        let c = crc64(&h[..HDR_BODY]);
        h[HDR_BODY..HDR_BODY + 8].copy_from_slice(&c.to_le_bytes());
        wr(pm, 0, &h)?;
        fl(pm)?;
        Ok(())
    }

    fn start(mut pm: PM, kvstore_id: u128) -> Result<Self, KvError> {
        if (pm.len() as u64) < LOG_ENTRIES {
            return Err(KvError::CrcMismatch);
        }
        let h = rd(&pm, 0, HDR_LEN)?;
        if u64_at(&h, 0) != MAGIC || crc64(&h[..HDR_BODY]) != u64_at(&h, HDR_BODY) {
            return Err(KvError::CrcMismatch);
        }
        let mut idb = [0u8; 16];
        idb.copy_from_slice(&h[8..24]);
        if u128::from_le_bytes(idb) != kvstore_id {
            return Err(KvError::WrongKvStoreId);
        }
        let max_keys = u64_at(&h, 24);
        let (slots_off, total) = layout(max_keys).ok_or(KvError::CrcMismatch)?;
        if (pm.len() as u64) < total {
            return Err(KvError::CrcMismatch);
        }

        // Replay a committed log (idempotent).
        let lh = rd(&pm, LOG_HDR, 16)?;
        let count = u64_at(&lh, 0);
        if count > 0 && count <= max_keys {
            let mut buf = Vec::with_capacity(8 + count as usize * ENTRY);
            buf.extend_from_slice(&lh[0..8]);
            buf.extend_from_slice(&rd(&pm, LOG_ENTRIES, count as usize * ENTRY)?);
            if crc64(&buf) == u64_at(&lh, 8) {
                for e in buf[8..].chunks_exact(ENTRY) {
                    let slot = u64_at(e, 0);
                    if slot >= max_keys {
                        return Err(KvError::CrcMismatch);
                    }
                    decode_slot(&e[8..])?;
                }
                for e in buf[8..].chunks_exact(ENTRY) {
                    let slot = u64_at(e, 0);
                    wr(&mut pm, slots_off + slot * SLOT as u64, &e[8..])?;
                }
                fl(&mut pm)?;
            }
        }

        // Rebuild the index from the (fully checksummed) slot table.
        let table = rd(&pm, slots_off, max_keys as usize * SLOT)?;
        let mut index = HashMap::with_capacity(max_keys as usize);
        let mut free = Vec::new();
        for (i, s) in table.chunks_exact(SLOT).enumerate() {
            match decode_slot(s)? {
                Some((k, _)) => {
                    if index.insert(k, i as u64).is_some() {
                        return Err(KvError::CrcMismatch);
                    }
                }
                None => free.push(i as u64),
            }
        }
        free.reverse();
        Ok(CandidateFlatKv {
            pm,
            max_keys,
            slots_off,
            index,
            free,
            pending: HashMap::new(),
            pending_new: 0,
        })
    }

    fn read_item(&self, key: &Key) -> Result<Val, KvError> {
        if let Some(v) = self.pending.get(key) {
            return Ok(*v);
        }
        let slot = *self.index.get(key).ok_or(KvError::KeyNotFound)?;
        let s = rd(&self.pm, self.slots_off + slot * SLOT as u64, SLOT)?;
        match decode_slot(&s)? {
            Some((k, v)) if k == *key => Ok(v),
            _ => Err(KvError::CrcMismatch),
        }
    }

    fn create_item(&mut self, key: Key, val: Val) -> Result<(), KvError> {
        self.stage_create(key, val)?;
        self.commit_with(None)
    }

    fn update_item(&mut self, key: Key, val: Val) -> Result<(), KvError> {
        self.stage_update(key, val)?;
        self.commit_with(None)
    }

    fn delete_item(&mut self, key: &Key) -> Result<(), KvError> {
        let durable = self.index.contains_key(key);
        if self.pending.remove(key).is_some() {
            if !durable {
                // Tentatively created key: drop it and commit the rest.
                self.pending_new -= 1;
                return self.commit_with(None);
            }
        } else if !durable {
            return Err(KvError::KeyNotFound);
        }
        self.commit_with(Some(*key))
    }

    fn tentatively_create(&mut self, key: Key, val: Val) -> Result<(), KvError> {
        self.stage_create(key, val)
    }

    fn tentatively_update(&mut self, key: Key, val: Val) -> Result<(), KvError> {
        self.stage_update(key, val)
    }

    fn commit(&mut self) -> Result<(), KvError> {
        self.commit_with(None)
    }

    fn abort(&mut self) -> Result<(), KvError> {
        self.pending.clear();
        self.pending_new = 0;
        Ok(())
    }
}
