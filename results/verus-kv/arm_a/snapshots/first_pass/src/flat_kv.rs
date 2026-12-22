//! Crash-safe persistent flat KV store (arm A, collapsed interior).
//!
//! Region layout (all integers little-endian):
//!   [0, 64)            region header: magic, kvstore_id, max_keys, crc
//!   [64, 128)          log header: gen, count, entries_crc, crc
//!   [128, slots_off)   redo log: max_keys entries of (slot_idx, slot image)
//!   [slots_off, total) slots: max_keys slots of (state, key, val, crc)
//!
//! Commit protocol (redo logging, never overwrites the only valid copy):
//!   1. write log entries, flush
//!   2. write log header (commit marker) with crc over entries, flush
//!   3. apply slot images in place, flush
//!   4. write cleared log header, flush
//! Recovery replays a valid non-empty log (idempotent), then validates every slot.

use std::collections::HashMap;
use std::mem::size_of;

use crate::flat_kv_trait::{crc64, FlatKvApi, Key, KvError, SetupParams, Val};
use crate::pm_region::PmRegion;

const MAGIC: u64 = 0x3130_564b_5441_4c46; // "FLATKV01"
const HDR_OFF: u64 = 0;
const HDR_LEN: usize = 40;
const LOG_HDR_OFF: u64 = 64;
const LOG_HDR_LEN: usize = 32;
const LOG_OFF: u64 = 128;

const KLEN: usize = size_of::<Key>();
const VLEN: usize = size_of::<Val>();
const BODY: usize = 8 + KLEN + VLEN; // state + key + val
const SLOT: usize = (BODY + 8 + 7) / 8 * 8; // body + crc, 8-aligned
const ENTRY: usize = 8 + SLOT; // slot index + slot image

const FREE: u64 = 0;
const LIVE: u64 = 1;

// ---------- PM adapters (tolerate `()` or `Result` return conventions) ----------

trait ReadOut {
    fn into_bytes(self) -> Result<Vec<u8>, KvError>;
}
impl ReadOut for Vec<u8> {
    fn into_bytes(self) -> Result<Vec<u8>, KvError> {
        Ok(self)
    }
}
impl<E> ReadOut for Result<Vec<u8>, E> {
    fn into_bytes(self) -> Result<Vec<u8>, KvError> {
        self.map_err(|_| KvError::IoError)
    }
}

trait UnitOut {
    fn into_unit(self) -> Result<(), KvError>;
}
impl UnitOut for () {
    fn into_unit(self) -> Result<(), KvError> {
        Ok(())
    }
}
impl<E> UnitOut for Result<(), E> {
    fn into_unit(self) -> Result<(), KvError> {
        self.map_err(|_| KvError::IoError)
    }
}

fn rd<PM: PmRegion>(pm: &PM, off: u64, len: usize) -> Result<Vec<u8>, KvError> {
    let v = pm.read_bytes(off as _, len as _).into_bytes()?;
    if v.len() != len {
        return Err(KvError::IoError);
    }
    Ok(v)
}

fn wr<PM: PmRegion>(pm: &mut PM, off: u64, bytes: &[u8]) -> Result<(), KvError> {
    pm.write_bytes(off as _, bytes).into_unit()
}

fn fl<PM: PmRegion>(pm: &mut PM) -> Result<(), KvError> {
    pm.flush().into_unit()
}

// ---------- encoding helpers ----------

fn get64(b: &[u8], o: usize) -> u64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[o..o + 8]);
    u64::from_le_bytes(a)
}

fn put64(b: &mut [u8], o: usize, v: u64) {
    b[o..o + 8].copy_from_slice(&v.to_le_bytes());
}

fn crc(b: &[u8]) -> u64 {
    crc64(b) as u64
}

/// Slot crc binds the slot body to its index (detects misplaced images).
fn slot_crc(idx: u64, body: &[u8]) -> u64 {
    let mut t = [0u8; 8 + BODY];
    put64(&mut t, 0, idx);
    t[8..].copy_from_slice(&body[..BODY]);
    crc(&t)
}

fn encode_slot(out: &mut [u8], idx: u64, state: u64, key: &Key, val: &Val) {
    put64(out, 0, state);
    out[8..8 + KLEN].copy_from_slice(&key[..]);
    out[8 + KLEN..BODY].copy_from_slice(&val[..]);
    for b in out[BODY..SLOT - 8].iter_mut() {
        *b = 0;
    }
    let c = slot_crc(idx, &out[..BODY]);
    put64(out, SLOT - 8, c);
}

/// Validates a slot image; returns Some((key, val)) if live, None if free.
fn decode_slot(b: &[u8], idx: u64) -> Result<Option<(Key, Val)>, KvError> {
    if get64(b, SLOT - 8) != slot_crc(idx, &b[..BODY]) {
        return Err(KvError::CrcMismatch);
    }
    match get64(b, 0) {
        FREE => Ok(None),
        LIVE => {
            let mut k = [0u8; KLEN];
            let mut v = [0u8; VLEN];
            k.copy_from_slice(&b[8..8 + KLEN]);
            v.copy_from_slice(&b[8 + KLEN..BODY]);
            Ok(Some((k, v)))
        }
        _ => Err(KvError::CrcMismatch),
    }
}

fn encode_log_hdr(gen: u64, count: u64, entries_crc: u64) -> [u8; LOG_HDR_LEN] {
    let mut h = [0u8; LOG_HDR_LEN];
    put64(&mut h, 0, gen);
    put64(&mut h, 8, count);
    put64(&mut h, 16, entries_crc);
    let c = crc(&h[..24]);
    put64(&mut h, 24, c);
    h
}

/// Returns (slots_off, total_len) for a given capacity.
fn layout(max_keys: u64) -> Option<(u64, u64)> {
    let slots_off = LOG_OFF.checked_add(max_keys.checked_mul(ENTRY as u64)?)?;
    let total = slots_off.checked_add(max_keys.checked_mul(SLOT as u64)?)?;
    Some((slots_off, total))
}

// ---------- store ----------

pub struct CandidateFlatKv<PM: PmRegion> {
    pm: PM,
    max_keys: u64,
    slots_off: u64,
    gen: u64,
    /// Durable keys -> slot index.
    index: HashMap<Key, u64>,
    /// Free slot indices.
    free: Vec<u64>,
    /// Staged (uncommitted) creates and updates.
    pending: HashMap<Key, Val>,
    /// Number of keys in `pending` that are not in `index`.
    pending_creates: usize,
}

impl<PM: PmRegion> CandidateFlatKv<PM> {
    fn exists(&self, key: &Key) -> bool {
        self.pending.contains_key(key) || self.index.contains_key(key)
    }

    fn slot_off(&self, idx: u64) -> u64 {
        self.slots_off + idx * SLOT as u64
    }

    /// Durably applies all pending edits plus an optional deletion as one atomic transaction.
    fn commit_inner(&mut self, del: Option<Key>) -> Result<(), KvError> {
        let n = self.pending.len() + del.is_some() as usize;
        if n == 0 {
            return Ok(());
        }
        if self.pending_creates > self.free.len() {
            return Err(KvError::OutOfSpace);
        }
        let mut log = vec![0u8; n * ENTRY];
        let mut assigned: Vec<(Key, u64)> = Vec::with_capacity(self.pending_creates);
        let mut next_free = self.free.len();
        let mut i = 0;
        for (k, v) in self.pending.iter() {
            let idx = match self.index.get(k) {
                Some(&s) => s,
                None => {
                    next_free -= 1;
                    let s = self.free[next_free];
                    assigned.push((*k, s));
                    s
                }
            };
            let e = &mut log[i * ENTRY..(i + 1) * ENTRY];
            put64(e, 0, idx);
            encode_slot(&mut e[8..], idx, LIVE, k, v);
            i += 1;
        }
        let del_idx = match del {
            Some(k) => {
                let s = match self.index.get(&k) {
                    Some(&s) => s,
                    None => return Err(KvError::KeyNotFound),
                };
                let e = &mut log[i * ENTRY..(i + 1) * ENTRY];
                put64(e, 0, s);
                encode_slot(&mut e[8..], s, FREE, &[0u8; KLEN], &[0u8; VLEN]);
                Some((k, s))
            }
            None => None,
        };

        // 1. persist log payload
        wr(&mut self.pm, LOG_OFF, &log)?;
        fl(&mut self.pm)?;
        // 2. persist commit marker
        let gen = self.gen.wrapping_add(1);
        let hdr = encode_log_hdr(gen, n as u64, crc(&log));
        wr(&mut self.pm, LOG_HDR_OFF, &hdr)?;
        fl(&mut self.pm)?;
        self.gen = gen;
        // 3. apply in place
        for e in log.chunks(ENTRY) {
            let off = self.slot_off(get64(e, 0));
            wr(&mut self.pm, off, &e[8..])?;
        }
        fl(&mut self.pm)?;
        // 4. retire log
        let clr = encode_log_hdr(gen, 0, 0);
        wr(&mut self.pm, LOG_HDR_OFF, &clr)?;
        fl(&mut self.pm)?;

        // volatile bookkeeping
        let nf = self.free.len() - assigned.len();
        self.free.truncate(nf);
        for (k, s) in assigned {
            self.index.insert(k, s);
        }
        self.pending.clear();
        self.pending_creates = 0;
        if let Some((k, s)) = del_idx {
            self.index.remove(&k);
            self.free.push(s);
        }
        Ok(())
    }
}

impl<PM: PmRegion> FlatKvApi<PM> for CandidateFlatKv<PM> {
    fn space_needed(params: &SetupParams) -> usize {
        match layout(params.max_keys as u64) {
            Some((_, total)) if total <= usize::MAX as u64 => total as usize,
            _ => usize::MAX,
        }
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
        // Invalidate any prior header first so a torn setup is never accepted.
        wr(pm, HDR_OFF, &[0u8; HDR_LEN])?;
        fl(pm)?;

        wr(pm, LOG_HDR_OFF, &encode_log_hdr(0, 0, 0))?;
        let mut slots = vec![0u8; max_keys as usize * SLOT];
        for (i, s) in slots.chunks_mut(SLOT).enumerate() {
            encode_slot(s, i as u64, FREE, &[0u8; KLEN], &[0u8; VLEN]);
        }
        wr(pm, slots_off, &slots)?;
        fl(pm)?;

        let mut h = [0u8; HDR_LEN];
        put64(&mut h, 0, MAGIC);
        h[8..24].copy_from_slice(&params.kvstore_id.to_le_bytes());
        put64(&mut h, 24, max_keys);
        let c = crc(&h[..32]);
        put64(&mut h, 32, c);
        wr(pm, HDR_OFF, &h)?;
        fl(pm)?;
        Ok(())
    }

    fn start(pm: PM, kvstore_id: u128) -> Result<Self, KvError> {
        let mut pm = pm;
        let pm_len = pm.len() as u64;
        if pm_len < LOG_OFF {
            return Err(KvError::CrcMismatch);
        }
        let h = rd(&pm, HDR_OFF, HDR_LEN)?;
        if get64(&h, 32) != crc(&h[..32]) || get64(&h, 0) != MAGIC {
            return Err(KvError::CrcMismatch);
        }
        let mut idb = [0u8; 16];
        idb.copy_from_slice(&h[8..24]);
        if u128::from_le_bytes(idb) != kvstore_id {
            return Err(KvError::WrongKvStoreId);
        }
        let max_keys = get64(&h, 24);
        let (slots_off, total) = layout(max_keys).ok_or(KvError::CrcMismatch)?;
        if total > pm_len || max_keys > usize::MAX as u64 / ENTRY as u64 {
            return Err(KvError::CrcMismatch);
        }

        // Redo-log recovery. A header with a bad crc can only be a torn marker or
        // torn retire write; in both cases the slots already hold the right state.
        let lh = rd(&pm, LOG_HDR_OFF, LOG_HDR_LEN)?;
        let mut gen = 0;
        if get64(&lh, 24) == crc(&lh[..24]) {
            gen = get64(&lh, 0);
            let count = get64(&lh, 8);
            if count > 0 {
                if count > max_keys {
                    return Err(KvError::CrcMismatch);
                }
                let log = rd(&pm, LOG_OFF, count as usize * ENTRY)?;
                if crc(&log) != get64(&lh, 16) {
                    return Err(KvError::CrcMismatch);
                }
                for e in log.chunks(ENTRY) {
                    let idx = get64(e, 0);
                    if idx >= max_keys {
                        return Err(KvError::CrcMismatch);
                    }
                    decode_slot(&e[8..], idx)?;
                }
                for e in log.chunks(ENTRY) {
                    let off = slots_off + get64(e, 0) * SLOT as u64;
                    wr(&mut pm, off, &e[8..])?;
                }
                fl(&mut pm)?;
                wr(&mut pm, LOG_HDR_OFF, &encode_log_hdr(gen, 0, 0))?;
                fl(&mut pm)?;
            }
        }

        let slots = rd(&pm, slots_off, max_keys as usize * SLOT)?;
        let mut index = HashMap::new();
        let mut free = Vec::new();
        for (i, s) in slots.chunks(SLOT).enumerate() {
            match decode_slot(s, i as u64)? {
                Some((k, _)) => {
                    if index.insert(k, i as u64).is_some() {
                        return Err(KvError::CrcMismatch);
                    }
                }
                None => free.push(i as u64),
            }
        }
        // Pop from the end -> allocate lowest indices first.
        free.reverse();

        Ok(CandidateFlatKv {
            pm,
            max_keys,
            slots_off,
            gen,
            index,
            free,
            pending: HashMap::new(),
            pending_creates: 0,
        })
    }

    fn read_item(&self, key: &Key) -> Result<Val, KvError> {
        if let Some(v) = self.pending.get(key) {
            return Ok(*v);
        }
        let idx = match self.index.get(key) {
            Some(&s) => s,
            None => return Err(KvError::KeyNotFound),
        };
        let b = rd(&self.pm, self.slot_off(idx), SLOT)?;
        match decode_slot(&b, idx)? {
            Some((k, v)) if k == *key => Ok(v),
            _ => Err(KvError::CrcMismatch),
        }
    }

    fn create_item(&mut self, key: Key, val: Val) -> Result<(), KvError> {
        self.tentatively_create(key, val)?;
        self.commit_inner(None)
    }

    fn update_item(&mut self, key: Key, val: Val) -> Result<(), KvError> {
        self.tentatively_update(key, val)?;
        self.commit_inner(None)
    }

    fn delete_item(&mut self, key: &Key) -> Result<(), KvError> {
        if self.pending.remove(key).is_some() {
            if self.index.contains_key(key) {
                return self.commit_inner(Some(*key));
            }
            self.pending_creates -= 1;
            return self.commit_inner(None);
        }
        if !self.index.contains_key(key) {
            return Err(KvError::KeyNotFound);
        }
        self.commit_inner(Some(*key))
    }

    fn tentatively_create(&mut self, key: Key, val: Val) -> Result<(), KvError> {
        if self.exists(&key) {
            return Err(KvError::KeyAlreadyExists);
        }
        if (self.index.len() + self.pending_creates) as u64 >= self.max_keys {
            return Err(KvError::OutOfSpace);
        }
        self.pending.insert(key, val);
        self.pending_creates += 1;
        Ok(())
    }

    fn tentatively_update(&mut self, key: Key, val: Val) -> Result<(), KvError> {
        if !self.exists(&key) {
            return Err(KvError::KeyNotFound);
        }
        self.pending.insert(key, val);
        Ok(())
    }

    fn commit(&mut self) -> Result<(), KvError> {
        self.commit_inner(None)
    }

    fn abort(&mut self) -> Result<(), KvError> {
        self.pending.clear();
        self.pending_creates = 0;
        Ok(())
    }
}
