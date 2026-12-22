//! Crash-safe persistent flat KV store (arm A, collapsed interior).
//!
//! Region layout (all integers little-endian):
//!   [0, 64)            region header: magic, kvstore_id, max_keys, ring_len, crc
//!   [128, slots_off)   redo ring of ring_len bytes; holds the records of the
//!                      current epoch back to back from ring offset 0, each
//!                      record 64-byte aligned: header (gen, count, crc)
//!                      followed by its entries (entry = slot idx + slot image)
//!   [slots_off, total) slots: max_keys slots of (key, val, gen, crc)
//!
//! A slot crc covers (idx, key, val, gen) and is xor'ed with FREE_TAG for free
//! slots, so it binds the image to its position and encodes live/free state.
//! A ring entry carries the exact slot image, so reads of keys written in the
//! current epoch are served straight from the ring.
//!
//! Commit protocol for generation g, one flush per commit:
//!   append the self-validating record at the ring tail, flush. This is the
//!   commit point. Appends are sequential, so a flush usually writes back one
//!   page.
//! Checkpoint (ring full): copy every entry of the epoch into its slot in
//! order, flush, then restart the ring at offset 0. The old epoch's records
//! stay intact until then, so replaying them is idempotent.
//! Recovery replays the chain of valid records with consecutive gens starting
//! at ring offset 0, then validates every slot. A slot newer than the chain, or
//! a valid record anywhere in the ring newer than the recovered gen, means a
//! committed record was corrupted after the fact and is reported as such.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::mem::size_of;

#[allow(unused_imports)]
use crate::flat_kv_trait::{crc64, FlatKvApi, Key, KvError, SetupParams, Val};
use crate::pm_region::PmRegion;

const MAGIC: u64 = 0x3530_564b_5441_4c46; // "FLATKV05"
const HDR_OFF: u64 = 0;
const HDR_LEN: usize = 48;
const LOG_HDR_LEN: usize = 24;
const LOG_OFF: u64 = 128;

const KLEN: usize = size_of::<Key>();
const VLEN: usize = size_of::<Val>();
const KV: usize = KLEN + VLEN;
const SLOT: usize = KV + 16; // key + val + gen + crc
const ENTRY: usize = 8 + SLOT; // slot index + slot image

const FREE_TAG: u64 = u64::MAX;

// ---------- CRC-64/XZ, slicing-by-8 ----------

const POLY: u64 = 0xC96C_5795_D787_0F42;

const fn make_tables() -> [[u64; 256]; 8] {
    let mut t = [[0u64; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u64;
        let mut j = 0;
        while j < 8 {
            c = if c & 1 == 1 { (c >> 1) ^ POLY } else { c >> 1 };
            j += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut k = 1;
    while k < 8 {
        i = 0;
        while i < 256 {
            let prev = t[k - 1][i];
            t[k][i] = (prev >> 8) ^ t[0][(prev & 0xff) as usize];
            i += 1;
        }
        k += 1;
    }
    t
}

static CRC_T: [[u64; 256]; 8] = make_tables();

/// Raw (un-inverted) streaming update; start from `!0`, finish with `!`.
fn crc_upd(mut c: u64, b: &[u8]) -> u64 {
    let t = &CRC_T;
    let mut chunks = b.chunks_exact(8);
    for ch in &mut chunks {
        let mut a = [0u8; 8];
        a.copy_from_slice(ch);
        let v = c ^ u64::from_le_bytes(a);
        c = t[7][(v & 0xff) as usize]
            ^ t[6][((v >> 8) & 0xff) as usize]
            ^ t[5][((v >> 16) & 0xff) as usize]
            ^ t[4][((v >> 24) & 0xff) as usize]
            ^ t[3][((v >> 32) & 0xff) as usize]
            ^ t[2][((v >> 40) & 0xff) as usize]
            ^ t[1][((v >> 48) & 0xff) as usize]
            ^ t[0][(v >> 56) as usize];
    }
    for &x in chunks.remainder() {
        c = t[0][((c ^ x as u64) & 0xff) as usize] ^ (c >> 8);
    }
    c
}

fn crc(b: &[u8]) -> u64 {
    !crc_upd(!0, b)
}

// ---------- fast hasher for fixed-size keys ----------

#[derive(Default)]
struct FastHasher(u64);

const MIX: u64 = 0x9E37_79B9_7F4A_7C15;

impl Hasher for FastHasher {
    fn finish(&self) -> u64 {
        let mut x = self.0;
        x ^= x >> 32;
        x = x.wrapping_mul(MIX);
        x ^ (x >> 29)
    }
    fn write(&mut self, b: &[u8]) {
        let mut chunks = b.chunks_exact(8);
        for ch in &mut chunks {
            let mut a = [0u8; 8];
            a.copy_from_slice(ch);
            self.0 = (self.0.rotate_left(23) ^ u64::from_le_bytes(a)).wrapping_mul(MIX);
        }
        for &x in chunks.remainder() {
            self.0 = (self.0.rotate_left(23) ^ x as u64).wrapping_mul(MIX);
        }
    }
    fn write_usize(&mut self, n: usize) {
        self.0 = (self.0.rotate_left(23) ^ n as u64).wrapping_mul(MIX);
    }
}

type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FastHasher>>;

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

/// Crc of a live slot image (`s` = key + val + gen [+ crc]) at index `idx`.
fn slot_crc(idx: u64, s: &[u8]) -> u64 {
    !crc_upd(crc_upd(!0, &idx.to_le_bytes()), &s[..KV + 8])
}

/// Encodes a log entry into `e` (ENTRY bytes): idx, key, val, gen, slot crc.
/// `kv == None` encodes a free slot.
fn encode_entry(e: &mut [u8], idx: u64, gen: u64, kv: Option<(&Key, &Val)>) {
    put64(e, 0, idx);
    put64(e, 8 + KV, gen);
    let c = match kv {
        Some((k, v)) => {
            e[8..8 + KLEN].copy_from_slice(&k[..]);
            e[8 + KLEN..8 + KV].copy_from_slice(&v[..]);
            crc(&e[..16 + KV])
        }
        None => {
            for b in e[8..8 + KV].iter_mut() {
                *b = 0;
            }
            crc(&e[..16 + KV]) ^ FREE_TAG
        }
    };
    put64(e, 16 + KV, c);
}

/// Validates a slot image; returns Ok(true) if live, Ok(false) if free.
fn check_slot(s: &[u8], idx: u64) -> Result<bool, KvError> {
    let c = slot_crc(idx, s);
    let stored = get64(s, KV + 8);
    if stored == c {
        Ok(true)
    } else if stored == c ^ FREE_TAG {
        Ok(false)
    } else {
        Err(KvError::CrcMismatch)
    }
}

/// Returns (ring_len, slots_len) for a given capacity. The ring holds one
/// record of the largest possible size; keeping the region small keeps
/// flushes cheap on backends whose flush cost scales with region size.
fn layout(max_keys: u64) -> Option<(u64, u64)> {
    let log_len = (LOG_HDR_LEN as u64).checked_add(max_keys.checked_mul(ENTRY as u64)?)?;
    let stride = log_len.checked_add(63)? & !63;
    Some((stride, max_keys.checked_mul(SLOT as u64)?))
}

/// Ring bytes occupied by a record with `n` entries.
fn rec_span(n: usize) -> usize {
    (LOG_HDR_LEN + n * ENTRY + 63) & !63
}

/// Parses the record at ring offset `o`; returns its (gen, entry count) if it
/// is a fully valid record, or None if it is torn, zeroed or garbage.
fn parse_rec(ring: &[u8], o: usize, max_keys: u64) -> Option<(u64, usize)> {
    if o + LOG_HDR_LEN > ring.len() {
        return None;
    }
    let gen = get64(ring, o);
    let count = get64(ring, o + 8);
    if gen == 0 || count == 0 || count > max_keys {
        return None;
    }
    let n = count as usize;
    let end = o + LOG_HDR_LEN + n * ENTRY;
    if end > ring.len() {
        return None;
    }
    let ents = &ring[o + LOG_HDR_LEN..end];
    let mut c = crc_upd(!0, &ring[o..o + 16]);
    for e in ents.chunks_exact(ENTRY) {
        c = crc_upd(c, &e[ENTRY - 8..]);
    }
    if !c != get64(ring, o + 16) {
        return None;
    }
    for e in ents.chunks_exact(ENTRY) {
        let idx = get64(e, 0);
        if idx >= max_keys || get64(e, 8 + KV) != gen || check_slot(&e[8..], idx).is_err() {
            return None;
        }
    }
    Some((gen, n))
}

/// True if any valid record in the ring is newer than `gen`.
fn newer_rec(ring: &[u8], gen: u64, max_keys: u64) -> bool {
    (0..ring.len())
        .step_by(64)
        .any(|o| get64(ring, o) > gen && parse_rec(ring, o, max_keys).is_some())
}

// ---------- store ----------

pub struct CandidateFlatKv<PM: PmRegion> {
    pm: PM,
    max_keys: u64,
    ring_len: u64,
    slots_off: u64,
    gen: u64,
    /// Ring bytes used by the current epoch.
    tail: u64,
    /// Entries committed in the current epoch, in order (not yet in slots).
    epoch: Vec<u8>,
    /// Checkpoint scratch: slot already written this checkpoint (kept all
    /// false between checkpoints).
    seen: Vec<bool>,
    /// Durable keys -> (slot index, PM offset of the current slot image).
    index: FastMap<Key, (u64, u64)>,
    /// Free slot indices (popped from the back).
    free: Vec<u64>,
    /// Staged (uncommitted) creates and updates.
    pending: FastMap<Key, Val>,
    /// Number of keys in `pending` that are not in `index`.
    pending_creates: usize,
}

impl<PM: PmRegion> CandidateFlatKv<PM> {
    /// Copies the epoch's entries into their slots, flushes, and restarts the
    /// ring. The ring is untouched until the flush, so a crash here replays.
    /// Only the newest entry per slot is written (scan from the tail), which
    /// yields the same slot state as applying every entry in order.
    fn checkpoint(&mut self) -> Result<(), KvError> {
        let so = self.slots_off;
        if !self.epoch.is_empty() {
            let mut res = Ok(());
            for e in self.epoch.chunks_exact(ENTRY).rev() {
                let idx = get64(e, 0);
                let s = &mut self.seen[idx as usize];
                if *s {
                    continue;
                }
                *s = true;
                res = wr(&mut self.pm, so + idx * SLOT as u64, &e[8..]);
                if res.is_err() {
                    break;
                }
            }
            // reset only the marks set above (O(epoch), not O(max_keys)),
            // even on error, so a retried checkpoint writes every slot
            for e in self.epoch.chunks_exact(ENTRY) {
                self.seen[get64(e, 0) as usize] = false;
            }
            res?;
            fl(&mut self.pm)?;
            self.epoch.clear();
        }
        self.tail = 0;
        for v in self.index.values_mut() {
            v.1 = so + v.0 * SLOT as u64;
        }
        Ok(())
    }

    /// Durably commits one atomic transaction (one flush). `log` is a full
    /// record: LOG_HDR_LEN bytes of header space (filled in here) followed
    /// by entries encoded with gen `self.gen + 1`. Returns the PM offset of
    /// the first entry's slot image; entry i's image is at + i * ENTRY.
    fn persist(&mut self, log: &mut [u8]) -> Result<u64, KvError> {
        let gen = self.gen + 1;
        let n = (log.len() - LOG_HDR_LEN) / ENTRY;
        put64(log, 0, gen);
        put64(log, 8, n as u64);
        let mut c = crc_upd(!0, &log[..16]);
        for i in 0..n {
            let o = LOG_HDR_LEN + (i + 1) * ENTRY - 8;
            c = crc_upd(c, &log[o..o + 8]);
        }
        put64(log, 16, !c);
        let span = rec_span(n) as u64;
        if self.tail + span > self.ring_len {
            self.checkpoint()?;
        }
        // append the self-validating record and flush: the commit point
        let base = LOG_OFF + self.tail;
        wr(&mut self.pm, base, log)?;
        fl(&mut self.pm)?;
        self.gen = gen;
        self.tail += span;
        self.epoch.extend_from_slice(&log[LOG_HDR_LEN..]);
        Ok(base + LOG_HDR_LEN as u64 + 8)
    }

    /// Durably commits a single-entry transaction; returns the image offset.
    fn persist_one(&mut self, idx: u64, kv: Option<(&Key, &Val)>) -> Result<u64, KvError> {
        let mut log = [0u8; LOG_HDR_LEN + ENTRY];
        encode_entry(&mut log[LOG_HDR_LEN..], idx, self.gen + 1, kv);
        self.persist(&mut log)
    }

    /// Durably applies all pending edits plus an optional deletion atomically.
    fn commit_pending(&mut self, del: Option<Key>) -> Result<(), KvError> {
        let n = self.pending.len() + del.is_some() as usize;
        if n == 0 {
            return Ok(());
        }
        if self.pending_creates > self.free.len() {
            return Err(KvError::OutOfSpace);
        }
        let gen = self.gen + 1;
        let mut log = vec![0u8; LOG_HDR_LEN + n * ENTRY];
        let mut o = LOG_HDR_LEN;
        let mut next_free = self.free.len();
        for (k, v) in self.pending.iter() {
            let idx = match self.index.get(k) {
                Some(&(s, _)) => s,
                None => {
                    if next_free == 0 {
                        return Err(KvError::OutOfSpace);
                    }
                    next_free -= 1;
                    self.free[next_free]
                }
            };
            encode_entry(&mut log[o..o + ENTRY], idx, gen, Some((k, v)));
            o += ENTRY;
        }
        let del_idx = match del {
            Some(k) => {
                let s = match self.index.get(&k) {
                    Some(&(s, _)) => s,
                    None => return Err(KvError::KeyNotFound),
                };
                encode_entry(&mut log[o..o + ENTRY], s, gen, None);
                Some((k, s))
            }
            None => None,
        };

        let loc = self.persist(&mut log)?;

        self.free.truncate(next_free);
        // the first pending.len() entries carry (idx, key) of each staged edit
        let ents = &log[LOG_HDR_LEN..LOG_HDR_LEN + self.pending.len() * ENTRY];
        for (i, e) in ents.chunks_exact(ENTRY).enumerate() {
            let mut k = [0u8; KLEN];
            k.copy_from_slice(&e[8..8 + KLEN]);
            self.index.insert(k, (get64(e, 0), loc + (i * ENTRY) as u64));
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
        let total = layout(params.max_keys as u64)
            .and_then(|(ring, slots)| LOG_OFF.checked_add(ring)?.checked_add(slots));
        match total {
            Some(t) if t <= usize::MAX as u64 => t as usize,
            _ => usize::MAX,
        }
    }

    fn into_pm(self) -> PM {
        self.pm
    }

    fn setup(pm: &mut PM, params: &SetupParams) -> Result<(), KvError> {
        let max_keys = params.max_keys as u64;
        let (min_ring, slots_len) = layout(max_keys).ok_or(KvError::RegionTooSmall)?;
        let min_total = LOG_OFF
            .checked_add(min_ring)
            .and_then(|x| x.checked_add(slots_len))
            .ok_or(KvError::RegionTooSmall)?;
        let pm_len = pm.len() as u64;
        if pm_len < min_total || max_keys > usize::MAX as u64 / (2 * ENTRY as u64) {
            return Err(KvError::RegionTooSmall);
        }
        let ring_len = min_ring;
        let slots_off = LOG_OFF + ring_len;

        // Invalidate any prior header first so a torn setup is never accepted.
        wr(pm, HDR_OFF, &[0u8; HDR_LEN])?;
        fl(pm)?;

        // empty ring: no stale record may survive into the new store
        wr(pm, LOG_OFF, &vec![0u8; ring_len as usize])?;
        let mut slots = vec![0u8; max_keys as usize * SLOT];
        for (i, s) in slots.chunks_mut(SLOT).enumerate() {
            let c = slot_crc(i as u64, s) ^ FREE_TAG;
            put64(s, KV + 8, c);
        }
        wr(pm, slots_off, &slots)?;
        fl(pm)?;

        let mut h = [0u8; HDR_LEN];
        put64(&mut h, 0, MAGIC);
        h[8..24].copy_from_slice(&params.kvstore_id.to_le_bytes());
        put64(&mut h, 24, max_keys);
        put64(&mut h, 32, ring_len);
        let c = crc(&h[..40]);
        put64(&mut h, 40, c);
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
        if get64(&h, 40) != crc(&h[..40]) || get64(&h, 0) != MAGIC {
            return Err(KvError::CrcMismatch);
        }
        let mut idb = [0u8; 16];
        idb.copy_from_slice(&h[8..24]);
        if u128::from_le_bytes(idb) != kvstore_id {
            return Err(KvError::WrongKvStoreId);
        }
        let max_keys = get64(&h, 24);
        let ring_len = get64(&h, 32);
        let (min_ring, slots_len) = layout(max_keys).ok_or(KvError::CrcMismatch)?;
        if max_keys > usize::MAX as u64 / (2 * ENTRY as u64)
            || ring_len < min_ring
            || ring_len % 64 != 0
        {
            return Err(KvError::CrcMismatch);
        }
        let slots_off = LOG_OFF.checked_add(ring_len).ok_or(KvError::CrcMismatch)?;
        let total = slots_off.checked_add(slots_len).ok_or(KvError::CrcMismatch)?;
        if total > pm_len {
            return Err(KvError::CrcMismatch);
        }

        // The committed state is the slots plus the chain of valid records
        // with consecutive gens starting at ring offset 0 (a torn tail record
        // fails validation and ends the chain).
        let ring = rd(&pm, LOG_OFF, ring_len as usize)?;
        let mut chain: Vec<(usize, usize)> = Vec::new();
        let mut last: Option<u64> = None;
        let mut o = 0usize;
        while let Some((g, n)) = parse_rec(&ring, o, max_keys) {
            if last.map_or(false, |p| g != p + 1) {
                break;
            }
            chain.push((o, n));
            last = Some(g);
            o += rec_span(n);
        }
        if let Some(g) = last {
            if newer_rec(&ring, g, max_keys) {
                return Err(KvError::CrcMismatch);
            }
            // replay in order (idempotent), then persist
            for &(o, n) in chain.iter() {
                let ents = &ring[o + LOG_HDR_LEN..o + LOG_HDR_LEN + n * ENTRY];
                for e in ents.chunks_exact(ENTRY) {
                    let off = slots_off + get64(e, 0) * SLOT as u64;
                    wr(&mut pm, off, &e[8..])?;
                }
            }
            fl(&mut pm)?;
        }

        let slots = rd(&pm, slots_off, max_keys as usize * SLOT)?;
        let mut index: FastMap<Key, (u64, u64)> = FastMap::default();
        index.reserve(max_keys as usize);
        let mut free = Vec::with_capacity(max_keys as usize);
        let mut max_gen = 0u64;
        for (i, s) in slots.chunks(SLOT).enumerate() {
            let live = check_slot(s, i as u64)?;
            max_gen = max_gen.max(get64(s, KV));
            if live {
                let mut k = [0u8; KLEN];
                k.copy_from_slice(&s[..KLEN]);
                let loc = slots_off + (i * SLOT) as u64;
                if index.insert(k, (i as u64, loc)).is_some() {
                    return Err(KvError::CrcMismatch);
                }
            } else {
                free.push(i as u64);
            }
        }
        let gen = match last {
            // a slot written by a commit newer than the chain
            Some(g) if max_gen > g => return Err(KvError::CrcMismatch),
            Some(g) => g,
            None => {
                if newer_rec(&ring, max_gen, max_keys) {
                    return Err(KvError::CrcMismatch);
                }
                max_gen
            }
        };
        // Pop from the end -> allocate lowest indices first.
        free.reverse();

        Ok(CandidateFlatKv {
            pm,
            max_keys,
            ring_len,
            slots_off,
            gen,
            tail: 0,
            epoch: Vec::with_capacity(ring_len as usize),
            seen: vec![false; max_keys as usize],
            index,
            free,
            pending: FastMap::default(),
            pending_creates: 0,
        })
    }

    fn read_item(&self, key: &Key) -> Result<Val, KvError> {
        if !self.pending.is_empty() {
            if let Some(v) = self.pending.get(key) {
                return Ok(*v);
            }
        }
        let (idx, loc) = match self.index.get(key) {
            Some(&p) => p,
            None => return Err(KvError::KeyNotFound),
        };
        let b = rd(&self.pm, loc, SLOT)?;
        if get64(&b, KV + 8) != slot_crc(idx, &b) || b[..KLEN] != key[..] {
            return Err(KvError::CrcMismatch);
        }
        let mut v = [0u8; VLEN];
        v.copy_from_slice(&b[KLEN..KV]);
        Ok(v)
    }

    fn create_item(&mut self, key: Key, val: Val) -> Result<(), KvError> {
        if !self.pending.is_empty() {
            self.tentatively_create(key, val)?;
            return self.commit_pending(None);
        }
        if self.index.contains_key(&key) {
            return Err(KvError::KeyAlreadyExists);
        }
        let s = match self.free.last() {
            Some(&s) => s,
            None => return Err(KvError::OutOfSpace),
        };
        let loc = self.persist_one(s, Some((&key, &val)))?;
        self.free.pop();
        self.index.insert(key, (s, loc));
        Ok(())
    }

    fn update_item(&mut self, key: Key, val: Val) -> Result<(), KvError> {
        if !self.pending.is_empty() {
            self.tentatively_update(key, val)?;
            return self.commit_pending(None);
        }
        let s = match self.index.get(&key) {
            Some(&(s, _)) => s,
            None => return Err(KvError::KeyNotFound),
        };
        let loc = self.persist_one(s, Some((&key, &val)))?;
        self.index.insert(key, (s, loc));
        Ok(())
    }

    fn delete_item(&mut self, key: &Key) -> Result<(), KvError> {
        if !self.pending.is_empty() {
            if self.pending.remove(key).is_some() {
                if self.index.contains_key(key) {
                    return self.commit_pending(Some(*key));
                }
                self.pending_creates -= 1;
                return self.commit_pending(None);
            }
            if !self.index.contains_key(key) {
                return Err(KvError::KeyNotFound);
            }
            return self.commit_pending(Some(*key));
        }
        let s = match self.index.get(key) {
            Some(&(s, _)) => s,
            None => return Err(KvError::KeyNotFound),
        };
        self.persist_one(s, None)?;
        self.index.remove(key);
        self.free.push(s);
        Ok(())
    }

    fn tentatively_create(&mut self, key: Key, val: Val) -> Result<(), KvError> {
        if self.pending.contains_key(&key) || self.index.contains_key(&key) {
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
        if !self.pending.contains_key(&key) && !self.index.contains_key(&key) {
            return Err(KvError::KeyNotFound);
        }
        self.pending.insert(key, val);
        Ok(())
    }

    fn commit(&mut self) -> Result<(), KvError> {
        self.commit_pending(None)
    }

    fn abort(&mut self) -> Result<(), KvError> {
        self.pending.clear();
        self.pending_creates = 0;
        Ok(())
    }
}
