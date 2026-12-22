//! Crash-safe persistent flat KV store (append-only redo log + slot table).
//!
//! Region layout:
//!   [0, 64)          store header: magic | id (u128) | max_keys | crc64
//!   [64, 88)         checkpoint record 0: magic | gen seq G | crc
//!   [128, 152)       checkpoint record 1 (records alternate; the max valid G wins)
//!   [192, slots)     log area (max_keys * E_MAX + LOG_HDR): chain of blocks from offset 0
//!   [slots, ..)      slot table: max_keys * slot image
//! Log block: len u64 | seq u64 | crc(len ++ seq ++ entries) | entries (len bytes)
//! Log entry: word = kind | slot idx, followed by a kind-specific body:
//!   CRE: key | val | crc   -> apply writes key | val | crc
//!   UPD: val | crc         -> apply writes val | crc (slot key is unchanged)
//!   DEL: (none)            -> apply writes EMPTY into the slot's crc word
//! Slot image: key | val | crc   (free slot: any data, crc word == EMPTY)
//! Every value record (val | crc(key ++ val)) is self-checking, wherever it lives.
//!
//! Commit protocol: append the block's entries past the chain tail, flush;
//! write its header (commit marker), flush. The slot table is not touched, so
//! a commit dirties only the log tail. Live values are read from their newest
//! record (in the log or the slot table).
//! Checkpoint (log full / shutdown / recovery): apply the generation's blocks
//! to the slot table, flush; write G = next seq into the older record, flush;
//! restart the log at offset 0. On start, the chain is the maximal run of
//! valid blocks from offset 0 whose first seq >= G and whose seqs are
//! consecutive; it is replayed (idempotently) in order. Blocks of older
//! generations always have seq < G, so they are never mistaken for live ones.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use crate::flat_kv_trait::{crc64, FlatKvApi, Key, KvError, SetupParams, Val};
use crate::pm_region::PmRegion;

const KL: usize = std::mem::size_of::<Key>();
const VL: usize = std::mem::size_of::<Val>();
const KV: usize = KL + VL;
const SLOT: usize = KV + 8;
/// Value record: val | crc(key ++ val).
const VREC: usize = VL + 8;
const LOG_HDR: usize = 24;
const HDR_LEN: usize = 64;
const HDR_BODY: usize = 8 + 16 + 8;
const MAGIC: u64 = 0x464c_4154_4b56_0005;
const REC: [u64; 2] = [64, 128];
const REC_LEN: usize = 24;
const REC_MAGIC: u64 = 0x4b56_4745_4e52_4543;
const CRE: u64 = 1 << 61;
const UPD: u64 = 1 << 62;
const DEL: u64 = 1 << 63;
const KIND: u64 = CRE | UPD | DEL;
const E_CRE: usize = 8 + SLOT;
const E_UPD: usize = 8 + VREC;
const E_DEL: usize = 8;
/// Largest log entry; bounds the size of a single block.
const E_MAX: usize = E_CRE;
/// Crc word marking a free slot.
const EMPTY: u64 = 0xe3a5_5a3c_c3f0_0f5a;

// ---- CRC-64/XZ, slicing-by-8 ----

const POLY: u64 = 0xC96C_5795_D787_0F42;

const fn make_tables() -> [[u64; 256]; 8] {
    let mut t = [[0u64; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u64;
        let mut b = 0;
        while b < 8 {
            c = if c & 1 != 0 { (c >> 1) ^ POLY } else { c >> 1 };
            b += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut k = 1;
    while k < 8 {
        let mut i = 0;
        while i < 256 {
            let p = t[k - 1][i];
            t[k][i] = (p >> 8) ^ t[0][(p & 0xff) as usize];
            i += 1;
        }
        k += 1;
    }
    t
}

static T: [[u64; 256]; 8] = make_tables();

fn crc_upd(mut c: u64, data: &[u8]) -> u64 {
    let mut chunks = data.chunks_exact(8);
    for ch in &mut chunks {
        c ^= u64::from_le_bytes([ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7]]);
        c = T[7][(c & 0xff) as usize]
            ^ T[6][((c >> 8) & 0xff) as usize]
            ^ T[5][((c >> 16) & 0xff) as usize]
            ^ T[4][((c >> 24) & 0xff) as usize]
            ^ T[3][((c >> 32) & 0xff) as usize]
            ^ T[2][((c >> 40) & 0xff) as usize]
            ^ T[1][((c >> 48) & 0xff) as usize]
            ^ T[0][(c >> 56) as usize];
    }
    for &b in chunks.remainder() {
        c = T[0][((c ^ b as u64) & 0xff) as usize] ^ (c >> 8);
    }
    c
}

fn crc(data: &[u8]) -> u64 {
    !crc_upd(!0, data)
}

/// crc(key ++ val), identical to the crc of a slot's key | val bytes.
fn kv_crc(key: &[u8], val: &[u8]) -> u64 {
    !crc_upd(crc_upd(!0, key), val)
}

/// crc of a log block: header fields (len, seq) followed by the entries.
fn log_crc(hdr16: &[u8], entries: &[u8]) -> u64 {
    !crc_upd(crc_upd(!0, hdr16), entries)
}

// ---- fast hasher for fixed-size keys ----

#[derive(Default)]
struct KeyHasher(u64);

const HK: u64 = 0x9E37_79B9_7F4A_7C15;

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        let m = (self.0 as u128).wrapping_mul(HK as u128);
        (m as u64) ^ ((m >> 64) as u64)
    }
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for ch in &mut chunks {
            let w = u64::from_le_bytes([ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7]]);
            let m = ((self.0 ^ w) as u128).wrapping_mul(0x2d35_8dcc_aa6c_78a5);
            self.0 = (m as u64) ^ ((m >> 64) as u64);
        }
        for &b in chunks.remainder() {
            self.0 = (self.0 ^ b as u64).rotate_left(8).wrapping_mul(HK);
        }
    }
    fn write_usize(&mut self, _: usize) {}
}

type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<KeyHasher>>;

// ---- region I/O adapters ----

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

struct Layout {
    log: u64,
    area: u64,
    slots: u64,
    total: u64,
}

/// Start of the log area (right after the second checkpoint record's line).
const LOG_START: u64 = 192;

/// Compact layout: the region is kept as small as possible, since some
/// backends pay per-flush costs proportional to the region size. The log only
/// has to hold the largest possible block (one entry per key).
fn layout(max_keys: u64) -> Option<Layout> {
    let area = max_keys
        .checked_mul(E_MAX as u64)?
        .checked_add(LOG_HDR as u64)?;
    let log = LOG_START;
    let slots = log.checked_add(area)?;
    let total = slots.checked_add(max_keys.checked_mul(SLOT as u64)?)?;
    Some(Layout { log, area, slots, total })
}

fn rec_bytes(g: u64) -> [u8; REC_LEN] {
    let mut r = [0u8; REC_LEN];
    r[0..8].copy_from_slice(&REC_MAGIC.to_le_bytes());
    r[8..16].copy_from_slice(&g.to_le_bytes());
    let c = crc(&r[..16]);
    r[16..24].copy_from_slice(&c.to_le_bytes());
    r
}

fn rec_decode(r: &[u8]) -> Option<u64> {
    if u64_at(r, 0) == REC_MAGIC && crc(&r[..16]) == u64_at(r, 16) {
        Some(u64_at(r, 8))
    } else {
        None
    }
}

/// Walks log entries, calling `f(word, entry)` on each; rejects malformed logs.
fn walk(
    entries: &[u8],
    max_keys: u64,
    mut f: impl FnMut(u64, &[u8]) -> Result<(), KvError>,
) -> Result<(), KvError> {
    let mut p = 0;
    while p < entries.len() {
        if entries.len() - p < 8 {
            return Err(KvError::CrcMismatch);
        }
        let w = u64_at(entries, p);
        let n = match w & KIND {
            CRE => E_CRE,
            UPD => E_UPD,
            DEL => E_DEL,
            _ => return Err(KvError::CrcMismatch),
        };
        if w & !KIND >= max_keys || entries.len() - p < n {
            return Err(KvError::CrcMismatch);
        }
        f(w, &entries[p..p + n])?;
        p += n;
    }
    Ok(())
}

/// Applies one log entry to the slot table (idempotent).
fn apply<PM: PmRegion>(pm: &mut PM, slots: u64, w: u64, e: &[u8]) -> Result<(), KvError> {
    let off = slots + (w & !KIND) * SLOT as u64;
    match w & KIND {
        CRE => wr(pm, off, &e[8..]),
        UPD => wr(pm, off + KL as u64, &e[8..]),
        _ => wr(pm, off + KV as u64, &EMPTY.to_le_bytes()),
    }
}

/// Decodes a slot image: Some(key) if live, None if free.
fn decode_slot(s: &[u8]) -> Result<Option<Key>, KvError> {
    let stored = u64_at(s, KV);
    if stored == EMPTY {
        Ok(None)
    } else if crc(&s[..KV]) == stored {
        let mut k: Key = [0u8; KL];
        k.copy_from_slice(&s[..KL]);
        Ok(Some(k))
    } else {
        Err(KvError::CrcMismatch)
    }
}

fn push_cre(buf: &mut Vec<u8>, slot: u64, key: &Key, val: &Val) {
    buf.extend_from_slice(&(slot | CRE).to_le_bytes());
    buf.extend_from_slice(&key[..]);
    buf.extend_from_slice(&val[..]);
    buf.extend_from_slice(&kv_crc(&key[..], &val[..]).to_le_bytes());
}

fn push_upd(buf: &mut Vec<u8>, slot: u64, key: &Key, val: &Val) {
    buf.extend_from_slice(&(slot | UPD).to_le_bytes());
    buf.extend_from_slice(&val[..]);
    buf.extend_from_slice(&kv_crc(&key[..], &val[..]).to_le_bytes());
}

fn push_del(buf: &mut Vec<u8>, slot: u64) {
    buf.extend_from_slice(&(slot | DEL).to_le_bytes());
}

/// Offset of a value record inside a CRE / UPD entry.
const CRE_VAL: usize = 8 + KL;
const UPD_VAL: usize = 8;

/// Writes a block: entries, barrier, header (commit marker), barrier.
fn write_block<PM: PmRegion>(pm: &mut PM, off: u64, blk: &[u8]) -> Result<(), KvError> {
    wr(pm, off + LOG_HDR as u64, &blk[LOG_HDR..])?;
    fl(pm)?;
    wr(pm, off, &blk[..LOG_HDR])?;
    fl(pm)
}

pub struct CandidateFlatKv<PM: PmRegion> {
    pm: PM,
    max_keys: u64,
    slots_off: u64,
    log_off: u64,
    area: usize,
    /// Checkpoint record to overwrite next (never the one holding the max G).
    rec_next: usize,
    /// Sequence number of the next block.
    seq: u64,
    /// Durable key -> (slot index, region offset of its newest value record).
    index: FastMap<Key, (u64, u64)>,
    /// Free slot indices.
    free: Vec<u64>,
    /// Staged (uncommitted) creates/updates.
    pending: FastMap<Key, Val>,
    /// Number of staged keys that are absent from `index`.
    pending_new: usize,
    /// DRAM mirror of the current generation's committed log blocks.
    log: Vec<u8>,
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

    /// Starts a new block at the end of the mirror; returns its offset.
    fn begin_block(&mut self) -> usize {
        let b = self.log.len();
        self.log.resize(b + LOG_HDR, 0);
        b
    }

    /// Applies the current generation to the slot table and starts a new one.
    fn checkpoint(&mut self) -> Result<(), KvError> {
        if self.log.is_empty() {
            return Ok(());
        }
        let (pm, slots, mk) = (&mut self.pm, self.slots_off, self.max_keys);
        let log = &self.log;
        let mut p = 0;
        while p < log.len() {
            let n = u64_at(log, p) as usize;
            walk(&log[p + LOG_HDR..p + LOG_HDR + n], mk, |w, e| apply(pm, slots, w, e))?;
            p += LOG_HDR + n;
        }
        fl(pm)?;
        wr(pm, REC[self.rec_next], &rec_bytes(self.seq))?;
        fl(pm)?;
        self.rec_next ^= 1;
        self.log.clear();
        for v in self.index.values_mut() {
            v.1 = slots + v.0 * SLOT as u64 + KL as u64;
        }
        Ok(())
    }

    /// Durably commits the block started at mirror offset `b` (header space +
    /// entries). Returns the block's final offset (it moves to 0 if the log
    /// had to be checkpointed to make room).
    fn persist(&mut self, mut b: usize) -> Result<usize, KvError> {
        if self.log.len() > self.area {
            let blk = self.log.split_off(b);
            self.checkpoint()?;
            b = 0;
            self.log.extend_from_slice(&blk);
        }
        let n = self.log.len() - b - LOG_HDR;
        {
            let blk = &mut self.log[b..];
            blk[0..8].copy_from_slice(&(n as u64).to_le_bytes());
            blk[8..16].copy_from_slice(&self.seq.to_le_bytes());
            let c = log_crc(&blk[0..16], &blk[LOG_HDR..]);
            blk[16..24].copy_from_slice(&c.to_le_bytes());
        }
        if let Err(e) = write_block(&mut self.pm, self.log_off + b as u64, &self.log[b..]) {
            self.log.truncate(b);
            return Err(e);
        }
        self.seq += 1;
        Ok(b)
    }

    /// Durably applies all staged writes plus an optional delete of a durable key.
    fn commit_with(&mut self, del: Option<Key>) -> Result<(), KvError> {
        if self.pending.is_empty() && del.is_none() {
            return Ok(());
        }
        let b = self.begin_block();
        // (key, slot, value record offset relative to the block start)
        let mut placed: Vec<(Key, u64, usize)> = Vec::with_capacity(self.pending.len());
        let mut next_free = self.free.len();
        for (k, v) in self.pending.iter() {
            let rel = self.log.len() - b;
            match self.index.get(k) {
                Some(&(s, _)) => {
                    push_upd(&mut self.log, s, k, v);
                    placed.push((*k, s, rel + UPD_VAL));
                }
                None => {
                    if next_free == 0 {
                        self.log.truncate(b);
                        return Err(KvError::OutOfSpace);
                    }
                    next_free -= 1;
                    let s = self.free[next_free];
                    push_cre(&mut self.log, s, k, v);
                    placed.push((*k, s, rel + CRE_VAL));
                }
            }
        }
        let del_slot = match del {
            Some(k) => match self.index.get(&k) {
                Some(&(s, _)) => {
                    push_del(&mut self.log, s);
                    Some((k, s))
                }
                None => {
                    self.log.truncate(b);
                    return Err(KvError::KeyNotFound);
                }
            },
            None => None,
        };
        let b = self.persist(b)?;

        let base = self.log_off + b as u64;
        self.free.truncate(next_free);
        for (k, s, rel) in placed {
            self.index.insert(k, (s, base + rel as u64));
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
            .and_then(|l| usize::try_from(l.total).ok())
            .unwrap_or(usize::MAX)
    }

    fn into_pm(mut self) -> PM {
        // Fold the log into the slot table (not required for correctness:
        // the log is replayable), leaving no live log behind.
        let _ = self.checkpoint();
        self.pm
    }

    fn setup(pm: &mut PM, params: &SetupParams) -> Result<(), KvError> {
        let max_keys = params.max_keys as u64;
        let l = layout(max_keys).ok_or(KvError::RegionTooSmall)?;
        if (pm.len() as u64) < l.total {
            return Err(KvError::RegionTooSmall);
        }
        // Invalidate any previous store header first.
        wr(pm, 0, &[0u8; HDR_LEN])?;
        fl(pm)?;
        // Empty slot table.
        let mut empty = [0u8; SLOT];
        empty[KV..].copy_from_slice(&EMPTY.to_le_bytes());
        let mut table = Vec::with_capacity(max_keys as usize * SLOT);
        for _ in 0..max_keys {
            table.extend_from_slice(&empty);
        }
        wr(pm, l.slots, &table)?;
        // Zeroed log area (no stale blocks can ever join a chain) and G = 1.
        wr(pm, l.log, &vec![0u8; l.area as usize])?;
        wr(pm, REC[0], &rec_bytes(1))?;
        wr(pm, REC[1], &rec_bytes(1))?;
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
        if (pm.len() as u64) < LOG_START {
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
        let l = layout(max_keys).ok_or(KvError::CrcMismatch)?;
        if (pm.len() as u64) < l.total {
            return Err(KvError::CrcMismatch);
        }

        // Current generation start: max valid checkpoint record.
        let r0 = rec_decode(&rd(&pm, REC[0], REC_LEN)?);
        let r1 = rec_decode(&rd(&pm, REC[1], REC_LEN)?);
        let (g, rec_next) = match (r0, r1) {
            (Some(a), Some(b)) => {
                if a >= b {
                    (a, 1)
                } else {
                    (b, 0)
                }
            }
            (Some(a), None) => (a, 1),
            (None, Some(b)) => (b, 0),
            (None, None) => return Err(KvError::CrcMismatch),
        };

        // Replay the chain of committed blocks in order (idempotent).
        let area = l.area as usize;
        let mut off = 0usize;
        let mut last: Option<u64> = None;
        while off + LOG_HDR <= area {
            let lh = rd(&pm, l.log + off as u64, LOG_HDR)?;
            let len = u64_at(&lh, 0);
            let seq = u64_at(&lh, 8);
            if len == 0 || len > (area - off - LOG_HDR) as u64 {
                break;
            }
            let seq_ok = match last {
                None => seq >= g,
                Some(p) => p.checked_add(1) == Some(seq),
            };
            if !seq_ok {
                break;
            }
            let entries = rd(&pm, l.log + (off + LOG_HDR) as u64, len as usize)?;
            if log_crc(&lh[0..16], &entries) != u64_at(&lh, 16) {
                break;
            }
            walk(&entries, max_keys, |_, _| Ok(()))?;
            walk(&entries, max_keys, |w, e| apply(&mut pm, l.slots, w, e))?;
            off += LOG_HDR + len as usize;
            last = Some(seq);
        }
        // Persist the replay, then retire the chain with a new generation.
        let (seq, rec_next) = match last {
            Some(p) => {
                fl(&mut pm)?;
                let next = p.wrapping_add(1);
                wr(&mut pm, REC[rec_next], &rec_bytes(next))?;
                fl(&mut pm)?;
                (next, rec_next ^ 1)
            }
            None => (g, rec_next),
        };

        // Rebuild the index from the (fully checksummed) slot table.
        let table = rd(&pm, l.slots, max_keys as usize * SLOT)?;
        let mut index = FastMap::with_capacity_and_hasher(max_keys as usize, Default::default());
        let mut free = Vec::new();
        for (i, s) in table.chunks_exact(SLOT).enumerate() {
            match decode_slot(s)? {
                Some(k) => {
                    let loc = l.slots + (i * SLOT + KL) as u64;
                    if index.insert(k, (i as u64, loc)).is_some() {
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
            slots_off: l.slots,
            log_off: l.log,
            area,
            rec_next,
            seq,
            index,
            free,
            pending: FastMap::default(),
            pending_new: 0,
            log: Vec::with_capacity(area),
        })
    }

    fn read_item(&self, key: &Key) -> Result<Val, KvError> {
        if !self.pending.is_empty() {
            if let Some(v) = self.pending.get(key) {
                return Ok(*v);
            }
        }
        let (_, loc) = *self.index.get(key).ok_or(KvError::KeyNotFound)?;
        let r = rd(&self.pm, loc, VREC)?;
        if kv_crc(&key[..], &r[..VL]) != u64_at(&r, VL) {
            return Err(KvError::CrcMismatch);
        }
        let mut v: Val = [0u8; VL];
        v.copy_from_slice(&r[..VL]);
        Ok(v)
    }

    fn create_item(&mut self, key: Key, val: Val) -> Result<(), KvError> {
        if !self.pending.is_empty() {
            self.stage_create(key, val)?;
            return self.commit_with(None);
        }
        if self.index.contains_key(&key) {
            return Err(KvError::KeyAlreadyExists);
        }
        let slot = match self.free.last() {
            Some(&s) if (self.index.len() as u64) < self.max_keys => s,
            _ => return Err(KvError::OutOfSpace),
        };
        let b = self.begin_block();
        push_cre(&mut self.log, slot, &key, &val);
        let b = self.persist(b)?;
        self.free.pop();
        let loc = self.log_off + (b + LOG_HDR + CRE_VAL) as u64;
        self.index.insert(key, (slot, loc));
        Ok(())
    }

    fn update_item(&mut self, key: Key, val: Val) -> Result<(), KvError> {
        if !self.pending.is_empty() {
            self.stage_update(key, val)?;
            return self.commit_with(None);
        }
        let (slot, _) = *self.index.get(&key).ok_or(KvError::KeyNotFound)?;
        let b = self.begin_block();
        push_upd(&mut self.log, slot, &key, &val);
        let b = self.persist(b)?;
        let loc = self.log_off + (b + LOG_HDR + UPD_VAL) as u64;
        if let Some(e) = self.index.get_mut(&key) {
            e.1 = loc;
        }
        Ok(())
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
