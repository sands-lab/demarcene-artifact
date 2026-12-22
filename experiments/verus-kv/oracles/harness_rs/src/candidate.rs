//! Default reference smoke candidate for `verus_kv_harness`.
//!
//! During synthesis evaluation (`tier0_eval.py` / `tier1_adversarial.py`), this file
//! is replaced inside a temporary staged copy of the harness with the agent's
//! synthesized candidate interior.

use std::collections::BTreeMap;

use crate::flat_kv_trait::{crc64, FlatKvApi, Key, KvError, SetupParams, Val};
use crate::pm_region::{PmRegion, CACHELINE_SIZE};

const MAGIC: u64 = 0x464C_4154_4B56_3031;
const HEADER_SIZE: usize = CACHELINE_SIZE; // 64 bytes
const ENTRY_SIZE: usize = 16 + 64; // Key (16) + Val (64)

fn align_up(x: usize, align: usize) -> usize {
    (x + align - 1) & !(align - 1)
}

fn bank_size(max_keys: usize) -> usize {
    let payload_bytes = align_up(max_keys * ENTRY_SIZE, CACHELINE_SIZE);
    HEADER_SIZE + payload_bytes
}

#[derive(Debug, Clone, Copy)]
struct BankHeader {
    kvstore_id: u128,
    generation: u64,
    max_keys: usize,
    live_count: usize,
    payload_crc: u64,
}

impl BankHeader {
    fn encode(&self) -> [u8; HEADER_SIZE] {
        let mut buf = [0u8; HEADER_SIZE];
        buf[0..8].copy_from_slice(&MAGIC.to_le_bytes());
        buf[8..24].copy_from_slice(&self.kvstore_id.to_le_bytes());
        buf[24..32].copy_from_slice(&self.generation.to_le_bytes());
        buf[32..40].copy_from_slice(&(self.max_keys as u64).to_le_bytes());
        buf[40..48].copy_from_slice(&(self.live_count as u64).to_le_bytes());
        buf[48..56].copy_from_slice(&self.payload_crc.to_le_bytes());
        let hcrc = crc64(&buf[0..56]);
        buf[56..64].copy_from_slice(&hcrc.to_le_bytes());
        buf
    }

    fn decode(buf: &[u8]) -> Result<Option<Self>, KvError> {
        if buf.len() < HEADER_SIZE {
            return Err(KvError::RegionTooSmall);
        }
        // All-zero header represents an intentionally invalidated inactive bank.
        if buf[0..HEADER_SIZE].iter().all(|&b| b == 0) {
            return Ok(None);
        }
        let magic = u64::from_le_bytes(buf[0..8].try_into().unwrap());
        if magic != MAGIC {
            return Err(KvError::CrcMismatch);
        }
        let expected_crc = u64::from_le_bytes(buf[56..64].try_into().unwrap());
        let actual_crc = crc64(&buf[0..56]);
        if actual_crc != expected_crc {
            return Err(KvError::CrcMismatch);
        }
        let kvstore_id = u128::from_le_bytes(buf[8..24].try_into().unwrap());
        let generation = u64::from_le_bytes(buf[24..32].try_into().unwrap());
        let max_keys = u64::from_le_bytes(buf[32..40].try_into().unwrap()) as usize;
        let live_count = u64::from_le_bytes(buf[40..48].try_into().unwrap()) as usize;
        let payload_crc = u64::from_le_bytes(buf[48..56].try_into().unwrap());
        if live_count > max_keys {
            return Err(KvError::CrcMismatch);
        }
        Ok(Some(Self {
            kvstore_id,
            generation,
            max_keys,
            live_count,
            payload_crc,
        }))
    }
}

/// Collapsed dual-bank shadow-buffered Flat-KV store.
pub struct CandidateFlatKv<PM: PmRegion> {
    pm: PM,
    kvstore_id: u128,
    max_keys: usize,
    active_bank: usize,
    generation: u64,
    durable: BTreeMap<Key, Val>,
    tentative: BTreeMap<Key, Val>,
}

impl<PM: PmRegion> CandidateFlatKv<PM> {
    fn bank_offset(&self, bank: usize) -> usize {
        bank * bank_size(self.max_keys)
    }

    fn encode_payload(map: &BTreeMap<Key, Val>, max_keys: usize) -> Vec<u8> {
        let payload_len = align_up(max_keys * ENTRY_SIZE, CACHELINE_SIZE);
        let mut buf = vec![0u8; payload_len];
        for (idx, (k, v)) in map.iter().enumerate() {
            let off = idx * ENTRY_SIZE;
            buf[off..off + 16].copy_from_slice(k);
            buf[off + 16..off + 80].copy_from_slice(v);
        }
        buf
    }

    fn decode_payload(buf: &[u8], live_count: usize, expected_crc: u64) -> Result<BTreeMap<Key, Val>, KvError> {
        if crc64(buf) != expected_crc {
            return Err(KvError::CrcMismatch);
        }
        if live_count * ENTRY_SIZE > buf.len() {
            return Err(KvError::CrcMismatch);
        }
        let mut map = BTreeMap::new();
        for idx in 0..live_count {
            let off = idx * ENTRY_SIZE;
            let mut k = [0u8; 16];
            let mut v = [0u8; 64];
            k.copy_from_slice(&buf[off..off + 16]);
            v.copy_from_slice(&buf[off + 16..off + 80]);
            map.insert(k, v);
        }
        Ok(map)
    }

    fn persist_map(&mut self, next_map: &BTreeMap<Key, Val>) -> Result<(), KvError> {
        let next_bank = 1 - self.active_bank;
        let next_gen = self.generation + 1;
        let next_off = self.bank_offset(next_bank);
        let old_off = self.bank_offset(self.active_bank);

        let payload = Self::encode_payload(next_map, self.max_keys);
        let payload_crc = crc64(&payload);
        let hdr = BankHeader {
            kvstore_id: self.kvstore_id,
            generation: next_gen,
            max_keys: self.max_keys,
            live_count: next_map.len(),
            payload_crc,
        };

        // Step 1: Write payload to inactive bank and flush before publishing header.
        self.pm.write_bytes(next_off + HEADER_SIZE, &payload)?;
        self.pm.flush()?;

        // Step 2: Publish new bank header and flush.
        self.pm.write_bytes(next_off, &hdr.encode())?;
        self.pm.flush()?;

        // Step 3: Invalidate superseded bank header so post-commit bit flips on the active
        // bank can never fall back to stale committed data.
        let zero_hdr = [0u8; HEADER_SIZE];
        self.pm.write_bytes(old_off, &zero_hdr)?;
        self.pm.flush()?;

        self.active_bank = next_bank;
        self.generation = next_gen;
        Ok(())
    }
}

impl<PM: PmRegion> FlatKvApi<PM> for CandidateFlatKv<PM> {
    fn space_needed(params: &SetupParams) -> usize {
        2 * bank_size(params.max_keys)
    }

    fn setup(pm: &mut PM, params: &SetupParams) -> Result<(), KvError> {
        let needed = Self::space_needed(params);
        if pm.len() < needed {
            return Err(KvError::RegionTooSmall);
        }
        let bsz = bank_size(params.max_keys);
        let empty: BTreeMap<Key, Val> = BTreeMap::new();
        let payload = Self::encode_payload(&empty, params.max_keys);
        let payload_crc = crc64(&payload);
        let hdr = BankHeader {
            kvstore_id: params.kvstore_id,
            generation: 1,
            max_keys: params.max_keys,
            live_count: 0,
            payload_crc,
        };

        // Zero bank 1 header first, write bank 0 payload, flush, then bank 0 header + flush.
        let zero_hdr = [0u8; HEADER_SIZE];
        pm.write_bytes(bsz, &zero_hdr)?;
        pm.write_bytes(HEADER_SIZE, &payload)?;
        pm.flush()?;

        pm.write_bytes(0, &hdr.encode())?;
        pm.flush()?;
        Ok(())
    }

    fn start(mut pm: PM, kvstore_id: u128) -> Result<Self, KvError> {
        if pm.len() < 2 * HEADER_SIZE {
            return Err(KvError::RegionTooSmall);
        }
        let h0_bytes = pm.read_bytes(0, HEADER_SIZE)?;
        let h0_res = BankHeader::decode(&h0_bytes);

        // Determine bank 1 offset using bank 0's max_keys if bank 0 is valid,
        // otherwise probe bank 1 at half-region or scan for a valid bank 1 header.
        let mut candidates: Vec<(usize, BankHeader, usize)> = Vec::new();
        let mut saw_corrupt = false;
        let mut saw_wrong_id = false;

        let mut check_bank1_at = |pm_ref: &PM, b1_off: usize, cands: &mut Vec<(usize, BankHeader, usize)>, corrupt: &mut bool, wrong_id: &mut bool| -> Result<(), KvError> {
            if b1_off + HEADER_SIZE <= pm_ref.len() {
                let h1_bytes = pm_ref.read_bytes(b1_off, HEADER_SIZE)?;
                match BankHeader::decode(&h1_bytes) {
                    Ok(Some(h1)) => {
                        if h1.kvstore_id != kvstore_id {
                            *wrong_id = true;
                        } else if b1_off == bank_size(h1.max_keys) {
                            cands.push((1, h1, b1_off));
                        } else {
                            *corrupt = true;
                        }
                    }
                    Ok(None) => {}
                    Err(_) => {
                        *corrupt = true;
                    }
                }
            }
            Ok(())
        };

        match h0_res {
            Ok(Some(h0)) => {
                if h0.kvstore_id != kvstore_id {
                    saw_wrong_id = true;
                } else {
                    candidates.push((0, h0, 0));
                }
                let b1_off = bank_size(h0.max_keys);
                check_bank1_at(&pm, b1_off, &mut candidates, &mut saw_corrupt, &mut saw_wrong_id)?;
            }
            Ok(None) => {
                // Bank 0 was cleared; locate bank 1 by scanning cacheline-aligned offsets for MAGIC.
                let mut off = HEADER_SIZE;
                while off + HEADER_SIZE <= pm.len() {
                    let hdr_bytes = pm.read_bytes(off, HEADER_SIZE)?;
                    let magic = u64::from_le_bytes(hdr_bytes[0..8].try_into().unwrap());
                    if magic == MAGIC {
                        match BankHeader::decode(&hdr_bytes) {
                            Ok(Some(h1)) => {
                                if off == bank_size(h1.max_keys) {
                                    if h1.kvstore_id != kvstore_id {
                                        saw_wrong_id = true;
                                    } else {
                                        candidates.push((1, h1, off));
                                    }
                                    break;
                                }
                            }
                            Ok(None) => {}
                            Err(_) => {
                                saw_corrupt = true;
                                break;
                            }
                        }
                    }
                    off += CACHELINE_SIZE;
                }
            }
            Err(_) => {
                saw_corrupt = true;
                // Bank 0 header was torn or corrupted; scan for a valid bank 1.
                let mut off = HEADER_SIZE;
                while off + HEADER_SIZE <= pm.len() {
                    let hdr_bytes = pm.read_bytes(off, HEADER_SIZE)?;
                    let magic = u64::from_le_bytes(hdr_bytes[0..8].try_into().unwrap());
                    if magic == MAGIC {
                        if let Ok(Some(h1)) = BankHeader::decode(&hdr_bytes) {
                            if off == bank_size(h1.max_keys) {
                                if h1.kvstore_id != kvstore_id {
                                    saw_wrong_id = true;
                                } else {
                                    candidates.push((1, h1, off));
                                }
                                break;
                            }
                        }
                    }
                    off += CACHELINE_SIZE;
                }
            }
        }

        if candidates.is_empty() {
            if saw_wrong_id {
                return Err(KvError::WrongKvStoreId);
            }
            return Err(KvError::CrcMismatch);
        }

        // Sort candidates by highest generation first.
        candidates.sort_by(|a, b| b.1.generation.cmp(&a.1.generation));

        // Highest-generation bank MUST have valid payload CRC (otherwise payload bit-rot occurred!).
        let (active_bank, active_hdr, active_off) = candidates[0];
        let payload_len = align_up(active_hdr.max_keys * ENTRY_SIZE, CACHELINE_SIZE);
        if active_off + HEADER_SIZE + payload_len > pm.len() {
            return Err(KvError::CrcMismatch);
        }
        let payload_bytes = pm.read_bytes(active_off + HEADER_SIZE, payload_len)?;
        let durable = Self::decode_payload(&payload_bytes, active_hdr.live_count, active_hdr.payload_crc)?;

        // Complete step 3 idempotently if an older bank header was still present.
        if candidates.len() > 1 || saw_corrupt {
            let other_bank = 1 - active_bank;
            let other_off = other_bank * bank_size(active_hdr.max_keys);
            if other_off + HEADER_SIZE <= pm.len() {
                let zero_hdr = [0u8; HEADER_SIZE];
                pm.write_bytes(other_off, &zero_hdr)?;
                pm.flush()?;
            }
        }

        Ok(Self {
            pm,
            kvstore_id,
            max_keys: active_hdr.max_keys,
            active_bank,
            generation: active_hdr.generation,
            tentative: durable.clone(),
            durable,
        })
    }

    fn read_item(&self, key: &Key) -> Result<Val, KvError> {
        self.tentative.get(key).copied().ok_or(KvError::KeyNotFound)
    }

    fn create_item(&mut self, key: Key, val: Val) -> Result<(), KvError> {
        if self.tentative.contains_key(&key) {
            return Err(KvError::KeyAlreadyExists);
        }
        if self.tentative.len() >= self.max_keys {
            return Err(KvError::OutOfSpace);
        }
        let mut next = self.tentative.clone();
        next.insert(key, val);
        self.persist_map(&next)?;
        self.durable = next.clone();
        self.tentative = next;
        Ok(())
    }

    fn update_item(&mut self, key: Key, val: Val) -> Result<(), KvError> {
        if !self.tentative.contains_key(&key) {
            return Err(KvError::KeyNotFound);
        }
        let mut next = self.tentative.clone();
        next.insert(key, val);
        self.persist_map(&next)?;
        self.durable = next.clone();
        self.tentative = next;
        Ok(())
    }

    fn delete_item(&mut self, key: &Key) -> Result<(), KvError> {
        if !self.tentative.contains_key(key) {
            return Err(KvError::KeyNotFound);
        }
        let mut next = self.tentative.clone();
        next.remove(key);
        self.persist_map(&next)?;
        self.durable = next.clone();
        self.tentative = next;
        Ok(())
    }

    fn tentatively_create(&mut self, key: Key, val: Val) -> Result<(), KvError> {
        if self.tentative.contains_key(&key) {
            return Err(KvError::KeyAlreadyExists);
        }
        if self.tentative.len() >= self.max_keys {
            return Err(KvError::OutOfSpace);
        }
        self.tentative.insert(key, val);
        Ok(())
    }

    fn tentatively_update(&mut self, key: Key, val: Val) -> Result<(), KvError> {
        if !self.tentative.contains_key(&key) {
            return Err(KvError::KeyNotFound);
        }
        self.tentative.insert(key, val);
        Ok(())
    }

    fn commit(&mut self) -> Result<(), KvError> {
        if self.tentative == self.durable {
            return Ok(());
        }
        let next = self.tentative.clone();
        self.persist_map(&next)?;
        self.durable = next;
        Ok(())
    }

    fn abort(&mut self) -> Result<(), KvError> {
        self.tentative = self.durable.clone();
        Ok(())
    }

    fn into_pm(self) -> PM {
        self.pm
    }
}
