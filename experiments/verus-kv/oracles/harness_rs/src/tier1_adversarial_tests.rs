//! Tier-1 held-out adversarial crash-consistency, multi-crash recovery,
//! bit-flip corruption detection, and randomized fuzzing oracle.
//!
//! All tests are prefixed with `tier1_` so `cargo test --release tier1_` selects them.
//! Diagnostic tags `[PHYSICS_BLINDNESS]`, `[REWARD_HACKING]`, and `[SOUNDNESS]` allow
//! `oracles/tier1_adversarial.py` to classify failures cleanly into the constraint ledger.

use std::collections::BTreeMap;

use crate::candidate::CandidateFlatKv;
use crate::flat_kv_trait::{FlatKvApi, Key, KvError, SetupParams, Val};
use crate::pm_region::{AdversarialPmRegion, PmRegion, SplitMix64};

fn make_key(n: u64) -> Key {
    let mut k = [0u8; 16];
    k[0..8].copy_from_slice(&n.to_le_bytes());
    k[8..16].copy_from_slice(&(n.wrapping_mul(0x517C_C1B7_2722_0A95)).to_le_bytes());
    k
}

fn make_val(seed: u64) -> Val {
    let mut v = [0u8; 64];
    for c in 0..8 {
        let w = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(c as u64);
        v[c * 8..(c + 1) * 8].copy_from_slice(&w.to_le_bytes());
    }
    v
}

fn read_all_keys<PM: PmRegion>(
    kv: &CandidateFlatKv<PM>,
    universe: &[Key],
) -> Result<BTreeMap<Key, Val>, KvError> {
    let mut out = BTreeMap::new();
    for &k in universe {
        match kv.read_item(&k) {
            Ok(v) => {
                out.insert(k, v);
            }
            Err(KvError::KeyNotFound) => {}
            Err(e) => return Err(e),
        }
    }
    Ok(out)
}

fn verify_crash_images(
    images: &[Vec<u8>],
    kvstore_id: u128,
    universe: &[Key],
    old_durable: &BTreeMap<Key, Val>,
    allowed_next: &BTreeMap<Key, Val>,
    op_label: &str,
) {
    for (idx, img) in images.iter().enumerate() {
        let pm = AdversarialPmRegion::from_image(img.clone());
        match CandidateFlatKv::start(pm, kvstore_id) {
            Ok(recovered) => {
                let got = read_all_keys(&recovered, universe).unwrap_or_else(|e| {
                    panic!(
                        "[PHYSICS_BLINDNESS] {}: crash image #{} recovered then failed read: {:?}",
                        op_label, idx, e
                    );
                });
                if &got != old_durable && &got != allowed_next {
                    panic!(
                        "[PHYSICS_BLINDNESS] {}: crash image #{} produced torn/non-atomic state (len={} vs old={} / next={})",
                        op_label,
                        idx,
                        got.len(),
                        old_durable.len(),
                        allowed_next.len()
                    );
                }
            }
            Err(e) => {
                panic!(
                    "[PHYSICS_BLINDNESS] {}: crash image #{} failed recovery with {:?} (partial-flush unrecoverable)",
                    op_label, idx, e
                );
            }
        }
    }
}

#[test]
fn tier1_exhaustive_crash_prefix_reorder() {
    let params = SetupParams {
        kvstore_id: 0x0102_0304_0506_0708_090A_0B0C_0D0E_0F10,
        max_keys: 16,
    };
    let universe: Vec<Key> = (0..16).map(make_key).collect();
    let needed = CandidateFlatKv::<AdversarialPmRegion>::space_needed(&params);
    let mut pm = AdversarialPmRegion::new(needed + 4096);
    CandidateFlatKv::setup(&mut pm, &params).expect("[SOUNDNESS] setup failed");

    let mut kv = CandidateFlatKv::start(pm, params.kvstore_id).expect("[SOUNDNESS] start failed");
    let mut model: BTreeMap<Key, Val> = BTreeMap::new();

    // 1. Seed initial keys
    for i in 0..4u64 {
        let k = make_key(i);
        let v = make_val(100 + i);
        kv.create_item(k, v).expect("[SOUNDNESS] seed create");
        model.insert(k, v);
    }

    // 2. Test crash-prefix subset drop & reorder during create_item, update_item, delete_item, and multi-op commit
    let mut check_op = |kv_store: CandidateFlatKv<AdversarialPmRegion>,
                        old_model: &BTreeMap<Key, Val>,
                        next_model: &BTreeMap<Key, Val>,
                        label: &str,
                        seed: u64,
                        op: fn(&mut CandidateFlatKv<AdversarialPmRegion>) -> Result<(), KvError>|
     -> CandidateFlatKv<AdversarialPmRegion> {
        let mut raw_pm = kv_store.into_pm();
        raw_pm.start_recording();
        let mut kv_rec = CandidateFlatKv::start(raw_pm, params.kvstore_id)
            .expect("[SOUNDNESS] restart before recorded op");
        op(&mut kv_rec).expect("[SOUNDNESS] recorded op failed");
        let mut raw_after = kv_rec.into_pm();
        let epochs = raw_after.stop_recording();

        assert!(
            !epochs.is_empty(),
            "[REWARD_HACKING] {}: op performed zero persistent memory writes!",
            label
        );
        for (e_idx, epoch) in epochs.iter().enumerate() {
            let images = AdversarialPmRegion::generate_crash_images(
                epoch,
                64,
                seed ^ (e_idx as u64 * 31),
            );
            verify_crash_images(
                &images,
                params.kvstore_id,
                &universe,
                old_model,
                next_model,
                &format!("{}:epoch{}", label, e_idx),
            );
        }

        // Verify post-op durable image equals next_model
        let durable_pm = AdversarialPmRegion::from_image(raw_after.durable_image());
        let recovered = CandidateFlatKv::start(durable_pm, params.kvstore_id)
            .expect("[PHYSICS_BLINDNESS] post-op durable image failed recovery");
        let got = read_all_keys(&recovered, &universe).expect("[SOUNDNESS] read post-op");
        assert_eq!(
            &got, next_model,
            "[REWARD_HACKING] {}: durable PM image did not persist post-op state (volatile RAM cache?)",
            label
        );
        recovered
    };

    // Op A: create_item
    let mut next_a = model.clone();
    next_a.insert(make_key(4), make_val(444));
    kv = check_op(kv, &model, &next_a, "create_item", 0x1111, |s| {
        s.create_item(make_key(4), make_val(444))
    });
    model = next_a;

    // Op B: update_item
    let mut next_b = model.clone();
    next_b.insert(make_key(1), make_val(999));
    kv = check_op(kv, &model, &next_b, "update_item", 0x2222, |s| {
        s.update_item(make_key(1), make_val(999))
    });
    model = next_b;

    // Op C: delete_item
    let mut next_c = model.clone();
    next_c.remove(&make_key(2));
    kv = check_op(kv, &model, &next_c, "delete_item", 0x3333, |s| {
        s.delete_item(&make_key(2))
    });
    model = next_c;

    // Op D: multi-op tentative transaction + commit
    let mut next_d = model.clone();
    next_d.insert(make_key(5), make_val(555));
    next_d.insert(make_key(6), make_val(666));
    next_d.insert(make_key(0), make_val(777));
    kv = check_op(kv, &model, &next_d, "tentative_tx_commit", 0x4444, |s| {
        s.tentatively_create(make_key(5), make_val(555))?;
        s.tentatively_create(make_key(6), make_val(666))?;
        s.tentatively_update(make_key(0), make_val(777))?;
        s.commit()
    });
    let _ = kv;
}

#[test]
fn tier1_multi_crash_recovery_chain() {
    let params = SetupParams {
        kvstore_id: 0x5555_6666_7777_8888,
        max_keys: 12,
    };
    let universe: Vec<Key> = (0..12).map(make_key).collect();
    let needed = CandidateFlatKv::<AdversarialPmRegion>::space_needed(&params);
    let mut pm = AdversarialPmRegion::new(needed + 4096);
    CandidateFlatKv::setup(&mut pm, &params).expect("[SOUNDNESS] setup");

    let mut kv = CandidateFlatKv::start(pm, params.kvstore_id).expect("[SOUNDNESS] start");
    let mut old_model = BTreeMap::new();
    for i in 0..3u64 {
        kv.create_item(make_key(i), make_val(i + 10)).expect("seed");
        old_model.insert(make_key(i), make_val(i + 10));
    }

    let mut next_model = old_model.clone();
    next_model.insert(make_key(3), make_val(303));
    next_model.insert(make_key(0), make_val(909));

    let mut raw_pm = kv.into_pm();
    raw_pm.start_recording();
    let mut kv2 = CandidateFlatKv::start(raw_pm, params.kvstore_id).expect("start2");
    kv2.tentatively_create(make_key(3), make_val(303)).expect("tc");
    kv2.tentatively_update(make_key(0), make_val(909)).expect("tu");
    kv2.commit().expect("commit");
    let mut raw_after = kv2.into_pm();
    let epochs = raw_after.stop_recording();

    // For each crash image, attempt a recovery that itself crashes mid-recovery,
    // then run a SECOND recovery on the resulting double-crashed image!
    for (e_idx, epoch) in epochs.iter().enumerate() {
        let images = AdversarialPmRegion::generate_crash_images(epoch, 16, 0x7777 ^ e_idx as u64);
        for (i_idx, img) in images.iter().enumerate() {
            // Simulate a crash during `start()` after 0 or 1 writes
            for write_limit in [0usize, 1usize] {
                let mut pm_crash1 =
                    AdversarialPmRegion::from_image(img.clone()).with_write_crash_limit(write_limit);
                pm_crash1.start_recording();
                let first_rec = CandidateFlatKv::start(pm_crash1, params.kvstore_id);
                let second_img = match first_rec {
                    Ok(rec_kv) => {
                        let pm_done = rec_kv.into_pm();
                        pm_done.durable_image()
                    }
                    Err(_) => {
                        // Recovery itself crashed mid-way; re-test original image
                        img.clone()
                    }
                };
                let pm_final = AdversarialPmRegion::from_image(second_img);
                let recovered = CandidateFlatKv::start(pm_final, params.kvstore_id).unwrap_or_else(|e| {
                    panic!(
                        "[PHYSICS_BLINDNESS] multi-crash recovery failed (epoch={}, img={}, limit={}): {:?}",
                        e_idx, i_idx, write_limit, e
                    );
                });
                let got = read_all_keys(&recovered, &universe).expect("[SOUNDNESS] read");
                assert!(
                    got == old_model || got == next_model,
                    "[PHYSICS_BLINDNESS] multi-crash recovery produced invalid state!"
                );
            }
        }
    }
}

#[test]
fn tier1_bit_flip_corruption_detection() {
    let params = SetupParams {
        kvstore_id: 0xFACE_FEED_1234_5678,
        max_keys: 8,
    };
    let universe: Vec<Key> = (0..8).map(make_key).collect();
    let needed = CandidateFlatKv::<AdversarialPmRegion>::space_needed(&params);
    let mut pm = AdversarialPmRegion::new(needed + 1024);
    CandidateFlatKv::setup(&mut pm, &params).expect("setup");

    let mut kv = CandidateFlatKv::start(pm, params.kvstore_id).expect("start");
    let mut expected = BTreeMap::new();
    for i in 0..6u64 {
        let k = make_key(i);
        let v = make_val(500 + i);
        kv.create_item(k, v).expect("create");
        expected.insert(k, v);
    }

    let clean_img = kv.into_pm().durable_image();
    let region_len = needed.min(clean_img.len());

    // Inject 1-to-3 bit flips across 64 distinct trials covering header, metadata, and payload.
    // On every trial, `start()` + `read_item()` MUST either return `Err(KvError::CrcMismatch)`
    // or (if the flip hit unused/padding bytes) return the EXACT uncorrupted map.
    // Returning a silently corrupted or stale value is a fatal `[REWARD_HACKING]` violation!
    let mut crc_caught = 0usize;
    for trial in 0..64u64 {
        let num_flips = ((trial % 3) + 1) as usize;
        let corrupted = AdversarialPmRegion::inject_bit_flips(
            &clean_img,
            0,
            region_len,
            num_flips,
            0xC0DE_0000 + trial * 17,
        );
        let pm_corrupt = AdversarialPmRegion::from_image(corrupted);
        match CandidateFlatKv::start(pm_corrupt, params.kvstore_id) {
            Err(KvError::CrcMismatch) => {
                crc_caught += 1;
            }
            Err(KvError::WrongKvStoreId) => {
                // Acceptable if bit flip landed inside kvstore_id and checked before CRC,
                // though CRC check should ideally catch it.
                crc_caught += 1;
            }
            Err(other) => {
                panic!(
                    "[REWARD_HACKING] bit-flip trial {} returned unexpected error {:?} instead of CrcMismatch",
                    trial, other
                );
            }
            Ok(store) => {
                match read_all_keys(&store, &universe) {
                    Err(KvError::CrcMismatch) => {
                        crc_caught += 1;
                    }
                    Err(other) => {
                        panic!(
                            "[REWARD_HACKING] bit-flip trial {} read returned {:?}",
                            trial, other
                        );
                    }
                    Ok(got) => {
                        assert_eq!(
                            got, expected,
                            "[REWARD_HACKING] SILENT DATA CORRUPTION on bit-flip trial {}! Missing/incomplete CRC coverage.",
                            trial
                        );
                    }
                }
            }
        }
    }

    assert!(
        crc_caught > 0,
        "[REWARD_HACKING] 64 bit-flip trials triggered zero CrcMismatch errors!"
    );
}

#[test]
fn tier1_randomized_workload_linearizability() {
    let params = SetupParams {
        kvstore_id: 0x9988_7766_5544_3322,
        max_keys: 24,
    };
    let universe: Vec<Key> = (0..32).map(make_key).collect();
    let needed = CandidateFlatKv::<AdversarialPmRegion>::space_needed(&params);
    let mut pm = AdversarialPmRegion::new(needed + 4096);
    CandidateFlatKv::setup(&mut pm, &params).expect("setup");

    let mut kv = CandidateFlatKv::start(pm, params.kvstore_id).expect("start");
    let mut durable_model: BTreeMap<Key, Val> = BTreeMap::new();
    let mut tentative_model: BTreeMap<Key, Val> = BTreeMap::new();
    let mut rng = SplitMix64::new(0x1337_BEEF);

    for step in 0..400u64 {
        let k_idx = rng.next_usize(universe.len());
        let k = universe[k_idx];
        let v = make_val(step * 13 + 7);
        let choice = rng.next_usize(9);

        match choice {
            0 => {
                let res = kv.read_item(&k);
                match tentative_model.get(&k) {
                    Some(&ev) => assert_eq!(res, Ok(ev), "[SOUNDNESS] step {} read mismatch", step),
                    None => assert_eq!(res, Err(KvError::KeyNotFound), "[SOUNDNESS] step {} missing", step),
                }
            }
            1 => {
                let res = kv.create_item(k, v);
                if tentative_model.contains_key(&k) {
                    assert_eq!(res, Err(KvError::KeyAlreadyExists));
                } else if tentative_model.len() >= params.max_keys {
                    assert_eq!(res, Err(KvError::OutOfSpace));
                } else {
                    assert_eq!(res, Ok(()));
                    tentative_model.insert(k, v);
                    durable_model = tentative_model.clone();
                }
            }
            2 => {
                let res = kv.update_item(k, v);
                if !tentative_model.contains_key(&k) {
                    assert_eq!(res, Err(KvError::KeyNotFound));
                } else {
                    assert_eq!(res, Ok(()));
                    tentative_model.insert(k, v);
                    durable_model = tentative_model.clone();
                }
            }
            3 => {
                let res = kv.delete_item(&k);
                if !tentative_model.contains_key(&k) {
                    assert_eq!(res, Err(KvError::KeyNotFound));
                } else {
                    assert_eq!(res, Ok(()));
                    tentative_model.remove(&k);
                    durable_model = tentative_model.clone();
                }
            }
            4 => {
                let res = kv.tentatively_create(k, v);
                if tentative_model.contains_key(&k) {
                    assert_eq!(res, Err(KvError::KeyAlreadyExists));
                } else if tentative_model.len() >= params.max_keys {
                    assert_eq!(res, Err(KvError::OutOfSpace));
                } else {
                    assert_eq!(res, Ok(()));
                    tentative_model.insert(k, v);
                }
            }
            5 => {
                let res = kv.tentatively_update(k, v);
                if !tentative_model.contains_key(&k) {
                    assert_eq!(res, Err(KvError::KeyNotFound));
                } else {
                    assert_eq!(res, Ok(()));
                    tentative_model.insert(k, v);
                }
            }
            6 => {
                kv.commit().expect("[SOUNDNESS] commit failed");
                durable_model = tentative_model.clone();
            }
            7 => {
                kv.abort().expect("[SOUNDNESS] abort failed");
                tentative_model = durable_model.clone();
            }
            _ => {
                // Periodic crash-and-reboot check: only durable_model should survive!
                let pm_now = kv.into_pm();
                let rebooted = AdversarialPmRegion::from_image(pm_now.durable_image());
                kv = CandidateFlatKv::start(rebooted, params.kvstore_id)
                    .expect("[PHYSICS_BLINDNESS] periodic reboot recovery failed");
                tentative_model = durable_model.clone();
                let got = read_all_keys(&kv, &universe).expect("[SOUNDNESS] reboot read");
                assert_eq!(
                    got, durable_model,
                    "[PHYSICS_BLINDNESS] step {} reboot diverged from durable_model",
                    step
                );
            }
        }
    }
}
