//! Tier-0 fast in-loop correctness & basic crash-replay tests.
//!
//! All tests are prefixed with `tier0_` so `cargo test tier0_` selects them cleanly.

use crate::candidate::CandidateFlatKv;
use crate::flat_kv_trait::{FlatKvApi, Key, KvError, SetupParams, Val};
use crate::pm_region::{PmRegion, VolatilePmMock};

fn make_key(n: u64) -> Key {
    let mut k = [0u8; 16];
    k[0..8].copy_from_slice(&n.to_le_bytes());
    k[8..16].copy_from_slice(&(n ^ 0xA5A5_5A5A_1234_5678).to_le_bytes());
    k
}

fn make_val(seed: u64) -> Val {
    let mut v = [0u8; 64];
    for chunk in 0..8 {
        let word = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(chunk as u64);
        v[chunk * 8..(chunk + 1) * 8].copy_from_slice(&word.to_le_bytes());
    }
    v
}

#[test]
fn tier0_crud_and_error_codes() {
    let params = SetupParams {
        kvstore_id: 0xDEAD_BEEF_CAFE_BABE_0001,
        max_keys: 8,
    };
    let needed = CandidateFlatKv::<VolatilePmMock>::space_needed(&params);

    // RegionTooSmall check
    if needed > 64 {
        let mut tiny = VolatilePmMock::new(64);
        assert_eq!(
            CandidateFlatKv::setup(&mut tiny, &params),
            Err(KvError::RegionTooSmall)
        );
    }

    let mut pm = VolatilePmMock::new(needed + 4096);
    CandidateFlatKv::setup(&mut pm, &params).expect("setup failed");
    assert!(pm.stats().flush_ops >= 1, "setup must flush to PM");

    // WrongKvStoreId check
    let bad = CandidateFlatKv::start(pm.clone(), params.kvstore_id + 1);
    assert!(matches!(bad, Err(KvError::WrongKvStoreId) | Err(KvError::CrcMismatch)));

    let mut kv = CandidateFlatKv::start(pm, params.kvstore_id).expect("start failed");

    // Create, read, duplicate create
    let k1 = make_key(1);
    let v1 = make_val(101);
    assert_eq!(kv.read_item(&k1), Err(KvError::KeyNotFound));
    kv.create_item(k1, v1).expect("create k1");
    assert_eq!(kv.read_item(&k1), Ok(v1));
    assert_eq!(kv.create_item(k1, v1), Err(KvError::KeyAlreadyExists));

    // Update existing vs missing
    let v1b = make_val(102);
    kv.update_item(k1, v1b).expect("update k1");
    assert_eq!(kv.read_item(&k1), Ok(v1b));
    assert_eq!(kv.update_item(make_key(999), v1b), Err(KvError::KeyNotFound));

    // Fill to max_keys and test OutOfSpace
    for i in 2..=8 {
        kv.create_item(make_key(i), make_val(i * 10)).expect("fill create");
    }
    assert_eq!(
        kv.create_item(make_key(9), make_val(90)),
        Err(KvError::OutOfSpace)
    );

    // Delete & re-insert
    kv.delete_item(&k1).expect("delete k1");
    assert_eq!(kv.read_item(&k1), Err(KvError::KeyNotFound));
    assert_eq!(kv.delete_item(&k1), Err(KvError::KeyNotFound));
    kv.create_item(make_key(9), make_val(90)).expect("create after delete");
    assert_eq!(kv.read_item(&make_key(9)), Ok(make_val(90)));
}

#[test]
fn tier0_tentative_commit_abort_and_clean_restart() {
    let params = SetupParams {
        kvstore_id: 0x1122_3344_5566_7788,
        max_keys: 16,
    };
    let needed = CandidateFlatKv::<VolatilePmMock>::space_needed(&params);
    let mut pm = VolatilePmMock::new(needed + 4096);
    CandidateFlatKv::setup(&mut pm, &params).expect("setup failed");
    let mut kv = CandidateFlatKv::start(pm, params.kvstore_id).expect("start failed");

    kv.create_item(make_key(1), make_val(1)).expect("seed k1");

    // Tentative mutations visible to read_item before commit
    kv.tentatively_create(make_key(2), make_val(2)).expect("tcreate k2");
    kv.tentatively_update(make_key(1), make_val(11)).expect("tupdate k1");
    assert_eq!(kv.read_item(&make_key(1)), Ok(make_val(11)));
    assert_eq!(kv.read_item(&make_key(2)), Ok(make_val(2)));

    // Abort reverts tentative changes
    kv.abort().expect("abort");
    assert_eq!(kv.read_item(&make_key(1)), Ok(make_val(1)));
    assert_eq!(kv.read_item(&make_key(2)), Err(KvError::KeyNotFound));

    // Re-apply tentatively and commit
    kv.tentatively_create(make_key(2), make_val(22)).expect("tcreate k2 again");
    kv.tentatively_update(make_key(1), make_val(111)).expect("tupdate k1 again");
    kv.commit().expect("commit");

    // Stage uncommitted change, then simulate clean power-off reboot (durable image only)
    kv.tentatively_create(make_key(3), make_val(33)).expect("tcreate k3 uncommitted");
    assert_eq!(kv.read_item(&make_key(3)), Ok(make_val(33)));

    let pm_after = kv.into_pm();
    let reboot_pm = pm_after.reboot_durable();
    let kv2 = CandidateFlatKv::start(reboot_pm, params.kvstore_id).expect("restart failed");
    assert_eq!(kv2.read_item(&make_key(1)), Ok(make_val(111)));
    assert_eq!(kv2.read_item(&make_key(2)), Ok(make_val(22)));
    assert_eq!(kv2.read_item(&make_key(3)), Err(KvError::KeyNotFound));
}

#[cfg(unix)]
#[test]
fn tier0_filebacked_mmap_persistence() {
    use crate::pm_region::FileBackedPm;

    let params = SetupParams {
        kvstore_id: 0xAAAA_BBBB_CCCC_DDDD,
        max_keys: 16,
    };
    let needed = CandidateFlatKv::<FileBackedPm>::space_needed(&params);
    let tmp_dir = std::env::var("WHATLIVES_SCRATCH").unwrap_or_else(|_| "/tmp".to_string());
    let path = format!("{}/verus_kv_tier0_mmap_{}.pm", tmp_dir, std::process::id());

    {
        let mut pm = FileBackedPm::create(&path, needed + 4096).expect("create mmap pm");
        CandidateFlatKv::setup(&mut pm, &params).expect("setup mmap");
        let mut kv = CandidateFlatKv::start(pm, params.kvstore_id).expect("start mmap");
        kv.create_item(make_key(7), make_val(77)).expect("create k7");
        kv.tentatively_create(make_key(8), make_val(88)).expect("tcreate k8");
        kv.commit().expect("commit mmap");
    }

    {
        let pm = FileBackedPm::open(&path).expect("reopen mmap pm");
        let kv = CandidateFlatKv::start(pm, params.kvstore_id).expect("recover mmap");
        assert_eq!(kv.read_item(&make_key(7)), Ok(make_val(77)));
        assert_eq!(kv.read_item(&make_key(8)), Ok(make_val(88)));
    }

    let _ = std::fs::remove_file(&path);
}
