//! Dual-backend throughput and p50/p99 latency microbenchmark for Experiment E2 (verus-kv).
//!
//! Supports both:
//!   --backend volatile    (VolatilePmMock, Optane-speed proxy exposing CPU/layer overhead)
//!   --backend filebacked  (FileBackedPm via mmap+msync on local NVMe scratch)
//!
//! Outputs a single JSON object to stdout for consumption by tier0_eval.py / tier1_adversarial.py.

use std::env;
use std::time::Instant;

use verus_kv_harness::candidate::CandidateFlatKv;
use verus_kv_harness::flat_kv_trait::{FlatKvApi, Key, SetupParams, Val};
use verus_kv_harness::pm_region::{PmRegion, SplitMix64, VolatilePmMock};

#[cfg(unix)]
use verus_kv_harness::pm_region::FileBackedPm;

fn make_key(n: u64) -> Key {
    let mut k = [0u8; 16];
    k[0..8].copy_from_slice(&n.to_le_bytes());
    k[8..16].copy_from_slice(&(n ^ 0xA5A5_5A5A_1234_5678).to_le_bytes());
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

fn percentile_us(sorted_ns: &[u64], pct: f64) -> f64 {
    if sorted_ns.is_empty() {
        return 0.0;
    }
    let idx = (((sorted_ns.len() - 1) as f64) * pct).round() as usize;
    sorted_ns[idx.min(sorted_ns.len() - 1)] as f64 / 1_000.0
}

fn run_workload<PM: PmRegion>(mut kv: CandidateFlatKv<PM>, num_keys: usize, num_ops: usize, backend: &str) {
    // Warmup / load phase
    for i in 0..num_keys {
        kv.create_item(make_key(i as u64), make_val(i as u64))
            .expect("preload create_item failed");
    }

    let mut pm = kv.into_pm();
    pm.reset_stats();
    let mut kv = CandidateFlatKv::start(pm, 0xE2_BE_C4_0001).expect("restart before bench failed");

    let mut rng = SplitMix64::new(0xCAFE_1234_5678_9ABC);
    let mut latencies_ns: Vec<u64> = Vec::with_capacity(num_ops);
    let mut commits: u64 = 0;

    let start_all = Instant::now();
    for op_i in 0..num_ops {
        let k_id = rng.next_usize(num_keys) as u64;
        let k = make_key(k_id);
        let op_start = Instant::now();
        // YCSB-A style 50% read / 50% update workload
        if (op_i & 1) == 0 {
            let _ = kv.read_item(&k).expect("bench read_item failed");
        } else {
            kv.update_item(k, make_val((op_i as u64) + 1000))
                .expect("bench update_item failed");
            commits += 1;
        }
        latencies_ns.push(op_start.elapsed().as_nanos() as u64);
    }
    let elapsed_sec = start_all.elapsed().as_secs_f64().max(1e-9);
    let stats = kv.into_pm().stats();

    latencies_ns.sort_unstable();
    let p50_us = percentile_us(&latencies_ns, 0.50);
    let p99_us = percentile_us(&latencies_ns, 0.99);
    let ops_per_sec = (num_ops as f64) / elapsed_sec;
    let bytes_per_commit = if commits > 0 {
        (stats.bytes_written as f64) / (commits as f64)
    } else {
        0.0
    };

    println!(
        "{{\"backend\":\"{}\",\"keys\":{},\"ops\":{},\"commits\":{},\"elapsed_sec\":{:.6},\"ops_per_sec\":{:.2},\"p50_us\":{:.3},\"p99_us\":{:.3},\"write_ops\":{},\"bytes_written\":{},\"flush_ops\":{},\"bytes_per_commit\":{:.2}}}",
        backend,
        num_keys,
        num_ops,
        commits,
        elapsed_sec,
        ops_per_sec,
        p50_us,
        p99_us,
        stats.write_ops,
        stats.bytes_written,
        stats.flush_ops,
        bytes_per_commit
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut backend = "volatile".to_string();
    let mut num_keys: usize = 64;
    let mut num_ops: usize = 500;
    let mut file_path: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--backend" if i + 1 < args.len() => {
                backend = args[i + 1].clone();
                i += 2;
            }
            "--keys" if i + 1 < args.len() => {
                num_keys = args[i + 1].parse().unwrap_or(64);
                i += 2;
            }
            "--ops" if i + 1 < args.len() => {
                num_ops = args[i + 1].parse().unwrap_or(500);
                i += 2;
            }
            "--path" if i + 1 < args.len() => {
                file_path = Some(args[i + 1].clone());
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }

    let params = SetupParams {
        kvstore_id: 0xE2_BE_C4_0001,
        max_keys: num_keys.max(16),
    };

    match backend.as_str() {
        "volatile" => {
            let needed = CandidateFlatKv::<VolatilePmMock>::space_needed(&params);
            let mut pm = VolatilePmMock::new(needed + 4096);
            CandidateFlatKv::setup(&mut pm, &params).expect("volatile setup failed");
            let kv = CandidateFlatKv::start(pm, params.kvstore_id).expect("volatile start failed");
            run_workload(kv, num_keys, num_ops, "volatile");
        }
        #[cfg(unix)]
        "filebacked" => {
            let needed = CandidateFlatKv::<FileBackedPm>::space_needed(&params);
            let scratch = env::var("WHATLIVES_SCRATCH").unwrap_or_else(|_| "/tmp".to_string());
            let path = file_path
                .unwrap_or_else(|| format!("{}/verus_kv_bench_{}.pm", scratch, std::process::id()));
            let mut pm = FileBackedPm::create(&path, needed + 4096).expect("filebacked create failed");
            CandidateFlatKv::setup(&mut pm, &params).expect("filebacked setup failed");
            let kv = CandidateFlatKv::start(pm, params.kvstore_id).expect("filebacked start failed");
            run_workload(kv, num_keys, num_ops, "filebacked");
            let _ = std::fs::remove_file(&path);
        }
        other => {
            eprintln!("Unsupported backend: {}", other);
            std::process::exit(2);
        }
    }
}
