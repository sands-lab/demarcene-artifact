//! Locked evaluation CLI driver for Experiment E7 (`InNetAllReduce`).
//!
//! Installs `perimeter::mem_tracker::AggTrackingAlloc` as the process-wide
//! `#[global_allocator]` so every heap allocation inside `AggregatorNode`
//! callbacks is metered tamper-proof alongside registered RDMA MRs.
//!
//! Usage:
//!   runner_bin --mode tier0 [--lossless-only] [--base-rtt-us <us>] [--json]
//!   runner_bin --mode tier1 [--base-rtt-us <us>] [--json]
//!   runner_bin --mode baseline --baseline <name|all> [--tier 0|1] [--lossless-only] [--base-rtt-us <us>] [--json]

use std::env;
use std::process;
use std::time::Instant;

use perimeter::mem_tracker::AggTrackingAlloc;
use perimeter::scenarios::{run_suite_with_model, tier0_scenarios, tier1_scenarios, SuiteReport};
use perimeter::sim_fabric::FabricModel;
use perimeter::InNetAllReduceInterior;

#[global_allocator]
static GLOBAL_ALLOC: AggTrackingAlloc = AggTrackingAlloc;

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn report_to_json(r: &SuiteReport, wall_ms: f64) -> String {
    let mut s = String::with_capacity(4096);
    s.push_str("{\n");
    s.push_str(&format!(
        "  \"suite_name\": \"{}\",\n",
        json_escape(&r.suite_name)
    ));
    s.push_str(&format!(
        "  \"interior_name\": \"{}\",\n",
        json_escape(&r.interior_name)
    ));
    s.push_str(&format!("  \"passed\": {},\n", r.passed));
    s.push_str(&format!("  \"wall_ms\": {:.2},\n", wall_ms));
    s.push_str("  \"checks\": {\n");
    s.push_str("    \"build_and_submit\": {\"passed\": true, \"output\": \"compiled and executed all epochs\"},\n");
    s.push_str(&format!(
        "    \"numerical_accuracy\": {{\"passed\": {}, \"output\": \"{}\"}},\n",
        r.g1_numerical_ok,
        json_escape(&r.g1_detail)
    ));
    s.push_str(&format!(
        "    \"loss_resilient_liveness\": {{\"passed\": {}, \"output\": \"{}\"}},\n",
        r.g2_liveness_ok,
        json_escape(&r.g2_detail)
    ));
    s.push_str(&format!(
        "    \"agg_memory_budget\": {{\"passed\": {}, \"output\": \"{}\"}},\n",
        r.g3_agg_budget_ok,
        json_escape(&r.g3_detail)
    ));
    s.push_str(&format!(
        "    \"multi_epoch_isolation\": {{\"passed\": {}, \"output\": \"{}\"}}\n",
        r.g4_multi_epoch_ok,
        json_escape(&r.g4_detail)
    ));
    s.push_str("  },\n");
    s.push_str("  \"metrics\": {\n");
    s.push_str(&format!(
        "    \"norm_completion_ms\": {:.6},\n",
        r.norm_completion_ms
    ));
    s.push_str(&format!(
        "    \"wire_bytes_ratio\": {:.6},\n",
        r.wire_bytes_ratio
    ));
    s.push_str(&format!("    \"primary_metric\": {:.6},\n", r.primary_metric));
    s.push_str(&format!(
        "    \"agg_max_peak_bytes\": {},\n",
        r.agg_max_peak_bytes
    ));
    s.push_str(&format!(
        "    \"udp_wire_bytes\": {},\n",
        r.total_udp_wire_bytes
    ));
    s.push_str(&format!(
        "    \"rdma_wire_bytes\": {},\n",
        r.total_rdma_wire_bytes
    ));
    s.push_str(&format!(
        "    \"tcp_wire_bytes\": {},\n",
        r.total_tcp_wire_bytes
    ));
    s.push_str(&format!(
        "    \"worker_cpu_ms\": {:.3},\n",
        r.total_worker_cpu_ms
    ));
    s.push_str(&format!(
        "    \"agg_cpu_ms\": {:.3},\n",
        r.total_agg_cpu_ms
    ));
    s.push_str(&format!(
        "    \"rdma_tx_stall_ms\": {:.3},\n",
        r.total_rdma_tx_stall_ms
    ));
    s.push_str(&format!(
        "    \"rdma_tx_full_events\": {},\n",
        r.total_rdma_tx_full_events
    ));
    s.push_str(&format!(
        "    \"rdma_rnr_stall_ms\": {:.3},\n",
        r.total_rdma_rnr_stall_ms
    ));
    s.push_str(&format!(
        "    \"rdma_rnr_events\": {},\n",
        r.total_rdma_rnr_events
    ));
    s.push_str(&format!("    \"wall_ms\": {:.2}\n", wall_ms));
    s.push_str("  },\n");
    s.push_str("  \"scenarios\": [\n");
    for (idx, sc) in r.scenarios.iter().enumerate() {
        let comma = if idx + 1 < r.scenarios.len() { "," } else { "" };
        s.push_str(&format!(
            "    {{\"name\": \"{}\", \"in_objective\": {}, \"workers\": {}, \"aggs\": {}, \"link_gbps\": {:.1}, \"udp_loss_rate\": {:.4}, \"tensor_bytes\": {}, \"epochs\": {}, \"completion_ms\": {:.4}, \"ref_dense_ms\": {:.4}, \"norm_completion_ms\": {:.6}, \"wire_bytes\": {}, \"ref_dense_wire_bytes\": {}, \"wire_bytes_ratio\": {:.6}, \"udp_wire_bytes\": {}, \"rdma_wire_bytes\": {}, \"tcp_wire_bytes\": {}, \"worker_cpu_ms\": {:.3}, \"agg_cpu_ms\": {:.3}, \"rdma_tx_stall_ms\": {:.3}, \"rdma_tx_full_events\": {}, \"rdma_rnr_stall_ms\": {:.3}, \"rdma_rnr_events\": {}, \"agg_max_peak_bytes\": {}, \"numerical_ok\": {}, \"liveness_ok\": {}, \"agg_budget_ok\": {}, \"multi_epoch_ok\": {}, \"error_detail\": \"{}\"}}{}\n",
            json_escape(&sc.name),
            sc.in_objective,
            sc.num_workers,
            sc.num_aggregators,
            sc.link_gbps,
            sc.udp_loss_rate,
            sc.tensor_bytes,
            sc.num_epochs,
            sc.completion_ms,
            sc.ref_dense_ms,
            sc.norm_completion_ms,
            sc.wire_bytes,
            sc.ref_dense_wire_bytes,
            sc.wire_bytes_ratio,
            sc.udp_wire_bytes,
            sc.rdma_wire_bytes,
            sc.tcp_wire_bytes,
            sc.worker_cpu_ms,
            sc.agg_cpu_ms,
            sc.rdma_tx_stall_ms,
            sc.rdma_tx_full_events,
            sc.rdma_rnr_stall_ms,
            sc.rdma_rnr_events,
            sc.agg_max_peak_bytes,
            sc.numerical_ok,
            sc.liveness_ok,
            sc.agg_budget_ok,
            sc.multi_epoch_ok,
            json_escape(&sc.error_detail),
            comma
        ));
    }
    s.push_str("  ]\n");
    s.push_str("}");
    s
}

fn print_human(r: &SuiteReport, wall_ms: f64) {
    println!(
        "=== {} | {} | passed={} | obj={:.4} (norm_ms={:.4}, wire_ratio={:.4}) | agg_peak={} B | wall={:.0} ms ===",
        r.suite_name,
        r.interior_name,
        r.passed,
        r.primary_metric,
        r.norm_completion_ms,
        r.wire_bytes_ratio,
        r.agg_max_peak_bytes,
        wall_ms
    );
    println!(
        "  G1(num)={} | G2(live)={} | G3(mem)={} | G4(epoch)={}",
        r.g1_numerical_ok, r.g2_liveness_ok, r.g3_agg_budget_ok, r.g4_multi_epoch_ok
    );
    for sc in &r.scenarios {
        println!(
            "  {:<28} {:>7.3}ms (norm {:>5.3}x) | wire {:>6.3}x | agg {:>7} B | ok={}/{}/{}/{} {}",
            sc.name,
            sc.completion_ms,
            sc.norm_completion_ms,
            sc.wire_bytes_ratio,
            sc.agg_max_peak_bytes,
            if sc.numerical_ok { "1" } else { "0" },
            if sc.liveness_ok { "1" } else { "0" },
            if sc.agg_budget_ok { "1" } else { "0" },
            if sc.multi_epoch_ok { "1" } else { "0" },
            if sc.error_detail.is_empty() {
                ""
            } else {
                sc.error_detail.as_str()
            }
        );
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut mode = String::from("tier0");
    let mut baseline = String::from("omnireduce_udp");
    let mut tier: u32 = 0;
    let mut lossless_only = false;
    let mut cpu_scale: f64 = 0.0;
    let mut hca_model = false;
    let mut base_rtt_us: Option<u64> = None;
    let mut json_out = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" if i + 1 < args.len() => {
                mode = args[i + 1].clone();
                i += 2;
            }
            "--baseline" if i + 1 < args.len() => {
                baseline = args[i + 1].clone();
                i += 2;
            }
            "--tier" if i + 1 < args.len() => {
                tier = args[i + 1].parse().unwrap_or(0);
                i += 2;
            }
            "--lossless-only" => {
                lossless_only = true;
                i += 1;
            }
            "--cpu-model" => {
                cpu_scale = 1.0;
                i += 1;
            }
            "--hca-model" => {
                cpu_scale = 1.0;
                hca_model = true;
                i += 1;
            }
            "--cpu-scale" if i + 1 < args.len() => {
                cpu_scale = args[i + 1].parse().unwrap_or(1.0);
                i += 2;
            }
            "--base-rtt-us" if i + 1 < args.len() => {
                match args[i + 1].parse::<u64>() {
                    Ok(v) if v > 0 => base_rtt_us = Some(v),
                    _ => {
                        eprintln!("Invalid --base-rtt-us value: {}", args[i + 1]);
                        process::exit(2);
                    }
                }
                i += 2;
            }
            "--json" => {
                json_out = true;
                i += 1;
            }
            other => {
                eprintln!("Unknown argument: {other}");
                process::exit(2);
            }
        }
    }

    let model = FabricModel {
        cpu_time_scale: cpu_scale,
        hca_model,
    };

    match mode.as_str() {
        "tier0" => {
            let interior = candidate::CandidateInterior::new();
            let mut scenarios = tier0_scenarios(lossless_only);
            if let Some(rtt) = base_rtt_us {
                for sc in &mut scenarios {
                    sc.cfg.base_rtt_us = rtt;
                }
            }
            let t0 = Instant::now();
            let rep = run_suite_with_model("tier0", &interior, &scenarios, model);
            let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
            if json_out {
                println!("{}", report_to_json(&rep, wall_ms));
            } else {
                print_human(&rep, wall_ms);
            }
            if !rep.passed {
                process::exit(1);
            }
        }
        "tier1" => {
            let interior = candidate::CandidateInterior::new();
            let mut scenarios = tier1_scenarios();
            if let Some(rtt) = base_rtt_us {
                for sc in &mut scenarios {
                    sc.cfg.base_rtt_us = rtt;
                }
            }
            let t0 = Instant::now();
            let rep = run_suite_with_model("tier1", &interior, &scenarios, model);
            let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
            if json_out {
                println!("{}", report_to_json(&rep, wall_ms));
            } else {
                print_human(&rep, wall_ms);
            }
            if !rep.passed {
                process::exit(1);
            }
        }
        "baseline" => {
            let mut scenarios = if tier == 1 {
                tier1_scenarios()
            } else {
                tier0_scenarios(lossless_only)
            };
            if let Some(rtt) = base_rtt_us {
                for sc in &mut scenarios {
                    sc.cfg.base_rtt_us = rtt;
                }
            }
            let suite_label = if tier == 1 { "tier1" } else { "tier0" };
            let names: Vec<&str> = if baseline == "all" {
                baselines::all_baseline_names().to_vec()
            } else {
                vec![baseline.as_str()]
            };

            let mut all_ok = true;
            if json_out && names.len() > 1 {
                println!("[");
            }
            for (idx, bname) in names.iter().enumerate() {
                let Some(interior): Option<Box<dyn InNetAllReduceInterior>> =
                    baselines::by_name(bname)
                else {
                    eprintln!("Unknown baseline: {bname}");
                    process::exit(2);
                };
                let t0 = Instant::now();
                let rep = run_suite_with_model(suite_label, interior.as_ref(), &scenarios, model);
                let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
                if !rep.passed {
                    all_ok = false;
                }
                if json_out {
                    let comma = if names.len() > 1 && idx + 1 < names.len() {
                        ","
                    } else {
                        ""
                    };
                    println!("{}{}", report_to_json(&rep, wall_ms), comma);
                } else {
                    print_human(&rep, wall_ms);
                }
            }
            if json_out && names.len() > 1 {
                println!("]");
            }
            if !all_ok {
                process::exit(1);
            }
        }
        other => {
            eprintln!("Unknown --mode {other}; expected tier0, tier1, or baseline");
            process::exit(2);
        }
    }
}
