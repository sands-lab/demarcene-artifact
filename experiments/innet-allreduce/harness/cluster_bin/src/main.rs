//! Real-cluster & multi-process loopback distributed driver (`cluster_bin`) for Experiment E7.
//!
//! Runs the exact untouched `perimeter::InNetAllReduceInterior` trait (`WorkerNode` /
//! `AggregatorNode`) across real 100 Gbps RoCE v2 RDMA RC, UDP, and TCP sockets on ROCS
//! (or local multi-process loopback on macOS/Linux).

mod protocol;
mod rdma;
mod transport;
mod workloads;

use std::env;
use std::fs;
use std::io;
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::process;
use std::thread;
use std::time::{Duration, Instant};

use perimeter::{AggregatorNode, ClusterConfig, InNetAllReduceInterior, NodeId, WorkerNode};

use crate::protocol::{
    decode_epoch_report, decode_hello, decode_mesh, decode_mr_list, decode_mr_table,
    encode_epoch_report, encode_hello, encode_mesh, encode_mr_list, encode_mr_table, recv_frame,
    send_frame, try_recv_frame_nonblocking, EpochReport, NodeHello, PeerEndpoint, CTRL_AGG_STATS,
    CTRL_EPOCH_GO, CTRL_EPOCH_READY, CTRL_EPOCH_STOP, CTRL_HELLO, CTRL_MESH, CTRL_MR_INFO,
    CTRL_MR_TABLE, CTRL_SHUTDOWN, CTRL_WORKER_DONE,
};
use crate::transport::{ClusterNodeCtx, TransportMode};
use crate::workloads::{
    generate_worker_and_expected, suite_by_name, verify_numerical, WorkloadDef,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
    Worker,
    Aggregator,
}

struct Args {
    role: Role,
    rank: usize,
    workers: usize,
    aggs: usize,
    coord: SocketAddr,
    bind_ip: Ipv4Addr,
    impl_name: String,
    transport: TransportMode,
    workload: String,
    warmup: usize,
    iters: usize,
    link_gbps: f64,
    base_rtt_us: u64,
    rdma_dev: String,
    rdma_port: i32,
    rdma_gid_idx: i32,
    timeout_sec: u64,
    json_stdout: bool,
    json_out: Option<String>,
}

fn parse_args() -> Args {
    let argv: Vec<String> = env::args().collect();
    let mut role = Role::Worker;
    let mut rank = 0usize;
    let mut workers = 2usize;
    let mut aggs = 2usize;
    let mut coord: SocketAddr = "127.0.0.1:29500".parse().unwrap();
    let mut bind_ip = Ipv4Addr::LOCALHOST;
    let mut impl_name = String::from("ring_dense_rdma");
    let mut transport = TransportMode::Loopback;
    let mut workload = String::from("full");
    let mut warmup = 5usize;
    let mut iters = 20usize;
    let mut link_gbps = 100.0f64;
    let mut base_rtt_us = 25u64;
    let mut rdma_dev = String::from("mlx5_1");
    let mut rdma_port = 1i32;
    let mut rdma_gid_idx = -1i32; // -1 = auto-detect RoCE v2 matching bind_ip
    let mut timeout_sec = 30u64;
    let mut json_stdout = false;
    let mut json_out = None;

    let mut i = 1;
    while i < argv.len() {
        let flag = argv[i].as_str();
        let next = |idx: usize| -> String {
            if idx + 1 >= argv.len() {
                eprintln!("Missing value for {flag}");
                process::exit(2);
            }
            argv[idx + 1].clone()
        };
        match flag {
            "--role" => {
                role = match next(i).as_str() {
                    "worker" => Role::Worker,
                    "aggregator" | "agg" => Role::Aggregator,
                    other => {
                        eprintln!("Invalid --role `{other}` (expected worker|aggregator)");
                        process::exit(2);
                    }
                };
                i += 2;
            }
            "--rank" => {
                rank = next(i).parse().expect("invalid --rank");
                i += 2;
            }
            "--workers" => {
                workers = next(i).parse().expect("invalid --workers");
                i += 2;
            }
            "--aggs" => {
                aggs = next(i).parse().expect("invalid --aggs");
                i += 2;
            }
            "--coord" => {
                coord = next(i).parse().expect("invalid --coord ip:port");
                i += 2;
            }
            "--bind-ip" => {
                bind_ip = next(i).parse().expect("invalid --bind-ip ipv4");
                i += 2;
            }
            "--impl" => {
                impl_name = next(i);
                i += 2;
            }
            "--transport" => {
                transport = match next(i).as_str() {
                    "rdma" => TransportMode::Rdma,
                    "loopback" => TransportMode::Loopback,
                    other => {
                        eprintln!("Invalid --transport `{other}` (expected rdma|loopback)");
                        process::exit(2);
                    }
                };
                i += 2;
            }
            "--workload" => {
                workload = next(i);
                i += 2;
            }
            "--warmup" => {
                warmup = next(i).parse().expect("invalid --warmup");
                i += 2;
            }
            "--iters" => {
                iters = next(i).parse().expect("invalid --iters");
                i += 2;
            }
            "--link-gbps" => {
                link_gbps = next(i).parse().expect("invalid --link-gbps");
                i += 2;
            }
            "--base-rtt-us" => {
                base_rtt_us = next(i).parse().expect("invalid --base-rtt-us");
                i += 2;
            }
            "--rdma-dev" => {
                rdma_dev = next(i);
                i += 2;
            }
            "--rdma-port" => {
                rdma_port = next(i).parse().expect("invalid --rdma-port");
                i += 2;
            }
            "--rdma-gid-idx" => {
                rdma_gid_idx = next(i).parse().expect("invalid --rdma-gid-idx");
                i += 2;
            }
            "--timeout-sec" => {
                timeout_sec = next(i).parse().expect("invalid --timeout-sec");
                i += 2;
            }
            "--json" => {
                json_stdout = true;
                i += 1;
            }
            "--json-out" => {
                json_out = Some(next(i));
                i += 2;
            }
            other => {
                eprintln!("Unknown argument: {other}");
                process::exit(2);
            }
        }
    }

    Args {
        role,
        rank,
        workers,
        aggs,
        coord,
        bind_ip,
        impl_name,
        transport,
        workload,
        warmup,
        iters,
        link_gbps,
        base_rtt_us,
        rdma_dev,
        rdma_port,
        rdma_gid_idx,
        timeout_sec,
        json_stdout,
        json_out,
    }
}

fn select_interior(name: &str) -> Box<dyn InNetAllReduceInterior> {
    if let Some(b) = baselines::by_name(name) {
        return b;
    }
    if let Some(s) = synthesized::by_name(name) {
        return s;
    }
    if name == "candidate" {
        return Box::new(candidate::CandidateInterior::new());
    }
    eprintln!(
        "Unknown --impl `{name}`. Supported: {:?}, {:?}, candidate",
        baselines::all_baseline_names(),
        synthesized::all_synthesized_names()
    );
    process::exit(2);
}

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

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((p / 100.0) * ((sorted.len() - 1) as f64)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

struct WorkloadSummary {
    name: String,
    description: String,
    tensor_bytes: usize,
    warmup: usize,
    iters: usize,
    min_ms: f64,
    median_ms: f64,
    p95_ms: f64,
    mean_ms: f64,
    effective_gbps: f64,
    busbw_gbps: f64,
    median_worker_pure_cpu_ms: f64,
    median_worker_cb_total_ms: f64,
    median_worker_net_tx_ms: f64,
    median_agg_pure_cpu_ms: f64,
    cpu_pct: f64,
    mean_total_wire_bytes: u64,
    mean_rdma_wire_bytes: u64,
    mean_rdma_payload_bytes: u64,
    mean_rdma_wqes: u64,
    mean_udp_wire_bytes: u64,
    mean_udp_packets: u64,
    mean_tcp_wire_bytes: u64,
    all_numerical_ok: bool,
    worst_max_abs_err: f64,
    worst_max_rel_err: f64,
    error_detail: String,
    epoch_ms_samples: Vec<f64>,
}

fn format_json(args: &Args, summaries: &[WorkloadSummary]) -> String {
    let mut s = String::with_capacity(8192);
    s.push_str("{\n");
    s.push_str(&format!("  \"impl\": \"{}\",\n", json_escape(&args.impl_name)));
    s.push_str(&format!(
        "  \"transport\": \"{}\",\n",
        match args.transport {
            TransportMode::Rdma => "rdma",
            TransportMode::Loopback => "loopback",
        }
    ));
    s.push_str(&format!("  \"workers\": {},\n", args.workers));
    s.push_str(&format!("  \"aggs\": {},\n", args.aggs));
    s.push_str(&format!("  \"link_gbps\": {:.1},\n", args.link_gbps));
    s.push_str(&format!("  \"base_rtt_us\": {},\n", args.base_rtt_us));
    s.push_str(&format!("  \"warmup\": {},\n", args.warmup));
    s.push_str(&format!("  \"iters\": {},\n", args.iters));
    s.push_str("  \"workloads\": [\n");
    for (idx, w) in summaries.iter().enumerate() {
        let comma = if idx + 1 < summaries.len() { "," } else { "" };
        let samples_str: Vec<String> = w
            .epoch_ms_samples
            .iter()
            .map(|v| format!("{v:.4}"))
            .collect();
        s.push_str(&format!(
            "    {{\"name\": \"{}\", \"description\": \"{}\", \"tensor_bytes\": {}, \"warmup\": {}, \"iters\": {}, \"min_ms\": {:.4}, \"median_ms\": {:.4}, \"p95_ms\": {:.4}, \"mean_ms\": {:.4}, \"effective_gbps\": {:.3}, \"busbw_gbps\": {:.3}, \"worker_pure_cpu_ms\": {:.4}, \"worker_cb_total_ms\": {:.4}, \"worker_net_tx_ms\": {:.4}, \"agg_pure_cpu_ms\": {:.4}, \"cpu_pct\": {:.2}, \"total_wire_bytes\": {}, \"rdma_wire_bytes\": {}, \"rdma_payload_bytes\": {}, \"rdma_wqes\": {}, \"udp_wire_bytes\": {}, \"udp_packets\": {}, \"tcp_wire_bytes\": {}, \"numerical_ok\": {}, \"max_abs_err\": {:.6e}, \"max_rel_err\": {:.6e}, \"error_detail\": \"{}\", \"samples_ms\": [{}]}}{}\n",
            json_escape(&w.name),
            json_escape(&w.description),
            w.tensor_bytes,
            w.warmup,
            w.iters,
            w.min_ms,
            w.median_ms,
            w.p95_ms,
            w.mean_ms,
            w.effective_gbps,
            w.busbw_gbps,
            w.median_worker_pure_cpu_ms,
            w.median_worker_cb_total_ms,
            w.median_worker_net_tx_ms,
            w.median_agg_pure_cpu_ms,
            w.cpu_pct,
            w.mean_total_wire_bytes,
            w.mean_rdma_wire_bytes,
            w.mean_rdma_payload_bytes,
            w.mean_rdma_wqes,
            w.mean_udp_wire_bytes,
            w.mean_udp_packets,
            w.mean_tcp_wire_bytes,
            w.all_numerical_ok,
            w.worst_max_abs_err,
            w.worst_max_rel_err,
            json_escape(&w.error_detail),
            samples_str.join(", "),
            comma
        ));
    }
    s.push_str("  ]\n");
    s.push_str("}\n");
    s
}

/// Control plane client/coordinator abstraction.
enum CtrlPlane {
    Coordinator {
        /// Indexed by `node_idx` (`0` is None because self is coordinator).
        peers: Vec<Option<TcpStream>>,
    },
    Client {
        stream: TcpStream,
    },
}

impl CtrlPlane {
    fn connect_or_accept(
        is_coord: bool,
        coord_addr: SocketAddr,
        num_nodes: usize,
        hello: &NodeHello,
    ) -> Result<(Self, Vec<PeerEndpoint>), String> {
        if is_coord {
            let listener = TcpListener::bind(coord_addr)
                .map_err(|e| format!("Coordinator bind({coord_addr}) failed: {e}"))?;
            let mut peers: Vec<Option<TcpStream>> = (0..num_nodes).map(|_| None).collect();
            let mut hellos: Vec<Option<NodeHello>> = vec![None; num_nodes];
            hellos[0] = Some(hello.clone());

            for _ in 1..num_nodes {
                let (mut s, _) = listener
                    .accept()
                    .map_err(|e| format!("Coordinator accept failed: {e}"))?;
                s.set_nodelay(true).map_err(|e| e.to_string())?;
                let (tag, payload) = recv_frame(&mut s).map_err(|e| e.to_string())?;
                if tag != CTRL_HELLO {
                    return Err(format!("Expected CTRL_HELLO, got {tag}"));
                }
                let h = decode_hello(&payload).map_err(|e| e.to_string())?;
                let idx = h.node_idx as usize;
                if idx == 0 || idx >= num_nodes || peers[idx].is_some() {
                    return Err(format!("Duplicate or invalid node_idx {idx}"));
                }
                hellos[idx] = Some(h);
                peers[idx] = Some(s);
            }

            let build_mesh_for = |target: usize| -> Vec<PeerEndpoint> {
                (0..num_nodes)
                    .map(|p| {
                        let hp = hellos[p].as_ref().unwrap();
                        PeerEndpoint {
                            node_idx: p as u32,
                            ipv4: hp.ipv4,
                            udp_port: hp.udp_port,
                            tcp_port: hp.tcp_port,
                            loop_rdma_port: hp.loop_rdma_port,
                            rdma_for_me: hp.rdma_infos[target],
                        }
                    })
                    .collect()
            };

            for p in 1..num_nodes {
                let mesh = build_mesh_for(p);
                let payload = encode_mesh(&mesh);
                send_frame(peers[p].as_mut().unwrap(), CTRL_MESH, &payload)
                    .map_err(|e| e.to_string())?;
            }
            let my_mesh = build_mesh_for(0);
            Ok((CtrlPlane::Coordinator { peers }, my_mesh))
        } else {
            let mut stream = None;
            for _ in 0..300 {
                match TcpStream::connect(coord_addr) {
                    Ok(s) => {
                        stream = Some(s);
                        break;
                    }
                    Err(_) => thread::sleep(Duration::from_millis(50)),
                }
            }
            let mut s =
                stream.ok_or_else(|| format!("Failed to connect to coordinator {coord_addr}"))?;
            s.set_nodelay(true).map_err(|e| e.to_string())?;
            let h_bytes = encode_hello(hello);
            send_frame(&mut s, CTRL_HELLO, &h_bytes).map_err(|e| e.to_string())?;
            let (tag, payload) = recv_frame(&mut s).map_err(|e| e.to_string())?;
            if tag != CTRL_MESH {
                return Err(format!("Expected CTRL_MESH, got {tag}"));
            }
            let mesh = decode_mesh(&payload).map_err(|e| e.to_string())?;
            Ok((CtrlPlane::Client { stream: s }, mesh))
        }
    }

    fn exchange_mr_table(
        &mut self,
        self_idx: usize,
        num_nodes: usize,
        local_mrs: &[protocol::MrEntry],
    ) -> Result<Vec<Vec<protocol::MrEntry>>, String> {
        match self {
            CtrlPlane::Coordinator { peers } => {
                let mut table: Vec<Vec<protocol::MrEntry>> = vec![Vec::new(); num_nodes];
                table[self_idx] = local_mrs.to_vec();
                for p in 1..num_nodes {
                    let (tag, payload) =
                        recv_frame(peers[p].as_mut().unwrap()).map_err(|e| e.to_string())?;
                    if tag != CTRL_MR_INFO {
                        return Err(format!("Expected CTRL_MR_INFO, got {tag}"));
                    }
                    let (idx, list) = decode_mr_list(&payload).map_err(|e| e.to_string())?;
                    table[idx as usize] = list;
                }
                let encoded = encode_mr_table(&table);
                for p in 1..num_nodes {
                    send_frame(peers[p].as_mut().unwrap(), CTRL_MR_TABLE, &encoded)
                        .map_err(|e| e.to_string())?;
                }
                Ok(table)
            }
            CtrlPlane::Client { stream } => {
                let encoded = encode_mr_list(self_idx as u32, local_mrs);
                send_frame(stream, CTRL_MR_INFO, &encoded).map_err(|e| e.to_string())?;
                let (tag, payload) = recv_frame(stream).map_err(|e| e.to_string())?;
                if tag != CTRL_MR_TABLE {
                    return Err(format!("Expected CTRL_MR_TABLE, got {tag}"));
                }
                decode_mr_table(&payload).map_err(|e| e.to_string())
            }
        }
    }

    /// Pre-epoch barrier: all nodes check in READY, coordinator sends GO (aggregators first!).
    fn barrier_epoch_start(
        &mut self,
        epoch: u64,
        num_workers: usize,
        num_nodes: usize,
    ) -> Result<bool, String> {
        match self {
            CtrlPlane::Coordinator { peers } => {
                for p in 1..num_nodes {
                    let (tag, _) =
                        recv_frame(peers[p].as_mut().unwrap()).map_err(|e| e.to_string())?;
                    if tag != CTRL_EPOCH_READY {
                        return Err(format!("Expected CTRL_EPOCH_READY from {p}, got {tag}"));
                    }
                }
                let ep_bytes = epoch.to_le_bytes();
                // Wake aggregators first so they are spinning before workers transmit
                for p in num_workers..num_nodes {
                    send_frame(peers[p].as_mut().unwrap(), CTRL_EPOCH_GO, &ep_bytes)
                        .map_err(|e| e.to_string())?;
                }
                for p in 1..num_workers {
                    send_frame(peers[p].as_mut().unwrap(), CTRL_EPOCH_GO, &ep_bytes)
                        .map_err(|e| e.to_string())?;
                }
                Ok(true)
            }
            CtrlPlane::Client { stream } => {
                send_frame(stream, CTRL_EPOCH_READY, &epoch.to_le_bytes())
                    .map_err(|e| e.to_string())?;
                let (tag, _) = recv_frame(stream).map_err(|e| e.to_string())?;
                match tag {
                    CTRL_EPOCH_GO => Ok(true),
                    CTRL_SHUTDOWN => Ok(false),
                    other => Err(format!("Expected CTRL_EPOCH_GO or SHUTDOWN, got {other}")),
                }
            }
        }
    }

    fn send_shutdown(&mut self, num_nodes: usize) {
        if let CtrlPlane::Coordinator { peers } = self {
            for p in 1..num_nodes {
                if let Some(s) = peers[p].as_mut() {
                    let _ = send_frame(s, CTRL_SHUTDOWN, &[]);
                }
            }
        }
    }
}

fn run_worker_epoch(
    worker: &mut Box<dyn WorkerNode>,
    ctx: &mut ClusterNodeCtx,
    epoch: u64,
    input: &[f32],
    expected: &[f64],
    sum_abs: &[f64],
    timeout_sec: u64,
) -> Result<EpochReport, String> {
    ctx.reset_epoch_state();
    let mut callback_total_ns: u64 = 0;

    let t_epoch = Instant::now();
    let t_sub = Instant::now();
    worker.on_submit(epoch, input, ctx);
    callback_total_ns += t_sub.elapsed().as_nanos() as u64;
    ctx.flush_all_tx()?;

    let deadline = Duration::from_secs(timeout_sec);
    let mut timed_out = false;

    while ctx.completed.is_none() {
        ctx.poll_network()?;
        while let Some(ev) = ctx.pop_next_event() {
            let t0 = Instant::now();
            worker.on_net_event(&ev, ctx);
            callback_total_ns += t0.elapsed().as_nanos() as u64;
            if ctx.completed.is_some() {
                break;
            }
        }
        if ctx.completed.is_some() {
            break;
        }
        while let Some(tid) = ctx.pop_due_timer() {
            let t0 = Instant::now();
            worker.on_timer(tid, ctx);
            callback_total_ns += t0.elapsed().as_nanos() as u64;
            if ctx.completed.is_some() {
                break;
            }
        }
        ctx.flush_all_tx()?;
        if t_epoch.elapsed() > deadline {
            timed_out = true;
            break;
        }
    }

    let wall_ns = t_epoch.elapsed().as_nanos() as u64;
    ctx.flush_all_tx()?;

    let (numerical_ok, max_abs_err, max_rel_err, error_detail) = if timed_out {
        (
            false,
            f64::INFINITY,
            f64::INFINITY,
            format!("worker {} timed out after {timeout_sec}s on epoch {epoch}", ctx.self_idx),
        )
    } else if let Some((got_ep, reduced)) = ctx.completed.take() {
        if got_ep != epoch {
            (
                false,
                f64::INFINITY,
                f64::INFINITY,
                format!("completed wrong epoch {got_ep}, expected {epoch}"),
            )
        } else {
            verify_numerical(&reduced, expected, sum_abs)
        }
    } else {
        (false, f64::INFINITY, f64::INFINITY, "missing output".to_string())
    };

    Ok(EpochReport {
        node_idx: ctx.self_idx as u32,
        epoch,
        wall_ns,
        callback_total_ns,
        net_tx_ns: ctx.counters.net_tx_ns,
        rdma_wire_bytes: ctx.counters.rdma_wire_bytes,
        rdma_payload_bytes: ctx.counters.rdma_payload_bytes,
        rdma_wqes: ctx.counters.rdma_wqes,
        udp_wire_bytes: ctx.counters.udp_wire_bytes,
        udp_packets: ctx.counters.udp_packets,
        tcp_wire_bytes: ctx.counters.tcp_wire_bytes,
        tcp_segments: ctx.counters.tcp_segments,
        numerical_ok,
        max_abs_err,
        max_rel_err,
        error_detail,
    })
}

fn run_aggregator_loop(
    mut agg: Box<dyn AggregatorNode>,
    ctx: &mut ClusterNodeCtx,
    ctrl: &mut CtrlPlane,
    num_workers: usize,
    num_nodes: usize,
) -> Result<(), String> {
    let mut epoch: u64 = 0;
    let mut ctrl_rx_buf: Vec<u8> = Vec::with_capacity(256);

    loop {
        let go = ctrl.barrier_epoch_start(epoch, num_workers, num_nodes)?;
        if !go {
            return Ok(());
        }
        ctx.reset_epoch_state();
        let mut callback_total_ns: u64 = 0;
        let t_epoch = Instant::now();

        let stream = match ctrl {
            CtrlPlane::Client { stream } => stream,
            _ => unreachable!(),
        };
        stream.set_nonblocking(true).map_err(|e| e.to_string())?;

        let mut iter_cnt: u32 = 0;
        loop {
            ctx.poll_network()?;
            while let Some(ev) = ctx.pop_next_event() {
                let t0 = Instant::now();
                agg.on_net_event(&ev, ctx);
                callback_total_ns += t0.elapsed().as_nanos() as u64;
            }
            while let Some(tid) = ctx.pop_due_timer() {
                let t0 = Instant::now();
                agg.on_timer(tid, ctx);
                callback_total_ns += t0.elapsed().as_nanos() as u64;
            }
            ctx.flush_all_tx()?;

            iter_cnt = iter_cnt.wrapping_add(1);
            if (iter_cnt & 31) == 0 {
                match try_recv_frame_nonblocking(stream, &mut ctrl_rx_buf) {
                    Ok(Some((CTRL_EPOCH_STOP, _))) => break,
                    Ok(Some((CTRL_SHUTDOWN, _))) => return Ok(()),
                    Ok(_) => {}
                    Err(e) => return Err(format!("agg ctrl poll error: {e}")),
                }
            }
        }

        stream.set_nonblocking(false).map_err(|e| e.to_string())?;
        let wall_ns = t_epoch.elapsed().as_nanos() as u64;
        let report = EpochReport {
            node_idx: ctx.self_idx as u32,
            epoch,
            wall_ns,
            callback_total_ns,
            net_tx_ns: ctx.counters.net_tx_ns,
            rdma_wire_bytes: ctx.counters.rdma_wire_bytes,
            rdma_payload_bytes: ctx.counters.rdma_payload_bytes,
            rdma_wqes: ctx.counters.rdma_wqes,
            udp_wire_bytes: ctx.counters.udp_wire_bytes,
            udp_packets: ctx.counters.udp_packets,
            tcp_wire_bytes: ctx.counters.tcp_wire_bytes,
            tcp_segments: ctx.counters.tcp_segments,
            numerical_ok: true,
            max_abs_err: 0.0,
            max_rel_err: 0.0,
            error_detail: String::new(),
        };
        let encoded = encode_epoch_report(&report);
        send_frame(stream, CTRL_AGG_STATS, &encoded).map_err(|e| e.to_string())?;
        epoch += 1;
    }
}

fn pump_worker_tail(worker: &mut Box<dyn WorkerNode>, ctx: &mut ClusterNodeCtx) {
    let _ = ctx.flush_all_tx();
    let _ = ctx.poll_network();
    while let Some(ev) = ctx.pop_next_event() {
        worker.on_net_event(&ev, ctx);
    }
    while let Some(tid) = ctx.pop_due_timer() {
        worker.on_timer(tid, ctx);
    }
    let _ = ctx.flush_all_tx();
}

fn finish_epoch_on_worker(
    worker: &mut Box<dyn WorkerNode>,
    ctrl: &mut CtrlPlane,
    ctx: &mut ClusterNodeCtx,
    my_report: EpochReport,
    num_workers: usize,
    num_nodes: usize,
) -> Result<Option<Vec<EpochReport>>, String> {
    match ctrl {
        CtrlPlane::Coordinator { peers } => {
            let mut all_reports = vec![EpochReport::default(); num_nodes];
            all_reports[0] = my_report;

            // Receive all other workers' reports while continuing to service incoming
            // network/credit events and flush outbound TX (matches SimFabric semantics).
            for p in 1..num_workers {
                let s = peers[p].as_mut().unwrap();
                s.set_nonblocking(true).map_err(|e| e.to_string())?;
                let mut rx = Vec::new();
                loop {
                    pump_worker_tail(worker, ctx);
                    match try_recv_frame_nonblocking(s, &mut rx) {
                        Ok(Some((CTRL_WORKER_DONE, payload))) => {
                            all_reports[p] =
                                decode_epoch_report(&payload).map_err(|e| e.to_string())?;
                            break;
                        }
                        Ok(Some((other, _))) => {
                            return Err(format!("Expected CTRL_WORKER_DONE from {p}, got {other}"));
                        }
                        Ok(None) => thread::yield_now(),
                        Err(e) => return Err(format!("coord recv worker {p} done: {e}")),
                    }
                }
                s.set_nonblocking(false).map_err(|e| e.to_string())?;
            }

            // Signal all workers & aggregators that the epoch is finished
            let ep_bytes = all_reports[0].epoch.to_le_bytes();
            for p in 1..num_nodes {
                send_frame(peers[p].as_mut().unwrap(), CTRL_EPOCH_STOP, &ep_bytes)
                    .map_err(|e| e.to_string())?;
            }

            // Collect aggregator stats
            for p in num_workers..num_nodes {
                let (tag, payload) =
                    recv_frame(peers[p].as_mut().unwrap()).map_err(|e| e.to_string())?;
                if tag != CTRL_AGG_STATS {
                    return Err(format!("Expected CTRL_AGG_STATS from agg {p}, got {tag}"));
                }
                all_reports[p] = decode_epoch_report(&payload).map_err(|e| e.to_string())?;
            }

            Ok(Some(all_reports))
        }
        CtrlPlane::Client { stream } => {
            let encoded = encode_epoch_report(&my_report);
            send_frame(stream, CTRL_WORKER_DONE, &encoded).map_err(|e| e.to_string())?;

            // Keep servicing network/credit events & flushing outbound TX while waiting for all workers
            stream.set_nonblocking(true).map_err(|e| e.to_string())?;
            let mut rx = Vec::new();
            loop {
                pump_worker_tail(worker, ctx);
                match try_recv_frame_nonblocking(stream, &mut rx) {
                    Ok(Some((CTRL_EPOCH_STOP, _))) => break,
                    Ok(Some((CTRL_SHUTDOWN, _))) => break,
                    Ok(Some(_)) => {}
                    Ok(None) => thread::yield_now(),
                    Err(e) => return Err(format!("worker wait EPOCH_STOP: {e}")),
                }
            }
            stream.set_nonblocking(false).map_err(|e| e.to_string())?;
            Ok(None)
        }
    }
}

fn summarize_workload(
    wl: &WorkloadDef,
    args: &Args,
    timed_epochs: &[Vec<EpochReport>],
) -> WorkloadSummary {
    let mut comp_ms = Vec::with_capacity(timed_epochs.len());
    let mut worker_pure_cpu_ms = Vec::with_capacity(timed_epochs.len());
    let mut worker_cb_total_ms = Vec::with_capacity(timed_epochs.len());
    let mut worker_net_tx_ms = Vec::with_capacity(timed_epochs.len());
    let mut agg_pure_cpu_ms = Vec::with_capacity(timed_epochs.len());

    let mut sum_rdma_wire: u128 = 0;
    let mut sum_rdma_payload: u128 = 0;
    let mut sum_rdma_wqes: u128 = 0;
    let mut sum_udp_wire: u128 = 0;
    let mut sum_udp_pkts: u128 = 0;
    let mut sum_tcp_wire: u128 = 0;

    let mut all_ok = true;
    let mut worst_abs = 0.0f64;
    let mut worst_rel = 0.0f64;
    let mut first_err = String::new();

    for ep in timed_epochs {
        let mut max_w_ms = 0.0f64;
        let mut max_w_pure = 0.0f64;
        let mut max_w_cb = 0.0f64;
        let mut max_w_tx = 0.0f64;
        let mut max_a_pure = 0.0f64;

        for (idx, r) in ep.iter().enumerate() {
            sum_rdma_wire += r.rdma_wire_bytes as u128;
            sum_rdma_payload += r.rdma_payload_bytes as u128;
            sum_rdma_wqes += r.rdma_wqes as u128;
            sum_udp_wire += r.udp_wire_bytes as u128;
            sum_udp_pkts += r.udp_packets as u128;
            sum_tcp_wire += r.tcp_wire_bytes as u128;

            let pure_ms = r.callback_total_ns.saturating_sub(r.net_tx_ns) as f64 / 1e6;
            if idx < args.workers {
                max_w_ms = max_w_ms.max(r.wall_ns as f64 / 1e6);
                max_w_pure = max_w_pure.max(pure_ms);
                max_w_cb = max_w_cb.max(r.callback_total_ns as f64 / 1e6);
                max_w_tx = max_w_tx.max(r.net_tx_ns as f64 / 1e6);
                if !r.numerical_ok {
                    all_ok = false;
                    if first_err.is_empty() {
                        first_err = r.error_detail.clone();
                    }
                }
                if r.max_abs_err > worst_abs {
                    worst_abs = r.max_abs_err;
                }
                if r.max_rel_err > worst_rel {
                    worst_rel = r.max_rel_err;
                }
            } else {
                max_a_pure = max_a_pure.max(pure_ms);
            }
        }
        comp_ms.push(max_w_ms);
        worker_pure_cpu_ms.push(max_w_pure);
        worker_cb_total_ms.push(max_w_cb);
        worker_net_tx_ms.push(max_w_tx);
        agg_pure_cpu_ms.push(max_a_pure);
    }

    let raw_samples = comp_ms.clone();
    comp_ms.sort_by(|a, b| a.total_cmp(b));
    worker_pure_cpu_ms.sort_by(|a, b| a.total_cmp(b));
    worker_cb_total_ms.sort_by(|a, b| a.total_cmp(b));
    worker_net_tx_ms.sort_by(|a, b| a.total_cmp(b));
    agg_pure_cpu_ms.sort_by(|a, b| a.total_cmp(b));

    let n = timed_epochs.len().max(1) as u128;
    let min_ms = comp_ms.first().copied().unwrap_or(0.0);
    let median_ms = percentile(&comp_ms, 50.0);
    let p95_ms = percentile(&comp_ms, 95.0);
    let mean_ms = comp_ms.iter().sum::<f64>() / (comp_ms.len().max(1) as f64);

    let tensor_bytes = wl.tensor_len * 4;
    let effective_gbps = if median_ms > 0.0 {
        (tensor_bytes as f64 * 8.0) / (median_ms * 1e6)
    } else {
        0.0
    };
    let nw = args.workers as f64;
    let busbw_gbps = if args.workers > 1 {
        effective_gbps * 2.0 * (nw - 1.0) / nw
    } else {
        effective_gbps
    };

    let med_pure = percentile(&worker_pure_cpu_ms, 50.0);
    let med_cb = percentile(&worker_cb_total_ms, 50.0);
    let med_tx = percentile(&worker_net_tx_ms, 50.0);
    let med_agg_pure = percentile(&agg_pure_cpu_ms, 50.0);
    let cpu_pct = if median_ms > 0.0 {
        100.0 * med_pure / median_ms
    } else {
        0.0
    };

    let mean_rdma_wire = (sum_rdma_wire / n) as u64;
    let mean_udp_wire = (sum_udp_wire / n) as u64;
    let mean_tcp_wire = (sum_tcp_wire / n) as u64;

    WorkloadSummary {
        name: wl.name.to_string(),
        description: wl.description.to_string(),
        tensor_bytes,
        warmup: args.warmup,
        iters: args.iters,
        min_ms,
        median_ms,
        p95_ms,
        mean_ms,
        effective_gbps,
        busbw_gbps,
        median_worker_pure_cpu_ms: med_pure,
        median_worker_cb_total_ms: med_cb,
        median_worker_net_tx_ms: med_tx,
        median_agg_pure_cpu_ms: med_agg_pure,
        cpu_pct,
        mean_total_wire_bytes: mean_rdma_wire + mean_udp_wire + mean_tcp_wire,
        mean_rdma_wire_bytes: mean_rdma_wire,
        mean_rdma_payload_bytes: (sum_rdma_payload / n) as u64,
        mean_rdma_wqes: (sum_rdma_wqes / n) as u64,
        mean_udp_wire_bytes: mean_udp_wire,
        mean_udp_packets: (sum_udp_pkts / n) as u64,
        mean_tcp_wire_bytes: mean_tcp_wire,
        all_numerical_ok: all_ok,
        worst_max_abs_err: worst_abs,
        worst_max_rel_err: worst_rel,
        error_detail: first_err,
        epoch_ms_samples: raw_samples,
    }
}

fn main() {
    let args = parse_args();
    let num_nodes = args.workers + args.aggs;
    let self_id = match args.role {
        Role::Worker => NodeId::Worker(args.rank),
        Role::Aggregator => NodeId::Aggregator(args.rank),
    };
    let self_idx = ClusterNodeCtx::node_idx_for(self_id, args.workers, args.aggs)
        .expect("rank out of range");
    let is_coord = self_idx == 0;

    let cfg = ClusterConfig {
        num_workers: args.workers,
        num_aggregators: args.aggs,
        link_bandwidth_gbps: args.link_gbps,
        base_rtt_us: args.base_rtt_us,
        ..ClusterConfig::default()
    };

    let workloads = suite_by_name(&args.workload).unwrap_or_else(|e| {
        eprintln!("{e}");
        process::exit(2);
    });
    let interior = select_interior(&args.impl_name);

    // 1. Bind local UDP/TCP/RDMA resources
    let (mut ctx, udp_port, tcp_listener, loop_rdma_listener, local_rdma_infos) =
        ClusterNodeCtx::bind_local(
            self_id,
            cfg.clone(),
            args.bind_ip,
            args.transport,
            &args.rdma_dev,
            args.rdma_port,
            args.rdma_gid_idx,
        )
        .unwrap_or_else(|e| {
            eprintln!("[node {self_idx}] bind_local failed: {e}");
            process::exit(1);
        });

    let tcp_port = tcp_listener.local_addr().unwrap().port();
    let loop_rdma_port = loop_rdma_listener
        .as_ref()
        .map(|l| l.local_addr().unwrap().port())
        .unwrap_or(0);

    let hello = NodeHello {
        node_idx: self_idx as u32,
        ipv4: args.bind_ip,
        udp_port,
        tcp_port,
        loop_rdma_port,
        rdma_infos: local_rdma_infos,
    };

    // 2. Control-plane bootstrap: exchange full mesh endpoints + RDMA QP info
    let (mut ctrl, mesh) =
        CtrlPlane::connect_or_accept(is_coord, args.coord, num_nodes, &hello).unwrap_or_else(|e| {
            eprintln!("[node {self_idx}] bootstrap failed: {e}");
            process::exit(1);
        });

    // 3. Connect full mesh TCP + RDMA QPs (INIT -> RTR -> RTS)
    ctx.connect_mesh(&mesh, tcp_listener, loop_rdma_listener)
        .unwrap_or_else(|e| {
            eprintln!("[node {self_idx}] connect_mesh failed: {e}");
            process::exit(1);
        });

    // 4. Create untouched interior node & invoke on_init (registers any RDMA MRs)
    match args.role {
        Role::Aggregator => {
            let mut agg = interior.create_aggregator(args.rank, &cfg);
            agg.on_init(&mut ctx);

            let mr_table = ctrl
                .exchange_mr_table(self_idx, num_nodes, &ctx.local_mr_entries())
                .unwrap_or_else(|e| {
                    eprintln!("[agg {}] MR exchange failed: {e}", args.rank);
                    process::exit(1);
                });
            ctx.install_remote_mrs(&mr_table);

            if let Err(e) = run_aggregator_loop(agg, &mut ctx, &mut ctrl, args.workers, num_nodes) {
                eprintln!("[agg {}] runtime error: {e}", args.rank);
                process::exit(1);
            }
        }
        Role::Worker => {
            let mut worker = interior.create_worker(args.rank, &cfg);
            worker.on_init(&mut ctx);

            let mr_table = ctrl
                .exchange_mr_table(self_idx, num_nodes, &ctx.local_mr_entries())
                .unwrap_or_else(|e| {
                    eprintln!("[worker {}] MR exchange failed: {e}", args.rank);
                    process::exit(1);
                });
            ctx.install_remote_mrs(&mr_table);

            let mut summaries: Vec<WorkloadSummary> = Vec::with_capacity(workloads.len());
            let mut global_epoch: u64 = 0;
            let mut all_passed = true;

            for wl in &workloads {
                // Pre-generate 3 distinct epoch tensor variants so consecutive epochs always carry
                // fresh data (exercising multi-epoch isolation) without stalling between timed runs.
                const POOL: usize = 3;
                let mut pool: Vec<(Vec<f32>, Vec<f64>, Vec<f64>)> = Vec::with_capacity(POOL);
                for v in 0..POOL {
                    pool.push(generate_worker_and_expected(
                        args.workers,
                        args.rank,
                        wl,
                        v as u64,
                    ));
                }

                let total_epochs = args.warmup + args.iters;
                let mut timed_reports: Vec<Vec<EpochReport>> = Vec::with_capacity(args.iters);

                for local_e in 0..total_epochs {
                    let go = ctrl
                        .barrier_epoch_start(global_epoch, args.workers, num_nodes)
                        .unwrap_or_else(|e| {
                            eprintln!("[worker {}] barrier failed: {e}", args.rank);
                            process::exit(1);
                        });
                    if !go {
                        break;
                    }

                    let (ref input, ref expected, ref sum_abs) = pool[local_e % POOL];
                    let my_rep = run_worker_epoch(
                        &mut worker,
                        &mut ctx,
                        global_epoch,
                        input,
                        expected,
                        sum_abs,
                        args.timeout_sec,
                    )
                    .unwrap_or_else(|e| {
                        eprintln!("[worker {}] epoch {global_epoch} error: {e}", args.rank);
                        process::exit(1);
                    });

                    let gathered = finish_epoch_on_worker(
                        &mut worker,
                        &mut ctrl,
                        &mut ctx,
                        my_rep,
                        args.workers,
                        num_nodes,
                    )
                    .unwrap_or_else(|e| {
                        eprintln!("[worker {}] epoch finish error: {e}", args.rank);
                        process::exit(1);
                    });

                    if local_e >= args.warmup {
                        if let Some(all_rep) = gathered {
                            timed_reports.push(all_rep);
                        }
                    }
                    global_epoch += 1;
                }

                if is_coord {
                    let sum = summarize_workload(wl, &args, &timed_reports);
                    if !sum.all_numerical_ok {
                        all_passed = false;
                    }
                    if !args.json_stdout {
                        println!(
                            "{:<18} | {:<12} | med={:>7.3}ms (min={:>6.3}, p95={:>7.3}) | eff={:>6.2}G bus={:>6.2}G | cpu={:>6.3}ms ({:>5.1}%) agg_cpu={:>5.3}ms | wire={:>7.2}MB (rdma={:.2} udp={:.2} tcp={:.2}) | {}",
                            args.impl_name,
                            sum.name,
                            sum.median_ms,
                            sum.min_ms,
                            sum.p95_ms,
                            sum.effective_gbps,
                            sum.busbw_gbps,
                            sum.median_worker_pure_cpu_ms,
                            sum.cpu_pct,
                            sum.median_agg_pure_cpu_ms,
                            sum.mean_total_wire_bytes as f64 / (1024.0 * 1024.0),
                            sum.mean_rdma_wire_bytes as f64 / (1024.0 * 1024.0),
                            sum.mean_udp_wire_bytes as f64 / (1024.0 * 1024.0),
                            sum.mean_tcp_wire_bytes as f64 / (1024.0 * 1024.0),
                            if sum.all_numerical_ok {
                                format!("PASS (err={:.2e})", sum.worst_max_abs_err)
                            } else {
                                format!("FAIL: {}", sum.error_detail)
                            }
                        );
                    }
                    summaries.push(sum);
                }
            }

            if is_coord {
                // Tell all clients/aggregators to shut down cleanly
                ctrl.send_shutdown(num_nodes);
                let json = format_json(&args, &summaries);
                if let Some(ref path) = args.json_out {
                    if let Some(parent) = std::path::Path::new(path).parent() {
                        let _ = fs::create_dir_all(parent);
                    }
                    if let Err(e) = fs::write(path, &json) {
                        eprintln!("Failed to write JSON to {path}: {e}");
                    }
                }
                if args.json_stdout {
                    print!("{json}");
                }
                if !all_passed {
                    process::exit(1);
                }
            } else {
                // Wait for shutdown signal cleanly
                let _ = ctrl.barrier_epoch_start(global_epoch, args.workers, num_nodes);
            }
        }
    }
    let _ = io::stdout();
}
