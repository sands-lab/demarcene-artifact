//! Real hardware (`libibverbs` RoCE v2 RC + UDP + TCP) and loopback multi-process
//! `perimeter::NodeCtx` implementation (`ClusterNodeCtx`).

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::io::{self, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4, TcpListener, TcpStream, UdpSocket};
use std::os::fd::AsRawFd;
use std::os::raw::c_int;
use std::thread;
use std::time::{Duration, Instant};

use perimeter::{ClusterConfig, NetError, NetEvent, NodeCtx, NodeId, MAX_RDMA_MSG_BYTES, MAX_TCP_SEND_BYTES};

use crate::protocol::{MrEntry, PeerEndpoint, WireRdmaInfo};
#[cfg(feature = "rdma")]
use crate::rdma::{
    RdmaEvent, RdmaFabric, RdmaPeerInfo, ERR_EAGAIN, RDMA_EV_SEND_CHUNK, RDMA_EV_TX_COMPLETE,
    RDMA_EV_WRITE_IMM_DATA, RDMA_EV_WRITE_IMM_NOTIFY, RDMA_MAX_CHUNK, RDMA_SLOT_SIZE,
};

extern "C" {
    fn cluster_set_sock_bufs(fd: c_int, rcv_bytes: c_int, snd_bytes: c_int) -> c_int;
}

const APP_SLAB_BYTES: usize = 4 * 1024 * 1024; // 4 MiB registered RDMA MR slab per node
const LOOP_TAG_SEND: u8 = 1;
const LOOP_TAG_WRITE_IMM: u8 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransportMode {
    Rdma,
    Loopback,
}

#[derive(Debug, Clone, Default)]
pub struct NodeEpochCounters {
    pub net_tx_ns: u64,
    pub rdma_wire_bytes: u64,
    pub rdma_payload_bytes: u64,
    pub rdma_wqes: u64,
    pub udp_wire_bytes: u64,
    pub udp_packets: u64,
    pub tcp_wire_bytes: u64,
    pub tcp_segments: u64,
}

struct PeerTcpConn {
    stream: TcpStream,
    tx_buf: Vec<u8>,
    tx_off: usize,
    rx_buf: Vec<u8>,
}

impl PeerTcpConn {
    fn new(stream: TcpStream) -> io::Result<Self> {
        stream.set_nodelay(true)?;
        stream.set_nonblocking(true)?;
        unsafe {
            cluster_set_sock_bufs(stream.as_raw_fd(), 4 * 1024 * 1024, 4 * 1024 * 1024);
        }
        Ok(Self {
            stream,
            tx_buf: Vec::new(),
            tx_off: 0,
            rx_buf: Vec::new(),
        })
    }

    fn flush_tx(&mut self) -> io::Result<()> {
        while self.tx_off < self.tx_buf.len() {
            match self.stream.write(&self.tx_buf[self.tx_off..]) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::WriteZero,
                        "peer TCP closed on write",
                    ));
                }
                Ok(n) => self.tx_off += n,
                Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => break,
                Err(e) => return Err(e),
            }
        }
        if self.tx_off == self.tx_buf.len() {
            self.tx_buf.clear();
            self.tx_off = 0;
        } else if self.tx_off > 256 * 1024 {
            self.tx_buf.drain(0..self.tx_off);
            self.tx_off = 0;
        }
        Ok(())
    }

    fn pending_tx_bytes(&self) -> usize {
        self.tx_buf.len().saturating_sub(self.tx_off)
    }
}

#[cfg(feature = "rdma")]
#[derive(Default)]
struct ReasmState {
    expected_total: usize,
    received: usize,
    buf: Vec<u8>,
}

pub enum QueuedEvent {
    Net(NetEvent),
    DeferredWriteImm {
        src: NodeId,
        mr_id: u32,
        offset: usize,
        data: Vec<u8>,
        imm: u32,
    },
}

pub struct ClusterNodeCtx {
    pub self_id: NodeId,
    pub self_idx: usize,
    pub num_workers: usize,
    pub num_aggs: usize,
    pub num_nodes: usize,
    pub cfg: ClusterConfig,
    pub mode: TransportMode,

    start_instant: Instant,
    udp_sock: UdpSocket,
    udp_peers: Vec<Option<SocketAddr>>,
    udp_addr_map: Vec<(SocketAddr, NodeId)>,

    tcp_peers: Vec<Option<PeerTcpConn>>,
    loop_rdma_peers: Vec<Option<PeerTcpConn>>,

    #[cfg(feature = "rdma")]
    rdma: Option<RdmaFabric>,
    #[cfg(feature = "rdma")]
    rdma_reasm: Vec<ReasmState>,

    // Local MR slab (in RDMA mode, backed directly by rdma.app_slab; in loopback mode, owned Vec)
    loop_slab: Vec<u8>,
    slab_bump: usize,
    next_mr_id: u32,
    local_mrs: HashMap<u32, (usize, usize)>, // mr_id -> (slab_offset, len)
    remote_mrs: Vec<HashMap<u32, (u64, u64)>>, // peer_idx -> mr_id -> (slab_offset, len)

    // Timers: min-heap of (fire_us, gen, timer_id)
    timers: BinaryHeap<Reverse<(u64, u64, u64)>>,
    timer_gens: HashMap<u64, u64>,

    // Queued incoming events (populated by poll AND during backpressured sends)
    pending_events: VecDeque<QueuedEvent>,
    pub completed: Option<(u64, Vec<f32>)>,
    pub counters: NodeEpochCounters,
}

impl ClusterNodeCtx {
    pub fn node_idx_for(id: NodeId, num_workers: usize, num_aggs: usize) -> Option<usize> {
        match id {
            NodeId::Worker(w) if w < num_workers => Some(w),
            NodeId::Aggregator(a) if a < num_aggs => Some(num_workers + a),
            _ => None,
        }
    }

    pub fn node_id_for(idx: usize, num_workers: usize) -> NodeId {
        if idx < num_workers {
            NodeId::Worker(idx)
        } else {
            NodeId::Aggregator(idx - num_workers)
        }
    }

    /// Create local sockets + RDMA context (before exchanging mesh info with coordinator).
    /// Returns `(ctx, udp_port, tcp_listener, loop_rdma_listener, local_rdma_infos)`.
    #[allow(clippy::too_many_arguments)]
    pub fn bind_local(
        self_id: NodeId,
        cfg: ClusterConfig,
        bind_ip: Ipv4Addr,
        mode: TransportMode,
        rdma_dev: &str,
        rdma_port: i32,
        rdma_gid_idx: i32,
    ) -> Result<(Self, u16, TcpListener, Option<TcpListener>, Vec<WireRdmaInfo>), String> {
        let num_workers = cfg.num_workers;
        let num_aggs = cfg.num_aggregators;
        let num_nodes = num_workers + num_aggs;
        let self_idx = Self::node_idx_for(self_id, num_workers, num_aggs)
            .ok_or_else(|| "invalid self_id".to_string())?;

        // Bind UDP socket on fabric IP
        let udp_sock = UdpSocket::bind(SocketAddrV4::new(bind_ip, 0))
            .map_err(|e| format!("UDP bind({bind_ip}) failed: {e}"))?;
        udp_sock
            .set_nonblocking(true)
            .map_err(|e| format!("UDP set_nonblocking failed: {e}"))?;
        let actual_rcv = unsafe {
            cluster_set_sock_bufs(udp_sock.as_raw_fd(), 16 * 1024 * 1024, 16 * 1024 * 1024)
        };
        let udp_port = udp_sock.local_addr().map_err(|e| e.to_string())?.port();

        // Bind TCP data-plane listener
        let tcp_listener = TcpListener::bind(SocketAddrV4::new(bind_ip, 0))
            .map_err(|e| format!("TCP bind({bind_ip}) failed: {e}"))?;

        #[allow(unused_mut)]
        let mut local_rdma_infos = vec![WireRdmaInfo::default(); num_nodes];

        let loop_rdma_listener = match mode {
            TransportMode::Loopback => Some(
                TcpListener::bind(SocketAddrV4::new(bind_ip, 0))
                    .map_err(|e| format!("Loopback RDMA TCP bind failed: {e}"))?,
            ),
            TransportMode::Rdma => None,
        };

        #[cfg(feature = "rdma")]
        let rdma = match mode {
            TransportMode::Rdma => {
                let fabric = RdmaFabric::new(
                    rdma_dev,
                    rdma_port,
                    bind_ip,
                    rdma_gid_idx,
                    num_nodes,
                    self_idx,
                    APP_SLAB_BYTES,
                )?;
                if self_idx == 0 {
                    eprintln!(
                        "[cluster_bin] RDMA ready: dev={} gid_idx={} mtu={}B udp_rcvbuf={}B",
                        if rdma_dev.is_empty() { "auto" } else { rdma_dev },
                        fabric.gid_index(),
                        fabric.active_mtu_bytes(),
                        actual_rcv
                    );
                }
                for p in 0..num_nodes {
                    if p == self_idx {
                        continue;
                    }
                    let info = fabric.local_info(p)?;
                    local_rdma_infos[p] = WireRdmaInfo {
                        qpn: info.qpn,
                        psn: info.psn,
                        lid: info.lid,
                        gid: info.gid,
                        rkey: info.rkey,
                        slab_addr: info.slab_addr,
                    };
                }
                Some(fabric)
            }
            TransportMode::Loopback => None,
        };

        #[cfg(not(feature = "rdma"))]
        {
            let _ = (rdma_dev, rdma_port, rdma_gid_idx, actual_rcv);
            if mode == TransportMode::Rdma {
                return Err(
                    "Binary built without `--features rdma`; rebuild with `--features rdma` on Linux"
                        .to_string(),
                );
            }
        }

        let loop_slab = if mode == TransportMode::Loopback {
            vec![0u8; APP_SLAB_BYTES]
        } else {
            Vec::new()
        };

        let ctx = Self {
            self_id,
            self_idx,
            num_workers,
            num_aggs,
            num_nodes,
            cfg,
            mode,
            start_instant: Instant::now(),
            udp_sock,
            udp_peers: vec![None; num_nodes],
            udp_addr_map: Vec::with_capacity(num_nodes),
            tcp_peers: (0..num_nodes).map(|_| None).collect(),
            loop_rdma_peers: (0..num_nodes).map(|_| None).collect(),
            #[cfg(feature = "rdma")]
            rdma,
            #[cfg(feature = "rdma")]
            rdma_reasm: (0..num_nodes).map(|_| ReasmState::default()).collect(),
            loop_slab,
            slab_bump: 0,
            next_mr_id: 0,
            local_mrs: HashMap::new(),
            remote_mrs: (0..num_nodes).map(|_| HashMap::new()).collect(),
            timers: BinaryHeap::new(),
            timer_gens: HashMap::new(),
            pending_events: VecDeque::with_capacity(1024),
            completed: None,
            counters: NodeEpochCounters::default(),
        };

        Ok((ctx, udp_port, tcp_listener, loop_rdma_listener, local_rdma_infos))
    }

    /// Connect full-mesh UDP address table, TCP connections, and RDMA RC QPs (or loopback RDMA TCP).
    pub fn connect_mesh(
        &mut self,
        peers: &[PeerEndpoint],
        tcp_listener: TcpListener,
        loop_rdma_listener: Option<TcpListener>,
    ) -> Result<(), String> {
        for p in peers {
            let idx = p.node_idx as usize;
            if idx == self.self_idx || idx >= self.num_nodes {
                continue;
            }
            let addr = SocketAddr::V4(SocketAddrV4::new(p.ipv4, p.udp_port));
            self.udp_peers[idx] = Some(addr);
            let nid = Self::node_id_for(idx, self.num_workers);
            self.udp_addr_map.push((addr, nid));
        }

        // Connect data-plane TCP full mesh: lower idx connects to higher idx
        Self::establish_tcp_mesh(
            self.self_idx,
            self.num_nodes,
            peers,
            tcp_listener,
            false,
            &mut self.tcp_peers,
        )?;

        match self.mode {
            TransportMode::Loopback => {
                let listener = loop_rdma_listener
                    .ok_or_else(|| "missing loopback RDMA listener".to_string())?;
                Self::establish_tcp_mesh(
                    self.self_idx,
                    self.num_nodes,
                    peers,
                    listener,
                    true,
                    &mut self.loop_rdma_peers,
                )?;
            }
            TransportMode::Rdma => {
                #[cfg(feature = "rdma")]
                {
                    let rdma = self.rdma.as_mut().expect("rdma ctx");
                    for p in peers {
                        let idx = p.node_idx as usize;
                        if idx == self.self_idx || idx >= self.num_nodes {
                            continue;
                        }
                        let r = RdmaPeerInfo {
                            qpn: p.rdma_for_me.qpn,
                            psn: p.rdma_for_me.psn,
                            lid: p.rdma_for_me.lid,
                            pad: 0,
                            gid: p.rdma_for_me.gid,
                            rkey: p.rdma_for_me.rkey,
                            pad2: 0,
                            slab_addr: p.rdma_for_me.slab_addr,
                        };
                        rdma.connect_peer(idx, &r)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn establish_tcp_mesh(
        self_idx: usize,
        num_nodes: usize,
        peers: &[PeerEndpoint],
        listener: TcpListener,
        is_loop_rdma: bool,
        slots: &mut [Option<PeerTcpConn>],
    ) -> Result<(), String> {
        let mut to_connect: Vec<(usize, SocketAddrV4)> = Vec::new();
        let mut expected_accepts = 0usize;
        for p in peers {
            let idx = p.node_idx as usize;
            if idx == self_idx || idx >= num_nodes {
                continue;
            }
            let port = if is_loop_rdma {
                p.loop_rdma_port
            } else {
                p.tcp_port
            };
            if self_idx < idx {
                to_connect.push((idx, SocketAddrV4::new(p.ipv4, port)));
            } else {
                expected_accepts += 1;
            }
        }

        // Spawn accept thread so connects & accepts proceed concurrently without deadlock
        let accept_handle = thread::spawn(move || -> Result<Vec<(usize, TcpStream)>, String> {
            let mut accepted = Vec::with_capacity(expected_accepts);
            for _ in 0..expected_accepts {
                let (mut stream, _) = listener
                    .accept()
                    .map_err(|e| format!("mesh accept failed: {e}"))?;
                let mut id_buf = [0u8; 4];
                stream
                    .read_exact(&mut id_buf)
                    .map_err(|e| format!("mesh handshake read failed: {e}"))?;
                let peer_idx = u32::from_le_bytes(id_buf) as usize;
                accepted.push((peer_idx, stream));
            }
            Ok(accepted)
        });

        for (peer_idx, addr) in to_connect {
            let mut stream = None;
            for _attempt in 0..100 {
                match TcpStream::connect(addr) {
                    Ok(s) => {
                        stream = Some(s);
                        break;
                    }
                    Err(_) => thread::sleep(Duration::from_millis(20)),
                }
            }
            let mut s = stream.ok_or_else(|| format!("mesh connect to {addr} timed out"))?;
            s.write_all(&(self_idx as u32).to_le_bytes())
                .map_err(|e| format!("mesh handshake write failed: {e}"))?;
            slots[peer_idx] =
                Some(PeerTcpConn::new(s).map_err(|e| format!("PeerTcpConn init failed: {e}"))?);
        }

        let accepted = accept_handle
            .join()
            .map_err(|_| "mesh accept thread panicked".to_string())??;
        for (peer_idx, s) in accepted {
            slots[peer_idx] =
                Some(PeerTcpConn::new(s).map_err(|e| format!("PeerTcpConn init failed: {e}"))?);
        }
        Ok(())
    }

    pub fn local_mr_entries(&self) -> Vec<MrEntry> {
        self.local_mrs
            .iter()
            .map(|(&mr_id, &(off, len))| MrEntry {
                mr_id,
                slab_offset: off as u64,
                len: len as u64,
            })
            .collect()
    }

    pub fn install_remote_mrs(&mut self, table: &[Vec<MrEntry>]) {
        for (idx, entries) in table.iter().enumerate() {
            if idx < self.remote_mrs.len() {
                self.remote_mrs[idx].clear();
                for e in entries {
                    self.remote_mrs[idx].insert(e.mr_id, (e.slab_offset, e.len));
                }
            }
        }
    }

    pub fn reset_epoch_state(&mut self) {
        self.counters = NodeEpochCounters::default();
        self.completed = None;
    }

    /// Poll all transports non-blocking and enqueue incoming NetEvents into `pending_events`.
    pub fn poll_network(&mut self) -> Result<(), String> {
        self.poll_rdma()?;
        self.poll_udp();
        self.poll_tcp()?;
        Ok(())
    }

    /// Pop the next incoming NetEvent, placing any deferred RDMA WRITE_IMM payload into the
    /// local registered MR slab right at delivery time (matching `SimFabric` causal semantics).
    pub fn pop_next_event(&mut self) -> Option<NetEvent> {
        let ev = self.pending_events.pop_front()?;
        match ev {
            QueuedEvent::Net(net) => Some(net),
            QueuedEvent::DeferredWriteImm {
                src,
                mr_id,
                offset,
                data,
                imm,
            } => {
                let len = data.len();
                if let Some(&(slab_off, mr_len)) = self.local_mrs.get(&mr_id) {
                    if offset.saturating_add(len) <= mr_len {
                        match self.mode {
                            TransportMode::Loopback => {
                                self.loop_slab[slab_off + offset..slab_off + offset + len]
                                    .copy_from_slice(&data);
                            }
                            TransportMode::Rdma => {
                                #[cfg(feature = "rdma")]
                                {
                                    let rdma = self.rdma.as_mut().expect("rdma ctx");
                                    rdma.app_slab_mut()[slab_off + offset..slab_off + offset + len]
                                        .copy_from_slice(&data);
                                }
                            }
                        }
                    }
                }
                Some(NetEvent::RdmaWriteImmRecv {
                    src,
                    mr_id,
                    offset,
                    len,
                    imm,
                })
            }
        }
    }

    pub fn pop_due_timer(&mut self) -> Option<u64> {
        let now = self.now_us();
        while let Some(&Reverse((fire_us, gen, timer_id))) = self.timers.peek() {
            if fire_us > now {
                break;
            }
            self.timers.pop();
            let cur_gen = self.timer_gens.get(&timer_id).copied().unwrap_or(0);
            if cur_gen == gen {
                return Some(timer_id);
            }
        }
        None
    }

    #[inline]
    fn poll_rdma(&mut self) -> Result<(), String> {
        match self.mode {
            TransportMode::Rdma => {
                #[cfg(feature = "rdma")]
                {
                    let mut evs = [RdmaEvent::default(); 64];
                    loop {
                        let n = {
                            let rdma = self.rdma.as_mut().expect("rdma ctx");
                            rdma.poll_cq(&mut evs)
                        };
                        if n < 0 {
                            return Err("RDMA CQ poll error (see stderr)".to_string());
                        }
                        if n == 0 {
                            break;
                        }
                        for ev in &evs[..n as usize] {
                            let p = ev.peer_idx as usize;
                            let src = Self::node_id_for(p, self.num_workers);
                            match ev.kind {
                                RDMA_EV_TX_COMPLETE => {
                                    self.pending_events.push_back(QueuedEvent::Net(
                                        NetEvent::RdmaSendComplete {
                                            dst: src,
                                            wr_id: ev.app_wr_id,
                                        },
                                    ));
                                }
                                RDMA_EV_WRITE_IMM_NOTIFY => {
                                    self.pending_events.push_back(QueuedEvent::Net(
                                        NetEvent::RdmaWriteImmRecv {
                                            src,
                                            mr_id: ev.a,
                                            offset: ev.b as usize,
                                            len: ev.c as usize,
                                            imm: ev.d,
                                        },
                                    ));
                                }
                                RDMA_EV_WRITE_IMM_DATA => {
                                    let mr_id = ev.a;
                                    let offset = ev.b as usize;
                                    let len = ev.c as usize;
                                    let imm = ev.d;
                                    let slice = if len > 0 && !ev.data.is_null() {
                                        unsafe { std::slice::from_raw_parts(ev.data, len) }
                                    } else {
                                        &[]
                                    };
                                    self.pending_events.push_back(QueuedEvent::DeferredWriteImm {
                                        src,
                                        mr_id,
                                        offset,
                                        data: slice.to_vec(),
                                        imm,
                                    });
                                    let rdma = self.rdma.as_mut().expect("rdma ctx");
                                    if rdma.release_rx(p, ev.rx_slot) != 0 {
                                        return Err("rdma_release_rx failed".to_string());
                                    }
                                }
                                RDMA_EV_SEND_CHUNK => {
                                    let total_len = ev.a as usize;
                                    let chunk_off = ev.b as usize;
                                    let chunk_len = ev.c as usize;
                                    let slice = if chunk_len > 0 && !ev.data.is_null() {
                                        unsafe { std::slice::from_raw_parts(ev.data, chunk_len) }
                                    } else {
                                        &[]
                                    };
                                    if chunk_off == 0 && chunk_len == total_len {
                                        self.pending_events.push_back(QueuedEvent::Net(
                                            NetEvent::RdmaSendRecv {
                                                src,
                                                payload: slice.to_vec(),
                                            },
                                        ));
                                    } else {
                                        let re = &mut self.rdma_reasm[p];
                                        if chunk_off == 0 {
                                            re.expected_total = total_len;
                                            re.received = 0;
                                            re.buf.clear();
                                            re.buf.resize(total_len, 0);
                                        }
                                        if chunk_off + chunk_len <= re.buf.len() {
                                            re.buf[chunk_off..chunk_off + chunk_len]
                                                .copy_from_slice(slice);
                                            re.received += chunk_len;
                                        }
                                        if re.received >= re.expected_total && re.expected_total > 0 {
                                            let payload = std::mem::take(&mut re.buf);
                                            re.expected_total = 0;
                                            re.received = 0;
                                            self.pending_events.push_back(QueuedEvent::Net(
                                                NetEvent::RdmaSendRecv { src, payload },
                                            ));
                                        }
                                    }
                                    let rdma = self.rdma.as_mut().expect("rdma ctx");
                                    if rdma.release_rx(p, ev.rx_slot) != 0 {
                                        return Err("rdma_release_rx failed".to_string());
                                    }
                                }
                                _ => {}
                            }
                        }
                        if (n as usize) < 64 {
                            break;
                        }
                    }
                }
                Ok(())
            }
            TransportMode::Loopback => self.poll_loopback_rdma(),
        }
    }

    fn poll_loopback_rdma(&mut self) -> Result<(), String> {
        let mut tmp = [0u8; 65536];
        for p in 0..self.num_nodes {
            let Some(conn) = self.loop_rdma_peers[p].as_mut() else {
                continue;
            };
            conn.flush_tx().map_err(|e| format!("loop_rdma flush peer {p}: {e}"))?;
            loop {
                match conn.stream.read(&mut tmp) {
                    Ok(0) => break,
                    Ok(n) => conn.rx_buf.extend_from_slice(&tmp[..n]),
                    Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => break,
                    Err(e) => return Err(format!("loop_rdma read peer {p}: {e}")),
                }
            }
            let src = Self::node_id_for(p, self.num_workers);
            let mut off = 0usize;
            while off < conn.rx_buf.len() {
                let tag = conn.rx_buf[off];
                if tag == LOOP_TAG_SEND {
                    if conn.rx_buf.len() - off < 5 {
                        break;
                    }
                    let len = u32::from_le_bytes(conn.rx_buf[off + 1..off + 5].try_into().unwrap())
                        as usize;
                    if conn.rx_buf.len() - off < 5 + len {
                        break;
                    }
                    let payload = conn.rx_buf[off + 5..off + 5 + len].to_vec();
                    off += 5 + len;
                    self.pending_events
                        .push_back(QueuedEvent::Net(NetEvent::RdmaSendRecv { src, payload }));
                } else if tag == LOOP_TAG_WRITE_IMM {
                    if conn.rx_buf.len() - off < 17 {
                        break;
                    }
                    let mr_id =
                        u32::from_le_bytes(conn.rx_buf[off + 1..off + 5].try_into().unwrap());
                    let mr_off =
                        u32::from_le_bytes(conn.rx_buf[off + 5..off + 9].try_into().unwrap())
                            as usize;
                    let imm =
                        u32::from_le_bytes(conn.rx_buf[off + 9..off + 13].try_into().unwrap());
                    let len =
                        u32::from_le_bytes(conn.rx_buf[off + 13..off + 17].try_into().unwrap())
                            as usize;
                    if conn.rx_buf.len() - off < 17 + len {
                        break;
                    }
                    let data_start = off + 17;
                    let data = conn.rx_buf[data_start..data_start + len].to_vec();
                    self.pending_events.push_back(QueuedEvent::DeferredWriteImm {
                        src,
                        mr_id,
                        offset: mr_off,
                        data,
                        imm,
                    });
                    off += 17 + len;
                } else {
                    return Err(format!("corrupt loopback RDMA frame tag {tag}"));
                }
            }
            if off > 0 {
                conn.rx_buf.drain(0..off);
            }
        }
        Ok(())
    }

    #[inline]
    fn poll_udp(&mut self) {
        let mut buf = [0u8; 2048];
        for _ in 0..64 {
            match self.udp_sock.recv_from(&mut buf) {
                Ok((n, addr)) => {
                    if let Some(&(_, src)) = self.udp_addr_map.iter().find(|&&(a, _)| a == addr) {
                        self.pending_events.push_back(QueuedEvent::Net(NetEvent::UdpRecv {
                            src,
                            payload: buf[..n].to_vec(),
                        }));
                    }
                }
                Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => break,
                Err(_) => break,
            }
        }
    }

    #[inline]
    fn poll_tcp(&mut self) -> Result<(), String> {
        let mut tmp = [0u8; 65536];
        for p in 0..self.num_nodes {
            let Some(conn) = self.tcp_peers[p].as_mut() else {
                continue;
            };
            conn.flush_tx().map_err(|e| format!("tcp flush peer {p}: {e}"))?;
            loop {
                match conn.stream.read(&mut tmp) {
                    Ok(0) => break,
                    Ok(n) => {
                        let src = Self::node_id_for(p, self.num_workers);
                        self.pending_events.push_back(QueuedEvent::Net(NetEvent::TcpRecv {
                            src,
                            data: tmp[..n].to_vec(),
                        }));
                    }
                    Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => break,
                    Err(e) => return Err(format!("tcp read peer {p}: {e}")),
                }
            }
        }
        Ok(())
    }

    fn account_rdma_tx(&mut self, payload_len: usize) {
        let pmtu = self.cfg.rdma_pmtu_bytes.max(256);
        let num_pkts = (payload_len.max(1) + pmtu - 1) / pmtu;
        self.counters.rdma_wire_bytes += (payload_len + num_pkts * 78) as u64;
        self.counters.rdma_payload_bytes += payload_len as u64;
        self.counters.rdma_wqes += 1;
    }

    /// Flush all pending outbound TCP/loopback-RDMA buffers and poll network once.
    pub fn flush_all_tx(&mut self) -> Result<(), String> {
        for conn in self.tcp_peers.iter_mut().flatten() {
            conn.flush_tx().map_err(|e| format!("tcp flush_all: {e}"))?;
        }
        for conn in self.loop_rdma_peers.iter_mut().flatten() {
            conn.flush_tx()
                .map_err(|e| format!("loop_rdma flush_all: {e}"))?;
        }
        Ok(())
    }
}

impl NodeCtx for ClusterNodeCtx {
    fn self_id(&self) -> NodeId {
        self.self_id
    }

    fn now_us(&self) -> u64 {
        self.start_instant.elapsed().as_micros() as u64
    }

    fn set_timer(&mut self, timer_id: u64, delay_us: u64) {
        let gen = {
            let entry = self.timer_gens.entry(timer_id).or_insert(0);
            *entry = entry.wrapping_add(1);
            *entry
        };
        let fire_us = self.now_us().saturating_add(delay_us.max(1));
        self.timers.push(Reverse((fire_us, gen, timer_id)));
    }

    fn cancel_timer(&mut self, timer_id: u64) {
        if let Some(entry) = self.timer_gens.get_mut(&timer_id) {
            *entry = entry.wrapping_add(1);
        }
    }

    fn udp_send(&mut self, dst: NodeId, payload: &[u8]) -> Result<(), NetError> {
        let t0 = Instant::now();
        if payload.len() > self.cfg.max_udp_payload {
            return Err(NetError::MtuExceeded {
                len: payload.len(),
                max: self.cfg.max_udp_payload,
            });
        }
        let dst_idx = Self::node_idx_for(dst, self.num_workers, self.num_aggs)
            .ok_or(NetError::InvalidDestination)?;
        let Some(addr) = self.udp_peers[dst_idx] else {
            return Err(NetError::InvalidDestination);
        };
        for _ in 0..16 {
            match self.udp_sock.send_to(payload, addr) {
                Ok(_) => break,
                Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                    self.poll_udp();
                }
                Err(_) => break,
            }
        }
        self.counters.udp_wire_bytes += (payload.len() + 66).max(84) as u64;
        self.counters.udp_packets += 1;
        self.counters.net_tx_ns += t0.elapsed().as_nanos() as u64;
        Ok(())
    }

    fn rdma_register_mr(&mut self, size_bytes: usize) -> Result<u32, NetError> {
        if size_bytes == 0 {
            return Err(NetError::MrRegistrationFailed(
                "MR size must be > 0".to_string(),
            ));
        }
        let aligned_off = (self.slab_bump + 63) & !63;
        let end = aligned_off.saturating_add(size_bytes);
        if end > APP_SLAB_BYTES {
            return Err(NetError::MrRegistrationFailed(format!(
                "MR allocation ({end} B) exceeds 4 MiB registered RDMA slab"
            )));
        }
        match self.mode {
            TransportMode::Loopback => {
                self.loop_slab[aligned_off..end].fill(0);
            }
            TransportMode::Rdma => {
                #[cfg(feature = "rdma")]
                {
                    let rdma = self.rdma.as_mut().expect("rdma ctx");
                    rdma.app_slab_mut()[aligned_off..end].fill(0);
                }
            }
        }
        let mr_id = self.next_mr_id;
        self.next_mr_id += 1;
        self.slab_bump = end;
        self.local_mrs.insert(mr_id, (aligned_off, size_bytes));
        Ok(mr_id)
    }

    fn rdma_deregister_mr(&mut self, mr_id: u32) -> Result<(), NetError> {
        self.local_mrs
            .remove(&mr_id)
            .map(|_| ())
            .ok_or(NetError::UnknownMr(mr_id))
    }

    fn rdma_mr_read(&self, mr_id: u32) -> Result<&[u8], NetError> {
        let &(off, len) = self.local_mrs.get(&mr_id).ok_or(NetError::UnknownMr(mr_id))?;
        match self.mode {
            TransportMode::Loopback => Ok(&self.loop_slab[off..off + len]),
            TransportMode::Rdma => {
                #[cfg(feature = "rdma")]
                {
                    let rdma = self.rdma.as_ref().expect("rdma ctx");
                    Ok(&rdma.app_slab()[off..off + len])
                }
                #[cfg(not(feature = "rdma"))]
                Err(NetError::UnknownMr(mr_id))
            }
        }
    }

    fn rdma_mr_write_local(&mut self, mr_id: u32) -> Result<&mut [u8], NetError> {
        let &(off, len) = self.local_mrs.get(&mr_id).ok_or(NetError::UnknownMr(mr_id))?;
        match self.mode {
            TransportMode::Loopback => Ok(&mut self.loop_slab[off..off + len]),
            TransportMode::Rdma => {
                #[cfg(feature = "rdma")]
                {
                    let rdma = self.rdma.as_mut().expect("rdma ctx");
                    Ok(&mut rdma.app_slab_mut()[off..off + len])
                }
                #[cfg(not(feature = "rdma"))]
                Err(NetError::UnknownMr(mr_id))
            }
        }
    }

    fn rdma_write_with_imm(
        &mut self,
        dst: NodeId,
        remote_mr_id: u32,
        remote_offset: usize,
        data: &[u8],
        imm: u32,
        wr_id: u64,
    ) -> Result<(), NetError> {
        let t0 = Instant::now();
        if data.len() > MAX_RDMA_MSG_BYTES {
            return Err(NetError::InvalidPayloadSize {
                len: data.len(),
                max: MAX_RDMA_MSG_BYTES,
            });
        }
        let dst_idx = Self::node_idx_for(dst, self.num_workers, self.num_aggs)
            .ok_or(NetError::InvalidDestination)?;
        if dst_idx == self.self_idx {
            return Err(NetError::InvalidDestination);
        }
        #[allow(unused_variables)]
        let &(mr_slab_off, mr_len) = self.remote_mrs[dst_idx]
            .get(&remote_mr_id)
            .ok_or(NetError::InvalidMrAccess)?;
        if (remote_offset as u64).saturating_add(data.len() as u64) > mr_len {
            return Err(NetError::InvalidMrAccess);
        }

        match self.mode {
            TransportMode::Loopback => {
                let conn = self.loop_rdma_peers[dst_idx]
                    .as_mut()
                    .ok_or(NetError::InvalidDestination)?;
                conn.tx_buf.push(LOOP_TAG_WRITE_IMM);
                conn.tx_buf.extend_from_slice(&remote_mr_id.to_le_bytes());
                conn.tx_buf
                    .extend_from_slice(&(remote_offset as u32).to_le_bytes());
                conn.tx_buf.extend_from_slice(&imm.to_le_bytes());
                conn.tx_buf
                    .extend_from_slice(&(data.len() as u32).to_le_bytes());
                conn.tx_buf.extend_from_slice(data);
                let _ = conn.flush_tx();
                while self.loop_rdma_peers[dst_idx]
                    .as_ref()
                    .map(|c| c.pending_tx_bytes() > 2 * 1024 * 1024)
                    .unwrap_or(false)
                {
                    let _ = self.poll_loopback_rdma();
                }
                if wr_id != 0 {
                    self.pending_events
                        .push_back(QueuedEvent::Net(NetEvent::RdmaSendComplete { dst, wr_id }));
                }
            }
            TransportMode::Rdma => {
                #[cfg(feature = "rdma")]
                {
                    let _ = self.poll_rdma();
                    let total_len = data.len();
                    if total_len <= RDMA_MAX_CHUNK {
                        // Causal FIFO RDMA RC delivery into remote MR (prevents ring overwrite
                        // under OS scheduling jitter while preserving exact SimFabric semantics).
                        loop {
                            let rc = self.rdma.as_mut().expect("rdma").post_write_imm_fifo(
                                dst_idx,
                                remote_mr_id,
                                remote_offset as u32,
                                data,
                                imm,
                                wr_id,
                            );
                            if rc == 0 {
                                break;
                            }
                            if rc == ERR_EAGAIN {
                                let _ = self.poll_rdma();
                                continue;
                            }
                            return Err(NetError::InvalidMrAccess);
                        }
                    } else {
                        let mut off = 0usize;
                        while total_len.saturating_sub(off) > RDMA_SLOT_SIZE {
                            let chunk = &data[off..off + RDMA_SLOT_SIZE];
                            let remote_slab_off = mr_slab_off + (remote_offset + off) as u64;
                            loop {
                                let rc = self
                                    .rdma
                                    .as_mut()
                                    .expect("rdma")
                                    .post_write_chunk(dst_idx, remote_slab_off, chunk);
                                if rc == 0 {
                                    break;
                                }
                                if rc == ERR_EAGAIN {
                                    let _ = self.poll_rdma();
                                    continue;
                                }
                                return Err(NetError::InvalidMrAccess);
                            }
                            off += RDMA_SLOT_SIZE;
                        }
                        let final_chunk = &data[off..];
                        let remote_slab_off = mr_slab_off + (remote_offset + off) as u64;
                        loop {
                            let rc = self.rdma.as_mut().expect("rdma").post_write_imm_final(
                                dst_idx,
                                remote_slab_off,
                                final_chunk,
                                remote_mr_id,
                                remote_offset as u32,
                                total_len as u32,
                                imm,
                                wr_id,
                            );
                            if rc == 0 {
                                break;
                            }
                            if rc == ERR_EAGAIN {
                                let _ = self.poll_rdma();
                                continue;
                            }
                            return Err(NetError::InvalidMrAccess);
                        }
                    }
                }
            }
        }
        self.account_rdma_tx(data.len());
        self.counters.net_tx_ns += t0.elapsed().as_nanos() as u64;
        Ok(())
    }

    fn rdma_send(&mut self, dst: NodeId, data: &[u8], wr_id: u64) -> Result<(), NetError> {
        let t0 = Instant::now();
        if data.len() > MAX_RDMA_MSG_BYTES {
            return Err(NetError::InvalidPayloadSize {
                len: data.len(),
                max: MAX_RDMA_MSG_BYTES,
            });
        }
        let dst_idx = Self::node_idx_for(dst, self.num_workers, self.num_aggs)
            .ok_or(NetError::InvalidDestination)?;
        if dst_idx == self.self_idx {
            return Err(NetError::InvalidDestination);
        }

        match self.mode {
            TransportMode::Loopback => {
                let conn = self.loop_rdma_peers[dst_idx]
                    .as_mut()
                    .ok_or(NetError::InvalidDestination)?;
                conn.tx_buf.push(LOOP_TAG_SEND);
                conn.tx_buf
                    .extend_from_slice(&(data.len() as u32).to_le_bytes());
                conn.tx_buf.extend_from_slice(data);
                let _ = conn.flush_tx();
                while self.loop_rdma_peers[dst_idx]
                    .as_ref()
                    .map(|c| c.pending_tx_bytes() > 2 * 1024 * 1024)
                    .unwrap_or(false)
                {
                    let _ = self.poll_loopback_rdma();
                }
                if wr_id != 0 {
                    self.pending_events
                        .push_back(QueuedEvent::Net(NetEvent::RdmaSendComplete { dst, wr_id }));
                }
            }
            TransportMode::Rdma => {
                #[cfg(feature = "rdma")]
                {
                    // Opportunistically drain CQ so RX buffers stay full & TX slots recycle
                    let _ = self.poll_rdma();
                    let total_len = data.len();
                    if total_len == 0 {
                        loop {
                            let rc = self.rdma.as_mut().expect("rdma").post_send_chunk(
                                dst_idx, 0, 0, &[], wr_id,
                            );
                            if rc == 0 {
                                break;
                            }
                            if rc == ERR_EAGAIN {
                                let _ = self.poll_rdma();
                                continue;
                            }
                            return Err(NetError::InvalidDestination);
                        }
                    } else {
                        let mut off = 0usize;
                        while off < total_len {
                            let end = (off + RDMA_MAX_CHUNK).min(total_len);
                            let is_last = end == total_len;
                            let chunk = &data[off..end];
                            loop {
                                let rc = self.rdma.as_mut().expect("rdma").post_send_chunk(
                                    dst_idx,
                                    total_len as u32,
                                    off as u32,
                                    chunk,
                                    if is_last { wr_id } else { 0 },
                                );
                                if rc == 0 {
                                    break;
                                }
                                if rc == ERR_EAGAIN {
                                    let _ = self.poll_rdma();
                                    continue;
                                }
                                return Err(NetError::InvalidDestination);
                            }
                            off = end;
                        }
                    }
                }
            }
        }
        self.account_rdma_tx(data.len());
        self.counters.net_tx_ns += t0.elapsed().as_nanos() as u64;
        Ok(())
    }

    fn tcp_send(&mut self, dst: NodeId, data: &[u8]) -> Result<(), NetError> {
        let t0 = Instant::now();
        if data.is_empty() || data.len() > MAX_TCP_SEND_BYTES {
            return Err(NetError::InvalidPayloadSize {
                len: data.len(),
                max: MAX_TCP_SEND_BYTES,
            });
        }
        let dst_idx = Self::node_idx_for(dst, self.num_workers, self.num_aggs)
            .ok_or(NetError::InvalidDestination)?;
        if dst_idx == self.self_idx {
            return Err(NetError::InvalidDestination);
        }
        let conn = self.tcp_peers[dst_idx]
            .as_mut()
            .ok_or(NetError::InvalidDestination)?;
        conn.tx_buf.extend_from_slice(data);
        let _ = conn.flush_tx();
        while self.tcp_peers[dst_idx]
            .as_ref()
            .map(|c| c.pending_tx_bytes() > 2 * 1024 * 1024)
            .unwrap_or(false)
        {
            let _ = self.poll_tcp();
        }
        let num_segs = (data.len() + 1447) / 1448;
        self.counters.tcp_wire_bytes += (data.len() + num_segs * 90) as u64;
        self.counters.tcp_segments += num_segs as u64;
        self.counters.net_tx_ns += t0.elapsed().as_nanos() as u64;
        Ok(())
    }

    fn complete_epoch(&mut self, epoch: u64, reduced: Vec<f32>) {
        if self.completed.is_none() {
            self.completed = Some((epoch, reduced));
        }
    }
}
