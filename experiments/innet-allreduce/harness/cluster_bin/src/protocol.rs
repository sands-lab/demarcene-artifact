//! Binary control-plane protocol between Rank 0 (Coordinator) and all cluster nodes
//! over persistent TCP sockets on the `fabric` network.

use std::io::{self, Read, Write};
use std::net::{Ipv4Addr, TcpStream};

pub const CTRL_HELLO: u8 = 1;
pub const CTRL_MESH: u8 = 2;
pub const CTRL_MR_INFO: u8 = 3;
pub const CTRL_MR_TABLE: u8 = 4;
pub const CTRL_EPOCH_READY: u8 = 5;
pub const CTRL_EPOCH_GO: u8 = 6;
pub const CTRL_WORKER_DONE: u8 = 7;
pub const CTRL_EPOCH_STOP: u8 = 8;
pub const CTRL_AGG_STATS: u8 = 9;
pub const CTRL_SHUTDOWN: u8 = 10;

#[derive(Debug, Clone, Copy, Default)]
pub struct WireRdmaInfo {
    pub qpn: u32,
    pub psn: u32,
    pub lid: u16,
    pub gid: [u8; 16],
    pub rkey: u32,
    pub slab_addr: u64,
}

impl WireRdmaInfo {
    pub fn write_to(&self, buf: &mut Vec<u8>) {
        buf.extend_from_slice(&self.qpn.to_le_bytes());
        buf.extend_from_slice(&self.psn.to_le_bytes());
        buf.extend_from_slice(&self.lid.to_le_bytes());
        buf.extend_from_slice(&self.gid);
        buf.extend_from_slice(&self.rkey.to_le_bytes());
        buf.extend_from_slice(&self.slab_addr.to_le_bytes());
    }

    pub fn read_from(b: &[u8], off: &mut usize) -> io::Result<Self> {
        if *off + 38 > b.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "WireRdmaInfo"));
        }
        let qpn = read_u32(b, off);
        let psn = read_u32(b, off);
        let lid = read_u16(b, off);
        let mut gid = [0u8; 16];
        gid.copy_from_slice(&b[*off..*off + 16]);
        *off += 16;
        let rkey = read_u32(b, off);
        let slab_addr = read_u64(b, off);
        Ok(Self {
            qpn,
            psn,
            lid,
            gid,
            rkey,
            slab_addr,
        })
    }
}

#[derive(Debug, Clone)]
pub struct NodeHello {
    pub node_idx: u32,
    pub ipv4: Ipv4Addr,
    pub udp_port: u16,
    pub tcp_port: u16,
    pub loop_rdma_port: u16,
    pub rdma_infos: Vec<WireRdmaInfo>, // indexed by peer_idx (len == num_nodes)
}

#[derive(Debug, Clone)]
pub struct PeerEndpoint {
    pub node_idx: u32,
    pub ipv4: Ipv4Addr,
    pub udp_port: u16,
    pub tcp_port: u16,
    pub loop_rdma_port: u16,
    /// Remote peer's RDMA QP info specifically dedicated to talking to `self`.
    pub rdma_for_me: WireRdmaInfo,
}

#[derive(Debug, Clone, Copy)]
pub struct MrEntry {
    pub mr_id: u32,
    pub slab_offset: u64,
    pub len: u64,
}

#[derive(Debug, Clone, Default)]
pub struct EpochReport {
    pub node_idx: u32,
    pub epoch: u64,
    pub wall_ns: u64,
    pub callback_total_ns: u64,
    pub net_tx_ns: u64,
    pub rdma_wire_bytes: u64,
    pub rdma_payload_bytes: u64,
    pub rdma_wqes: u64,
    pub udp_wire_bytes: u64,
    pub udp_packets: u64,
    pub tcp_wire_bytes: u64,
    pub tcp_segments: u64,
    pub numerical_ok: bool,
    pub max_abs_err: f64,
    pub max_rel_err: f64,
    pub error_detail: String,
}

#[inline]
pub fn read_u16(b: &[u8], off: &mut usize) -> u16 {
    let v = u16::from_le_bytes([b[*off], b[*off + 1]]);
    *off += 2;
    v
}
#[inline]
pub fn read_u32(b: &[u8], off: &mut usize) -> u32 {
    let v = u32::from_le_bytes(b[*off..*off + 4].try_into().unwrap());
    *off += 4;
    v
}
#[inline]
pub fn read_u64(b: &[u8], off: &mut usize) -> u64 {
    let v = u64::from_le_bytes(b[*off..*off + 8].try_into().unwrap());
    *off += 8;
    v
}
#[inline]
pub fn read_f64(b: &[u8], off: &mut usize) -> f64 {
    f64::from_bits(read_u64(b, off))
}

pub fn send_frame(stream: &mut TcpStream, tag: u8, payload: &[u8]) -> io::Result<()> {
    let mut hdr = [0u8; 5];
    hdr[0] = tag;
    hdr[1..5].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    stream.write_all(&hdr)?;
    if !payload.is_empty() {
        stream.write_all(payload)?;
    }
    Ok(())
}

pub fn recv_frame(stream: &mut TcpStream) -> io::Result<(u8, Vec<u8>)> {
    let mut hdr = [0u8; 5];
    stream.read_exact(&mut hdr)?;
    let tag = hdr[0];
    let len = u32::from_le_bytes(hdr[1..5].try_into().unwrap()) as usize;
    let mut payload = vec![0u8; len];
    if len > 0 {
        stream.read_exact(&mut payload)?;
    }
    Ok((tag, payload))
}

/// Non-blocking check for a control frame on a stream currently in non-blocking mode.
/// Buffers partial reads in `rx_buf` until a full frame is available.
pub fn try_recv_frame_nonblocking(
    stream: &mut TcpStream,
    rx_buf: &mut Vec<u8>,
) -> io::Result<Option<(u8, Vec<u8>)>> {
    let mut tmp = [0u8; 4096];
    loop {
        match stream.read(&mut tmp) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "control socket closed",
                ));
            }
            Ok(n) => rx_buf.extend_from_slice(&tmp[..n]),
            Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => break,
            Err(e) => return Err(e),
        }
    }
    if rx_buf.len() >= 5 {
        let len = u32::from_le_bytes(rx_buf[1..5].try_into().unwrap()) as usize;
        if rx_buf.len() >= 5 + len {
            let tag = rx_buf[0];
            let payload = rx_buf[5..5 + len].to_vec();
            rx_buf.drain(0..5 + len);
            return Ok(Some((tag, payload)));
        }
    }
    Ok(None)
}

pub fn encode_hello(h: &NodeHello) -> Vec<u8> {
    let mut b = Vec::with_capacity(18 + h.rdma_infos.len() * 38);
    b.extend_from_slice(&h.node_idx.to_le_bytes());
    b.extend_from_slice(&h.ipv4.octets());
    b.extend_from_slice(&h.udp_port.to_le_bytes());
    b.extend_from_slice(&h.tcp_port.to_le_bytes());
    b.extend_from_slice(&h.loop_rdma_port.to_le_bytes());
    b.extend_from_slice(&(h.rdma_infos.len() as u32).to_le_bytes());
    for info in &h.rdma_infos {
        info.write_to(&mut b);
    }
    b
}

pub fn decode_hello(b: &[u8]) -> io::Result<NodeHello> {
    let mut off = 0;
    if b.len() < 18 {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "NodeHello"));
    }
    let node_idx = read_u32(b, &mut off);
    let ipv4 = Ipv4Addr::new(b[off], b[off + 1], b[off + 2], b[off + 3]);
    off += 4;
    let udp_port = read_u16(b, &mut off);
    let tcp_port = read_u16(b, &mut off);
    let loop_rdma_port = read_u16(b, &mut off);
    let count = read_u32(b, &mut off) as usize;
    let mut rdma_infos = Vec::with_capacity(count);
    for _ in 0..count {
        rdma_infos.push(WireRdmaInfo::read_from(b, &mut off)?);
    }
    Ok(NodeHello {
        node_idx,
        ipv4,
        udp_port,
        tcp_port,
        loop_rdma_port,
        rdma_infos,
    })
}

pub fn encode_mesh(peers: &[PeerEndpoint]) -> Vec<u8> {
    let mut b = Vec::with_capacity(4 + peers.len() * 52);
    b.extend_from_slice(&(peers.len() as u32).to_le_bytes());
    for p in peers {
        b.extend_from_slice(&p.node_idx.to_le_bytes());
        b.extend_from_slice(&p.ipv4.octets());
        b.extend_from_slice(&p.udp_port.to_le_bytes());
        b.extend_from_slice(&p.tcp_port.to_le_bytes());
        b.extend_from_slice(&p.loop_rdma_port.to_le_bytes());
        p.rdma_for_me.write_to(&mut b);
    }
    b
}

pub fn decode_mesh(b: &[u8]) -> io::Result<Vec<PeerEndpoint>> {
    let mut off = 0;
    if b.len() < 4 {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "Mesh"));
    }
    let count = read_u32(b, &mut off) as usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let node_idx = read_u32(b, &mut off);
        let ipv4 = Ipv4Addr::new(b[off], b[off + 1], b[off + 2], b[off + 3]);
        off += 4;
        let udp_port = read_u16(b, &mut off);
        let tcp_port = read_u16(b, &mut off);
        let loop_rdma_port = read_u16(b, &mut off);
        let rdma_for_me = WireRdmaInfo::read_from(b, &mut off)?;
        out.push(PeerEndpoint {
            node_idx,
            ipv4,
            udp_port,
            tcp_port,
            loop_rdma_port,
            rdma_for_me,
        });
    }
    Ok(out)
}

pub fn encode_mr_list(node_idx: u32, mrs: &[MrEntry]) -> Vec<u8> {
    let mut b = Vec::with_capacity(8 + mrs.len() * 20);
    b.extend_from_slice(&node_idx.to_le_bytes());
    b.extend_from_slice(&(mrs.len() as u32).to_le_bytes());
    for m in mrs {
        b.extend_from_slice(&m.mr_id.to_le_bytes());
        b.extend_from_slice(&m.slab_offset.to_le_bytes());
        b.extend_from_slice(&m.len.to_le_bytes());
    }
    b
}

pub fn decode_mr_list(b: &[u8]) -> io::Result<(u32, Vec<MrEntry>)> {
    let mut off = 0;
    let node_idx = read_u32(b, &mut off);
    let cnt = read_u32(b, &mut off) as usize;
    let mut mrs = Vec::with_capacity(cnt);
    for _ in 0..cnt {
        let mr_id = read_u32(b, &mut off);
        let slab_offset = read_u64(b, &mut off);
        let len = read_u64(b, &mut off);
        mrs.push(MrEntry {
            mr_id,
            slab_offset,
            len,
        });
    }
    Ok((node_idx, mrs))
}

pub fn encode_mr_table(all: &[Vec<MrEntry>]) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&(all.len() as u32).to_le_bytes());
    for list in all {
        b.extend_from_slice(&(list.len() as u32).to_le_bytes());
        for m in list {
            b.extend_from_slice(&m.mr_id.to_le_bytes());
            b.extend_from_slice(&m.slab_offset.to_le_bytes());
            b.extend_from_slice(&m.len.to_le_bytes());
        }
    }
    b
}

pub fn decode_mr_table(b: &[u8]) -> io::Result<Vec<Vec<MrEntry>>> {
    let mut off = 0;
    let n = read_u32(b, &mut off) as usize;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let cnt = read_u32(b, &mut off) as usize;
        let mut list = Vec::with_capacity(cnt);
        for _ in 0..cnt {
            let mr_id = read_u32(b, &mut off);
            let slab_offset = read_u64(b, &mut off);
            let len = read_u64(b, &mut off);
            list.push(MrEntry {
                mr_id,
                slab_offset,
                len,
            });
        }
        out.push(list);
    }
    Ok(out)
}

pub fn encode_epoch_report(r: &EpochReport) -> Vec<u8> {
    let err_bytes = r.error_detail.as_bytes();
    let mut b = Vec::with_capacity(117 + err_bytes.len());
    b.extend_from_slice(&r.node_idx.to_le_bytes());
    b.extend_from_slice(&r.epoch.to_le_bytes());
    b.extend_from_slice(&r.wall_ns.to_le_bytes());
    b.extend_from_slice(&r.callback_total_ns.to_le_bytes());
    b.extend_from_slice(&r.net_tx_ns.to_le_bytes());
    b.extend_from_slice(&r.rdma_wire_bytes.to_le_bytes());
    b.extend_from_slice(&r.rdma_payload_bytes.to_le_bytes());
    b.extend_from_slice(&r.rdma_wqes.to_le_bytes());
    b.extend_from_slice(&r.udp_wire_bytes.to_le_bytes());
    b.extend_from_slice(&r.udp_packets.to_le_bytes());
    b.extend_from_slice(&r.tcp_wire_bytes.to_le_bytes());
    b.extend_from_slice(&r.tcp_segments.to_le_bytes());
    b.push(u8::from(r.numerical_ok));
    b.extend_from_slice(&r.max_abs_err.to_bits().to_le_bytes());
    b.extend_from_slice(&r.max_rel_err.to_bits().to_le_bytes());
    b.extend_from_slice(&(err_bytes.len() as u32).to_le_bytes());
    b.extend_from_slice(err_bytes);
    b
}

pub fn decode_epoch_report(b: &[u8]) -> io::Result<EpochReport> {
    let mut off = 0;
    let node_idx = read_u32(b, &mut off);
    let epoch = read_u64(b, &mut off);
    let wall_ns = read_u64(b, &mut off);
    let callback_total_ns = read_u64(b, &mut off);
    let net_tx_ns = read_u64(b, &mut off);
    let rdma_wire_bytes = read_u64(b, &mut off);
    let rdma_payload_bytes = read_u64(b, &mut off);
    let rdma_wqes = read_u64(b, &mut off);
    let udp_wire_bytes = read_u64(b, &mut off);
    let udp_packets = read_u64(b, &mut off);
    let tcp_wire_bytes = read_u64(b, &mut off);
    let tcp_segments = read_u64(b, &mut off);
    let numerical_ok = b[off] != 0;
    off += 1;
    let max_abs_err = read_f64(b, &mut off);
    let max_rel_err = read_f64(b, &mut off);
    let err_len = read_u32(b, &mut off) as usize;
    let error_detail = String::from_utf8_lossy(&b[off..off + err_len]).to_string();
    Ok(EpochReport {
        node_idx,
        epoch,
        wall_ns,
        callback_total_ns,
        net_tx_ns,
        rdma_wire_bytes,
        rdma_payload_bytes,
        rdma_wqes,
        udp_wire_bytes,
        udp_packets,
        tcp_wire_bytes,
        tcp_segments,
        numerical_ok,
        max_abs_err,
        max_rel_err,
        error_detail,
    })
}
