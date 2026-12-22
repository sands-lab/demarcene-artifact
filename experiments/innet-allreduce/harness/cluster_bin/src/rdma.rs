//! Safe FFI bindings to `csrc/rdma_shim.c` (compiled only when `--features rdma` is enabled).

#![cfg(feature = "rdma")]

use std::ffi::CString;
use std::net::Ipv4Addr;
use std::os::raw::{c_char, c_int};
use std::slice;

pub const RDMA_SLOT_SIZE: usize = 264 * 1024;
pub const RDMA_HDR_SIZE: usize = 20;
pub const RDMA_MAX_CHUNK: usize = RDMA_SLOT_SIZE - RDMA_HDR_SIZE;

pub const RDMA_EV_SEND_CHUNK: c_int = 1;
pub const RDMA_EV_WRITE_IMM_NOTIFY: c_int = 2;
pub const RDMA_EV_TX_COMPLETE: c_int = 3;
pub const RDMA_EV_WRITE_IMM_DATA: c_int = 4;

pub const ERR_EAGAIN: c_int = -11;

#[repr(C)]
pub struct RdmaCtxRaw {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RdmaPeerInfo {
    pub qpn: u32,
    pub psn: u32,
    pub lid: u16,
    pub pad: u16,
    pub gid: [u8; 16],
    pub rkey: u32,
    pub pad2: u32,
    pub slab_addr: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RdmaEvent {
    pub kind: c_int,
    pub peer_idx: c_int,
    pub rx_slot: c_int,
    pub a: u32,
    pub b: u32,
    pub c: u32,
    pub d: u32,
    pub app_wr_id: u64,
    pub data: *const u8,
}

impl Default for RdmaEvent {
    fn default() -> Self {
        Self {
            kind: 0,
            peer_idx: 0,
            rx_slot: -1,
            a: 0,
            b: 0,
            c: 0,
            d: 0,
            app_wr_id: 0,
            data: std::ptr::null(),
        }
    }
}

extern "C" {
    fn rdma_ctx_create(
        dev_name: *const c_char,
        port_num: c_int,
        bind_ipv4_be: u32,
        force_gid_idx: c_int,
        num_nodes: c_int,
        self_idx: c_int,
        app_slab_size: usize,
    ) -> *mut RdmaCtxRaw;
    fn rdma_ctx_destroy(ctx: *mut RdmaCtxRaw);
    fn rdma_app_slab_ptr(ctx: *mut RdmaCtxRaw) -> *mut u8;
    fn rdma_app_slab_len(ctx: *mut RdmaCtxRaw) -> usize;
    fn rdma_gid_index(ctx: *mut RdmaCtxRaw) -> c_int;
    fn rdma_active_mtu_bytes(ctx: *mut RdmaCtxRaw) -> c_int;
    fn rdma_get_local_info(ctx: *mut RdmaCtxRaw, peer_idx: c_int, out: *mut RdmaPeerInfo) -> c_int;
    fn rdma_connect_peer(ctx: *mut RdmaCtxRaw, peer_idx: c_int, remote: *const RdmaPeerInfo) -> c_int;
    fn rdma_post_send_chunk(
        ctx: *mut RdmaCtxRaw,
        peer_idx: c_int,
        total_len: u32,
        chunk_off: u32,
        chunk_len: u32,
        data: *const u8,
        app_wr_id: u64,
    ) -> c_int;
    fn rdma_post_write_chunk(
        ctx: *mut RdmaCtxRaw,
        peer_idx: c_int,
        remote_slab_offset: u64,
        data: *const u8,
        len: u32,
    ) -> c_int;
    fn rdma_post_write_imm_final(
        ctx: *mut RdmaCtxRaw,
        peer_idx: c_int,
        remote_slab_offset: u64,
        data: *const u8,
        chunk_len: u32,
        mr_id: u32,
        mr_offset: u32,
        total_len: u32,
        imm: u32,
        app_wr_id: u64,
    ) -> c_int;
    fn rdma_post_write_imm_fifo(
        ctx: *mut RdmaCtxRaw,
        peer_idx: c_int,
        mr_id: u32,
        mr_offset: u32,
        data: *const u8,
        len: u32,
        imm: u32,
        app_wr_id: u64,
    ) -> c_int;
    fn rdma_poll_cq(ctx: *mut RdmaCtxRaw, events: *mut RdmaEvent, max_events: c_int) -> c_int;
    fn rdma_release_rx(ctx: *mut RdmaCtxRaw, peer_idx: c_int, rx_slot: c_int) -> c_int;
}

pub struct RdmaFabric {
    raw: *mut RdmaCtxRaw,
}

impl RdmaFabric {
    pub fn new(
        dev_name: &str,
        port_num: i32,
        bind_ip: Ipv4Addr,
        force_gid_idx: i32,
        num_nodes: usize,
        self_idx: usize,
        app_slab_size: usize,
    ) -> Result<Self, String> {
        let c_dev = CString::new(dev_name).map_err(|e| e.to_string())?;
        let ipv4_be = u32::from_ne_bytes(bind_ip.octets());
        let raw = unsafe {
            rdma_ctx_create(
                c_dev.as_ptr(),
                port_num as c_int,
                ipv4_be,
                force_gid_idx as c_int,
                num_nodes as c_int,
                self_idx as c_int,
                app_slab_size,
            )
        };
        if raw.is_null() {
            Err("rdma_ctx_create failed (see stderr)".to_string())
        } else {
            Ok(Self { raw })
        }
    }

    pub fn gid_index(&self) -> i32 {
        unsafe { rdma_gid_index(self.raw) as i32 }
    }

    pub fn active_mtu_bytes(&self) -> usize {
        unsafe { rdma_active_mtu_bytes(self.raw) as usize }
    }

    pub fn app_slab(&self) -> &[u8] {
        unsafe {
            let ptr = rdma_app_slab_ptr(self.raw);
            let len = rdma_app_slab_len(self.raw);
            slice::from_raw_parts(ptr, len)
        }
    }

    pub fn app_slab_mut(&mut self) -> &mut [u8] {
        unsafe {
            let ptr = rdma_app_slab_ptr(self.raw);
            let len = rdma_app_slab_len(self.raw);
            slice::from_raw_parts_mut(ptr, len)
        }
    }

    pub fn local_info(&self, peer_idx: usize) -> Result<RdmaPeerInfo, String> {
        let mut info = RdmaPeerInfo::default();
        let rc = unsafe { rdma_get_local_info(self.raw, peer_idx as c_int, &mut info) };
        if rc != 0 {
            Err(format!("rdma_get_local_info({peer_idx}) failed: {rc}"))
        } else {
            Ok(info)
        }
    }

    pub fn connect_peer(&mut self, peer_idx: usize, remote: &RdmaPeerInfo) -> Result<(), String> {
        let rc = unsafe { rdma_connect_peer(self.raw, peer_idx as c_int, remote) };
        if rc != 0 {
            Err(format!("rdma_connect_peer({peer_idx}) failed: {rc}"))
        } else {
            Ok(())
        }
    }

    pub fn post_send_chunk(
        &mut self,
        peer_idx: usize,
        total_len: u32,
        chunk_off: u32,
        data: &[u8],
        app_wr_id: u64,
    ) -> c_int {
        let ptr = if data.is_empty() {
            std::ptr::null()
        } else {
            data.as_ptr()
        };
        unsafe {
            rdma_post_send_chunk(
                self.raw,
                peer_idx as c_int,
                total_len,
                chunk_off,
                data.len() as u32,
                ptr,
                app_wr_id,
            )
        }
    }

    pub fn post_write_chunk(
        &mut self,
        peer_idx: usize,
        remote_slab_offset: u64,
        data: &[u8],
    ) -> c_int {
        let ptr = if data.is_empty() {
            std::ptr::null()
        } else {
            data.as_ptr()
        };
        unsafe {
            rdma_post_write_chunk(
                self.raw,
                peer_idx as c_int,
                remote_slab_offset,
                ptr,
                data.len() as u32,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn post_write_imm_final(
        &mut self,
        peer_idx: usize,
        remote_slab_offset: u64,
        data: &[u8],
        mr_id: u32,
        mr_offset: u32,
        total_len: u32,
        imm: u32,
        app_wr_id: u64,
    ) -> c_int {
        let ptr = if data.is_empty() {
            std::ptr::null()
        } else {
            data.as_ptr()
        };
        unsafe {
            rdma_post_write_imm_final(
                self.raw,
                peer_idx as c_int,
                remote_slab_offset,
                ptr,
                data.len() as u32,
                mr_id,
                mr_offset,
                total_len,
                imm,
                app_wr_id,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn post_write_imm_fifo(
        &mut self,
        peer_idx: usize,
        mr_id: u32,
        mr_offset: u32,
        data: &[u8],
        imm: u32,
        app_wr_id: u64,
    ) -> c_int {
        let ptr = if data.is_empty() {
            std::ptr::null()
        } else {
            data.as_ptr()
        };
        unsafe {
            rdma_post_write_imm_fifo(
                self.raw,
                peer_idx as c_int,
                mr_id,
                mr_offset,
                ptr,
                data.len() as u32,
                imm,
                app_wr_id,
            )
        }
    }

    pub fn poll_cq(&mut self, buf: &mut [RdmaEvent]) -> c_int {
        unsafe { rdma_poll_cq(self.raw, buf.as_mut_ptr(), buf.len() as c_int) }
    }

    pub fn release_rx(&mut self, peer_idx: usize, rx_slot: c_int) -> c_int {
        unsafe { rdma_release_rx(self.raw, peer_idx as c_int, rx_slot) }
    }
}

impl Drop for RdmaFabric {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { rdma_ctx_destroy(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}
