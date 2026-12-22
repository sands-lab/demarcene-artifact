#ifndef RDMA_SHIM_H
#define RDMA_SHIM_H

#include <stddef.h>
#include <stdint.h>

#define RDMA_MAX_PEERS 32
#define RDMA_SLOT_SIZE (264 * 1024)
#define RDMA_HDR_SIZE  20
#define RDMA_MAX_CHUNK (RDMA_SLOT_SIZE - RDMA_HDR_SIZE)

#define RDMA_TAG_SEND_CHUNK       1u
#define RDMA_TAG_WRITE_IMM_NOTIFY 2u
#define RDMA_TAG_WRITE_IMM_DATA   3u

#define RDMA_EV_SEND_CHUNK        1
#define RDMA_EV_WRITE_IMM_NOTIFY  2
#define RDMA_EV_TX_COMPLETE       3
#define RDMA_EV_WRITE_IMM_DATA    4

typedef struct rdma_ctx rdma_ctx_t;

typedef struct {
    uint32_t qpn;
    uint32_t psn;
    uint16_t lid;
    uint16_t pad;
    uint8_t  gid[16];
    uint32_t rkey;
    uint32_t pad2;
    uint64_t slab_addr;
} rdma_peer_info_t;

typedef struct {
    int            kind;       // RDMA_EV_*
    int            peer_idx;
    int            rx_slot;    // valid for RDMA_EV_SEND_CHUNK; release via rdma_release_rx
    uint32_t       a;          // SEND_CHUNK: total_len | WRITE_IMM: mr_id
    uint32_t       b;          // SEND_CHUNK: chunk_off | WRITE_IMM: offset
    uint32_t       c;          // SEND_CHUNK: chunk_len | WRITE_IMM: len
    uint32_t       d;          // SEND_CHUNK: reserved  | WRITE_IMM: imm
    uint64_t       app_wr_id;  // TX_COMPLETE
    const uint8_t *data;       // SEND_CHUNK payload pointer (valid until rdma_release_rx)
} rdma_event_t;

rdma_ctx_t *rdma_ctx_create(
    const char *dev_name,
    int port_num,
    uint32_t bind_ipv4_be,
    int force_gid_idx,
    int num_nodes,
    int self_idx,
    size_t app_slab_size
);

void rdma_ctx_destroy(rdma_ctx_t *ctx);

uint8_t *rdma_app_slab_ptr(rdma_ctx_t *ctx);
size_t   rdma_app_slab_len(rdma_ctx_t *ctx);
int      rdma_gid_index(rdma_ctx_t *ctx);
int      rdma_active_mtu_bytes(rdma_ctx_t *ctx);

int rdma_get_local_info(rdma_ctx_t *ctx, int peer_idx, rdma_peer_info_t *out);
int rdma_connect_peer(rdma_ctx_t *ctx, int peer_idx, const rdma_peer_info_t *remote);

// Returns 0 on success, -11 (-EAGAIN) if TX ring is full, other <0 on fatal error.
int rdma_post_send_chunk(
    rdma_ctx_t *ctx,
    int peer_idx,
    uint32_t total_len,
    uint32_t chunk_off,
    uint32_t chunk_len,
    const uint8_t *data,
    uint64_t app_wr_id
);

// Pure RDMA WRITE chunk (used if a write exceeds RDMA_SLOT_SIZE).
int rdma_post_write_chunk(
    rdma_ctx_t *ctx,
    int peer_idx,
    uint64_t remote_slab_offset,
    const uint8_t *data,
    uint32_t len
);

// Final RDMA WRITE (if chunk_len > 0) + chained 20-byte SEND notify in a single doorbell.
int rdma_post_write_imm_final(
    rdma_ctx_t *ctx,
    int peer_idx,
    uint64_t remote_slab_offset,
    const uint8_t *data,
    uint32_t chunk_len,
    uint32_t mr_id,
    uint32_t mr_offset,
    uint32_t total_len,
    uint32_t imm,
    uint64_t app_wr_id
);

// Lossless FIFO RDMA RC WRITE_IMM frame (exact causal MR placement at delivery time).
int rdma_post_write_imm_fifo(
    rdma_ctx_t *ctx,
    int peer_idx,
    uint32_t mr_id,
    uint32_t mr_offset,
    const uint8_t *data,
    uint32_t len,
    uint32_t imm,
    uint64_t app_wr_id
);

// Polls CQ and fills up to max_events. Returns >= 0 event count, or < 0 on fatal WC error.
int rdma_poll_cq(rdma_ctx_t *ctx, rdma_event_t *events, int max_events);

// Reposts the consumed RX slot back onto peer's RQ.
int rdma_release_rx(rdma_ctx_t *ctx, int peer_idx, int rx_slot);

#endif
