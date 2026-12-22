#define _GNU_SOURCE
#include "rdma_shim.h"

#include <errno.h>
#include <infiniband/verbs.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define RX_DEPTH 128
#define TX_DEPTH 64
#define CQ_DEPTH 8192

typedef struct __attribute__((packed)) {
    uint32_t tag;
    uint32_t a;
    uint32_t b;
    uint32_t c;
    uint32_t d;
} rdma_wire_hdr_t;

typedef struct {
    int            active;
    struct ibv_qp *qp;
    uint32_t       local_psn;
    uint32_t       max_inline;

    uint8_t       *rx_buf;
    struct ibv_mr *rx_mr;
    uint8_t       *tx_buf;
    struct ibv_mr *tx_mr;
    uint8_t       *notify_buf;
    struct ibv_mr *notify_mr;

    uint32_t       tx_head;
    int            tx_in_flight;
    uint64_t       tx_app_wr_id[TX_DEPTH];

    uint32_t       remote_rkey;
    uint64_t       remote_slab_addr;
} rdma_peer_t;

struct rdma_ctx {
    struct ibv_context *ib_ctx;
    struct ibv_pd      *pd;
    struct ibv_cq      *cq;
    int                 port_num;
    int                 gid_idx;
    uint16_t            lid;
    enum ibv_mtu        path_mtu;
    union ibv_gid       gid;

    uint8_t            *app_slab;
    size_t              app_slab_len;
    struct ibv_mr      *app_mr;

    int                 num_nodes;
    int                 self_idx;
    rdma_peer_t         peers[RDMA_MAX_PEERS];
};

static inline uint64_t make_wr_id(int is_tx, int peer_idx, int slot) {
    return ((uint64_t)(is_tx & 1) << 63)
         | ((uint64_t)(peer_idx & 0x3FFF) << 48)
         | ((uint64_t)(slot & 0xFFFF) << 32);
}

static inline int wr_id_is_tx(uint64_t id)   { return (int)((id >> 63) & 1); }
static inline int wr_id_peer(uint64_t id)    { return (int)((id >> 48) & 0x3FFF); }
static inline int wr_id_slot(uint64_t id)    { return (int)((id >> 32) & 0xFFFF); }

static int is_roce_v2_gid(const char *dev_name, int port_num, int gid_idx) {
    char path[256];
    snprintf(
        path,
        sizeof(path),
        "/sys/class/infiniband/%s/ports/%d/gid_attrs/types/%d",
        dev_name,
        port_num,
        gid_idx
    );
    FILE *f = fopen(path, "r");
    if (!f) {
        return 0;
    }
    char buf[64];
    int is_v2 = 0;
    if (fgets(buf, sizeof(buf), f) != NULL) {
        if (strstr(buf, "RoCE v2") != NULL) {
            is_v2 = 1;
        }
    }
    fclose(f);
    return is_v2;
}

static int gid_matches_ipv4(const union ibv_gid *gid, uint32_t ipv4_be) {
    static const uint8_t prefix[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff};
    if (memcmp(gid->raw, prefix, 12) != 0) {
        return 0;
    }
    return memcmp(&gid->raw[12], &ipv4_be, 4) == 0;
}

static int find_gid_index(
    struct ibv_context *ib_ctx,
    const char *dev_name,
    int port_num,
    int gid_tbl_len,
    uint32_t bind_ipv4_be,
    union ibv_gid *out_gid
) {
    int fallback_idx = -1;
    union ibv_gid fallback_gid;
    memset(&fallback_gid, 0, sizeof(fallback_gid));

    for (int i = 0; i < gid_tbl_len; i++) {
        union ibv_gid g;
        if (ibv_query_gid(ib_ctx, (uint8_t)port_num, i, &g) != 0) {
            continue;
        }
        if (gid_matches_ipv4(&g, bind_ipv4_be)) {
            if (is_roce_v2_gid(dev_name, port_num, i)) {
                *out_gid = g;
                return i;
            }
            if (fallback_idx < 0) {
                fallback_idx = i;
                fallback_gid = g;
            }
        }
    }
    if (fallback_idx >= 0) {
        *out_gid = fallback_gid;
        return fallback_idx;
    }
    return -1;
}

static int post_rx_slot(rdma_peer_t *peer, int peer_idx, int slot) {
    struct ibv_sge sge;
    memset(&sge, 0, sizeof(sge));
    sge.addr   = (uint64_t)(uintptr_t)(peer->rx_buf + (size_t)slot * RDMA_SLOT_SIZE);
    sge.length = RDMA_SLOT_SIZE;
    sge.lkey   = peer->rx_mr->lkey;

    struct ibv_recv_wr wr;
    memset(&wr, 0, sizeof(wr));
    wr.wr_id   = make_wr_id(0, peer_idx, slot);
    wr.sg_list = &sge;
    wr.num_sge = 1;

    struct ibv_recv_wr *bad = NULL;
    int rc = ibv_post_recv(peer->qp, &wr, &bad);
    if (rc != 0) {
        fprintf(stderr, "[rdma_shim] ibv_post_recv peer=%d slot=%d failed: %d (%s)\n",
                peer_idx, slot, rc, strerror(rc));
        return -rc;
    }
    return 0;
}

static int mtu_enum_to_bytes(enum ibv_mtu m) {
    switch (m) {
        case IBV_MTU_256:  return 256;
        case IBV_MTU_512:  return 512;
        case IBV_MTU_1024: return 1024;
        case IBV_MTU_2048: return 2048;
        case IBV_MTU_4096: return 4096;
        default:           return 1024;
    }
}

rdma_ctx_t *rdma_ctx_create(
    const char *dev_name,
    int port_num,
    uint32_t bind_ipv4_be,
    int force_gid_idx,
    int num_nodes,
    int self_idx,
    size_t app_slab_size
) {
    if (num_nodes <= 0 || num_nodes > RDMA_MAX_PEERS || self_idx < 0 || self_idx >= num_nodes) {
        fprintf(stderr, "[rdma_shim] invalid num_nodes=%d self_idx=%d\n", num_nodes, self_idx);
        return NULL;
    }

    int num_devs = 0;
    struct ibv_device **dev_list = ibv_get_device_list(&num_devs);
    if (!dev_list || num_devs == 0) {
        fprintf(stderr, "[rdma_shim] no IB/RoCE devices found\n");
        return NULL;
    }

    struct ibv_context *chosen_ctx = NULL;
    struct ibv_port_attr chosen_port;
    memset(&chosen_port, 0, sizeof(chosen_port));
    union ibv_gid chosen_gid;
    memset(&chosen_gid, 0, sizeof(chosen_gid));
    int chosen_gid_idx = -1;
    const char *chosen_dev_name = NULL;

    for (int i = 0; i < num_devs; i++) {
        const char *dname = ibv_get_device_name(dev_list[i]);
        if (dev_name && dev_name[0] != '\0' && strcmp(dname, dev_name) != 0) {
            continue;
        }
        struct ibv_context *c = ibv_open_device(dev_list[i]);
        if (!c) {
            continue;
        }
        struct ibv_port_attr pattr;
        if (ibv_query_port(c, (uint8_t)port_num, &pattr) != 0 || pattr.state != IBV_PORT_ACTIVE) {
            ibv_close_device(c);
            continue;
        }
        int gidx = -1;
        union ibv_gid g;
        memset(&g, 0, sizeof(g));
        if (force_gid_idx >= 0) {
            if (ibv_query_gid(c, (uint8_t)port_num, force_gid_idx, &g) == 0) {
                gidx = force_gid_idx;
            }
        } else {
            gidx = find_gid_index(c, dname, port_num, pattr.gid_tbl_len, bind_ipv4_be, &g);
        }
        if (gidx >= 0) {
            chosen_ctx = c;
            chosen_port = pattr;
            chosen_gid = g;
            chosen_gid_idx = gidx;
            chosen_dev_name = dname;
            break;
        }
        ibv_close_device(c);
    }

    ibv_free_device_list(dev_list);

    if (!chosen_ctx) {
        fprintf(stderr, "[rdma_shim] failed to open active RDMA device matching IP (dev=%s port=%d)\n",
                dev_name ? dev_name : "auto", port_num);
        return NULL;
    }

    rdma_ctx_t *ctx = (rdma_ctx_t *)calloc(1, sizeof(rdma_ctx_t));
    if (!ctx) {
        ibv_close_device(chosen_ctx);
        return NULL;
    }
    ctx->ib_ctx   = chosen_ctx;
    ctx->port_num = port_num;
    ctx->gid_idx  = chosen_gid_idx;
    ctx->lid      = chosen_port.lid;
    ctx->gid      = chosen_gid;
    ctx->path_mtu = (chosen_port.active_mtu < IBV_MTU_1024) ? chosen_port.active_mtu : IBV_MTU_1024;
    ctx->num_nodes = num_nodes;
    ctx->self_idx  = self_idx;

    ctx->pd = ibv_alloc_pd(ctx->ib_ctx);
    if (!ctx->pd) {
        fprintf(stderr, "[rdma_shim] ibv_alloc_pd failed\n");
        rdma_ctx_destroy(ctx);
        return NULL;
    }

    ctx->cq = ibv_create_cq(ctx->ib_ctx, CQ_DEPTH, NULL, NULL, 0);
    if (!ctx->cq) {
        fprintf(stderr, "[rdma_shim] ibv_create_cq failed\n");
        rdma_ctx_destroy(ctx);
        return NULL;
    }

    if (app_slab_size < 4096) {
        app_slab_size = 4096;
    }
    if (posix_memalign((void **)&ctx->app_slab, 4096, app_slab_size) != 0) {
        fprintf(stderr, "[rdma_shim] posix_memalign app_slab failed\n");
        rdma_ctx_destroy(ctx);
        return NULL;
    }
    memset(ctx->app_slab, 0, app_slab_size);
    ctx->app_slab_len = app_slab_size;
    ctx->app_mr = ibv_reg_mr(
        ctx->pd,
        ctx->app_slab,
        app_slab_size,
        IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ
    );
    if (!ctx->app_mr) {
        fprintf(stderr, "[rdma_shim] ibv_reg_mr(app_slab) failed: %s\n", strerror(errno));
        rdma_ctx_destroy(ctx);
        return NULL;
    }

    for (int p = 0; p < num_nodes; p++) {
        if (p == self_idx) {
            continue;
        }
        rdma_peer_t *peer = &ctx->peers[p];
        peer->active = 1;
        peer->local_psn = ((uint32_t)(0x102030 + self_idx * 1009 + p * 37)) & 0x00ffffffu;

        size_t rx_bytes = (size_t)RX_DEPTH * RDMA_SLOT_SIZE;
        size_t tx_bytes = (size_t)TX_DEPTH * RDMA_SLOT_SIZE;
        size_t nf_bytes = (size_t)TX_DEPTH * RDMA_HDR_SIZE;

        if (posix_memalign((void **)&peer->rx_buf, 4096, rx_bytes) != 0 ||
            posix_memalign((void **)&peer->tx_buf, 4096, tx_bytes) != 0 ||
            posix_memalign((void **)&peer->notify_buf, 4096, nf_bytes) != 0) {
            fprintf(stderr, "[rdma_shim] posix_memalign peer=%d failed\n", p);
            rdma_ctx_destroy(ctx);
            return NULL;
        }
        memset(peer->rx_buf, 0, rx_bytes);
        memset(peer->tx_buf, 0, tx_bytes);
        memset(peer->notify_buf, 0, nf_bytes);

        peer->rx_mr = ibv_reg_mr(ctx->pd, peer->rx_buf, rx_bytes, IBV_ACCESS_LOCAL_WRITE);
        peer->tx_mr = ibv_reg_mr(ctx->pd, peer->tx_buf, tx_bytes, IBV_ACCESS_LOCAL_WRITE);
        peer->notify_mr = ibv_reg_mr(ctx->pd, peer->notify_buf, nf_bytes, IBV_ACCESS_LOCAL_WRITE);
        if (!peer->rx_mr || !peer->tx_mr || !peer->notify_mr) {
            fprintf(stderr, "[rdma_shim] ibv_reg_mr peer=%d failed: %s\n", p, strerror(errno));
            rdma_ctx_destroy(ctx);
            return NULL;
        }

        struct ibv_qp_init_attr qia;
        memset(&qia, 0, sizeof(qia));
        qia.send_cq = ctx->cq;
        qia.recv_cq = ctx->cq;
        qia.qp_type = IBV_QPT_RC;
        qia.sq_sig_all = 0;
        qia.cap.max_send_wr = TX_DEPTH * 2 + 16;
        qia.cap.max_recv_wr = RX_DEPTH + 16;
        qia.cap.max_send_sge = 1;
        qia.cap.max_recv_sge = 1;
        qia.cap.max_inline_data = 64;

        peer->qp = ibv_create_qp(ctx->pd, &qia);
        if (!peer->qp) {
            fprintf(stderr, "[rdma_shim] ibv_create_qp peer=%d failed: %s\n", p, strerror(errno));
            rdma_ctx_destroy(ctx);
            return NULL;
        }
        peer->max_inline = qia.cap.max_inline_data;

        struct ibv_qp_attr attr;
        memset(&attr, 0, sizeof(attr));
        attr.qp_state        = IBV_QPS_INIT;
        attr.pkey_index      = 0;
        attr.port_num        = (uint8_t)ctx->port_num;
        attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
        int flags = IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS;
        if (ibv_modify_qp(peer->qp, &attr, flags) != 0) {
            fprintf(stderr, "[rdma_shim] modify_qp INIT peer=%d failed: %s\n", p, strerror(errno));
            rdma_ctx_destroy(ctx);
            return NULL;
        }

        for (int s = 0; s < RX_DEPTH; s++) {
            if (post_rx_slot(peer, p, s) != 0) {
                rdma_ctx_destroy(ctx);
                return NULL;
            }
        }
    }

    (void)chosen_dev_name;
    return ctx;
}

void rdma_ctx_destroy(rdma_ctx_t *ctx) {
    if (!ctx) return;
    for (int p = 0; p < RDMA_MAX_PEERS; p++) {
        rdma_peer_t *peer = &ctx->peers[p];
        if (peer->qp)        ibv_destroy_qp(peer->qp);
        if (peer->rx_mr)     ibv_dereg_mr(peer->rx_mr);
        if (peer->tx_mr)     ibv_dereg_mr(peer->tx_mr);
        if (peer->notify_mr) ibv_dereg_mr(peer->notify_mr);
        free(peer->rx_buf);
        free(peer->tx_buf);
        free(peer->notify_buf);
    }
    if (ctx->app_mr)  ibv_dereg_mr(ctx->app_mr);
    free(ctx->app_slab);
    if (ctx->cq)      ibv_destroy_cq(ctx->cq);
    if (ctx->pd)      ibv_dealloc_pd(ctx->pd);
    if (ctx->ib_ctx)  ibv_close_device(ctx->ib_ctx);
    free(ctx);
}

uint8_t *rdma_app_slab_ptr(rdma_ctx_t *ctx) { return ctx ? ctx->app_slab : NULL; }
size_t   rdma_app_slab_len(rdma_ctx_t *ctx) { return ctx ? ctx->app_slab_len : 0; }
int      rdma_gid_index(rdma_ctx_t *ctx)    { return ctx ? ctx->gid_idx : -1; }
int      rdma_active_mtu_bytes(rdma_ctx_t *ctx) { return ctx ? mtu_enum_to_bytes(ctx->path_mtu) : 0; }

int rdma_get_local_info(rdma_ctx_t *ctx, int peer_idx, rdma_peer_info_t *out) {
    if (!ctx || !out || peer_idx < 0 || peer_idx >= ctx->num_nodes || !ctx->peers[peer_idx].active) {
        return -EINVAL;
    }
    rdma_peer_t *peer = &ctx->peers[peer_idx];
    memset(out, 0, sizeof(*out));
    out->qpn       = peer->qp->qp_num;
    out->psn       = peer->local_psn;
    out->lid       = ctx->lid;
    memcpy(out->gid, ctx->gid.raw, 16);
    out->rkey      = ctx->app_mr->rkey;
    out->slab_addr = (uint64_t)(uintptr_t)ctx->app_slab;
    return 0;
}

int rdma_connect_peer(rdma_ctx_t *ctx, int peer_idx, const rdma_peer_info_t *remote) {
    if (!ctx || !remote || peer_idx < 0 || peer_idx >= ctx->num_nodes || !ctx->peers[peer_idx].active) {
        return -EINVAL;
    }
    rdma_peer_t *peer = &ctx->peers[peer_idx];
    peer->remote_rkey      = remote->rkey;
    peer->remote_slab_addr = remote->slab_addr;

    struct ibv_qp_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state              = IBV_QPS_RTR;
    attr.path_mtu              = ctx->path_mtu;
    attr.dest_qp_num           = remote->qpn;
    attr.rq_psn                = remote->psn;
    attr.max_dest_rd_atomic    = 1;
    attr.min_rnr_timer         = 12;
    attr.ah_attr.is_global     = 1;
    attr.ah_attr.dlid          = remote->lid;
    attr.ah_attr.sl            = 0;
    attr.ah_attr.src_path_bits = 0;
    attr.ah_attr.port_num      = (uint8_t)ctx->port_num;
    memcpy(attr.ah_attr.grh.dgid.raw, remote->gid, 16);
    attr.ah_attr.grh.sgid_index    = (uint8_t)ctx->gid_idx;
    attr.ah_attr.grh.hop_limit     = 64;
    attr.ah_attr.grh.traffic_class = 0;

    int flags = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN
              | IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER;
    if (ibv_modify_qp(peer->qp, &attr, flags) != 0) {
        fprintf(stderr, "[rdma_shim] modify_qp RTR peer=%d failed: %s\n", peer_idx, strerror(errno));
        return -errno;
    }

    memset(&attr, 0, sizeof(attr));
    attr.qp_state      = IBV_QPS_RTS;
    attr.timeout       = 14;
    attr.retry_cnt     = 7;
    attr.rnr_retry     = 7;
    attr.sq_psn        = peer->local_psn;
    attr.max_rd_atomic = 1;

    flags = IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT
          | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC;
    if (ibv_modify_qp(peer->qp, &attr, flags) != 0) {
        fprintf(stderr, "[rdma_shim] modify_qp RTS peer=%d failed: %s\n", peer_idx, strerror(errno));
        return -errno;
    }
    return 0;
}

int rdma_post_send_chunk(
    rdma_ctx_t *ctx,
    int peer_idx,
    uint32_t total_len,
    uint32_t chunk_off,
    uint32_t chunk_len,
    const uint8_t *data,
    uint64_t app_wr_id
) {
    if (!ctx || peer_idx < 0 || peer_idx >= ctx->num_nodes || !ctx->peers[peer_idx].active) {
        return -EINVAL;
    }
    if (chunk_len > RDMA_MAX_CHUNK) {
        return -EMSGSIZE;
    }
    rdma_peer_t *peer = &ctx->peers[peer_idx];
    if (peer->tx_in_flight >= TX_DEPTH) {
        return -EAGAIN;
    }

    int slot = (int)(peer->tx_head % TX_DEPTH);
    uint8_t *dst = peer->tx_buf + (size_t)slot * RDMA_SLOT_SIZE;

    rdma_wire_hdr_t hdr;
    hdr.tag = RDMA_TAG_SEND_CHUNK;
    hdr.a   = total_len;
    hdr.b   = chunk_off;
    hdr.c   = chunk_len;
    hdr.d   = 0;
    memcpy(dst, &hdr, RDMA_HDR_SIZE);
    if (chunk_len > 0 && data) {
        memcpy(dst + RDMA_HDR_SIZE, data, chunk_len);
    }

    uint32_t frame_len = RDMA_HDR_SIZE + chunk_len;
    struct ibv_sge sge;
    memset(&sge, 0, sizeof(sge));
    sge.addr   = (uint64_t)(uintptr_t)dst;
    sge.length = frame_len;
    sge.lkey   = peer->tx_mr->lkey;

    struct ibv_send_wr wr;
    memset(&wr, 0, sizeof(wr));
    wr.wr_id      = make_wr_id(1, peer_idx, slot);
    wr.sg_list    = &sge;
    wr.num_sge    = 1;
    wr.opcode     = IBV_WR_SEND;
    wr.send_flags = IBV_SEND_SIGNALED;
    if (frame_len <= peer->max_inline) {
        wr.send_flags |= IBV_SEND_INLINE;
    }

    peer->tx_app_wr_id[slot] = app_wr_id;
    struct ibv_send_wr *bad = NULL;
    int rc = ibv_post_send(peer->qp, &wr, &bad);
    if (rc != 0) {
        fprintf(stderr, "[rdma_shim] ibv_post_send(SEND) peer=%d failed: %d (%s)\n",
                peer_idx, rc, strerror(rc));
        return -rc;
    }
    peer->tx_head++;
    peer->tx_in_flight++;
    return 0;
}

int rdma_post_write_chunk(
    rdma_ctx_t *ctx,
    int peer_idx,
    uint64_t remote_slab_offset,
    const uint8_t *data,
    uint32_t len
) {
    if (!ctx || peer_idx < 0 || peer_idx >= ctx->num_nodes || !ctx->peers[peer_idx].active) {
        return -EINVAL;
    }
    if (len > RDMA_SLOT_SIZE) {
        return -EMSGSIZE;
    }
    rdma_peer_t *peer = &ctx->peers[peer_idx];
    if (peer->tx_in_flight >= TX_DEPTH) {
        return -EAGAIN;
    }

    int slot = (int)(peer->tx_head % TX_DEPTH);
    uint8_t *dst = peer->tx_buf + (size_t)slot * RDMA_SLOT_SIZE;
    if (len > 0 && data) {
        memcpy(dst, data, len);
    }

    struct ibv_sge sge;
    memset(&sge, 0, sizeof(sge));
    sge.addr   = (uint64_t)(uintptr_t)dst;
    sge.length = len;
    sge.lkey   = peer->tx_mr->lkey;

    struct ibv_send_wr wr;
    memset(&wr, 0, sizeof(wr));
    wr.wr_id               = make_wr_id(1, peer_idx, slot);
    wr.sg_list             = &sge;
    wr.num_sge             = 1;
    wr.opcode              = IBV_WR_RDMA_WRITE;
    wr.send_flags          = IBV_SEND_SIGNALED;
    wr.wr.rdma.remote_addr = peer->remote_slab_addr + remote_slab_offset;
    wr.wr.rdma.rkey        = peer->remote_rkey;

    peer->tx_app_wr_id[slot] = 0;
    struct ibv_send_wr *bad = NULL;
    int rc = ibv_post_send(peer->qp, &wr, &bad);
    if (rc != 0) {
        fprintf(stderr, "[rdma_shim] ibv_post_send(WRITE_CHUNK) peer=%d failed: %d (%s)\n",
                peer_idx, rc, strerror(rc));
        return -rc;
    }
    peer->tx_head++;
    peer->tx_in_flight++;
    return 0;
}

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
) {
    if (!ctx || peer_idx < 0 || peer_idx >= ctx->num_nodes || !ctx->peers[peer_idx].active) {
        return -EINVAL;
    }
    if (chunk_len > RDMA_SLOT_SIZE) {
        return -EMSGSIZE;
    }
    rdma_peer_t *peer = &ctx->peers[peer_idx];
    if (peer->tx_in_flight >= TX_DEPTH) {
        return -EAGAIN;
    }

    int slot = (int)(peer->tx_head % TX_DEPTH);
    uint8_t *notify_dst = peer->notify_buf + (size_t)slot * RDMA_HDR_SIZE;
    rdma_wire_hdr_t hdr;
    hdr.tag = RDMA_TAG_WRITE_IMM_NOTIFY;
    hdr.a   = mr_id;
    hdr.b   = mr_offset;
    hdr.c   = total_len;
    hdr.d   = imm;
    memcpy(notify_dst, &hdr, RDMA_HDR_SIZE);

    struct ibv_sge sge_notify;
    memset(&sge_notify, 0, sizeof(sge_notify));
    sge_notify.addr   = (uint64_t)(uintptr_t)notify_dst;
    sge_notify.length = RDMA_HDR_SIZE;
    sge_notify.lkey   = peer->notify_mr->lkey;

    struct ibv_send_wr wr_notify;
    memset(&wr_notify, 0, sizeof(wr_notify));
    wr_notify.wr_id      = make_wr_id(1, peer_idx, slot);
    wr_notify.sg_list    = &sge_notify;
    wr_notify.num_sge    = 1;
    wr_notify.opcode     = IBV_WR_SEND;
    wr_notify.send_flags = IBV_SEND_SIGNALED;
    if (RDMA_HDR_SIZE <= peer->max_inline) {
        wr_notify.send_flags |= IBV_SEND_INLINE;
    }

    peer->tx_app_wr_id[slot] = app_wr_id;

    struct ibv_send_wr wr_write;
    struct ibv_sge sge_write;
    struct ibv_send_wr *head = &wr_notify;

    if (chunk_len > 0) {
        uint8_t *tx_dst = peer->tx_buf + (size_t)slot * RDMA_SLOT_SIZE;
        if (data) {
            memcpy(tx_dst, data, chunk_len);
        }
        memset(&sge_write, 0, sizeof(sge_write));
        sge_write.addr   = (uint64_t)(uintptr_t)tx_dst;
        sge_write.length = chunk_len;
        sge_write.lkey   = peer->tx_mr->lkey;

        memset(&wr_write, 0, sizeof(wr_write));
        wr_write.wr_id               = make_wr_id(1, peer_idx, slot);
        wr_write.next                = &wr_notify;
        wr_write.sg_list             = &sge_write;
        wr_write.num_sge             = 1;
        wr_write.opcode              = IBV_WR_RDMA_WRITE;
        wr_write.send_flags          = 0; // unsignaled; wr_notify signals both in order
        wr_write.wr.rdma.remote_addr = peer->remote_slab_addr + remote_slab_offset;
        wr_write.wr.rdma.rkey        = peer->remote_rkey;
        head = &wr_write;
    }

    struct ibv_send_wr *bad = NULL;
    int rc = ibv_post_send(peer->qp, head, &bad);
    if (rc != 0) {
        fprintf(stderr, "[rdma_shim] ibv_post_send(WRITE_IMM) peer=%d failed: %d (%s)\n",
                peer_idx, rc, strerror(rc));
        return -rc;
    }
    peer->tx_head++;
    peer->tx_in_flight++;
    return 0;
}

int rdma_post_write_imm_fifo(
    rdma_ctx_t *ctx,
    int peer_idx,
    uint32_t mr_id,
    uint32_t mr_offset,
    const uint8_t *data,
    uint32_t len,
    uint32_t imm,
    uint64_t app_wr_id
) {
    if (!ctx || peer_idx < 0 || peer_idx >= ctx->num_nodes || !ctx->peers[peer_idx].active) {
        return -EINVAL;
    }
    if (len > RDMA_MAX_CHUNK) {
        return -EMSGSIZE;
    }
    rdma_peer_t *peer = &ctx->peers[peer_idx];
    if (peer->tx_in_flight >= TX_DEPTH) {
        return -EAGAIN;
    }

    int slot = (int)(peer->tx_head % TX_DEPTH);
    uint8_t *dst = peer->tx_buf + (size_t)slot * RDMA_SLOT_SIZE;

    rdma_wire_hdr_t hdr;
    hdr.tag = RDMA_TAG_WRITE_IMM_DATA;
    hdr.a   = mr_id;
    hdr.b   = mr_offset;
    hdr.c   = len;
    hdr.d   = imm;
    memcpy(dst, &hdr, RDMA_HDR_SIZE);
    if (len > 0 && data) {
        memcpy(dst + RDMA_HDR_SIZE, data, len);
    }

    uint32_t frame_len = RDMA_HDR_SIZE + len;
    struct ibv_sge sge;
    memset(&sge, 0, sizeof(sge));
    sge.addr   = (uint64_t)(uintptr_t)dst;
    sge.length = frame_len;
    sge.lkey   = peer->tx_mr->lkey;

    struct ibv_send_wr wr;
    memset(&wr, 0, sizeof(wr));
    wr.wr_id      = make_wr_id(1, peer_idx, slot);
    wr.sg_list    = &sge;
    wr.num_sge    = 1;
    wr.opcode     = IBV_WR_SEND;
    wr.send_flags = IBV_SEND_SIGNALED;
    if (frame_len <= peer->max_inline) {
        wr.send_flags |= IBV_SEND_INLINE;
    }

    peer->tx_app_wr_id[slot] = app_wr_id;
    struct ibv_send_wr *bad = NULL;
    int rc = ibv_post_send(peer->qp, &wr, &bad);
    if (rc != 0) {
        fprintf(stderr, "[rdma_shim] ibv_post_send(WRITE_IMM_FIFO) peer=%d failed: %d (%s)\n",
                peer_idx, rc, strerror(rc));
        return -rc;
    }
    peer->tx_head++;
    peer->tx_in_flight++;
    return 0;
}

int rdma_poll_cq(rdma_ctx_t *ctx, rdma_event_t *events, int max_events) {
    if (!ctx || !events || max_events <= 0) {
        return 0;
    }
    int cap = max_events > 64 ? 64 : max_events;
    struct ibv_wc wcs[64];
    int n = ibv_poll_cq(ctx->cq, cap, wcs);
    if (n < 0) {
        fprintf(stderr, "[rdma_shim] ibv_poll_cq failed: %d\n", n);
        return -1;
    }

    int out_n = 0;
    for (int i = 0; i < n; i++) {
        const struct ibv_wc *wc = &wcs[i];
        if (wc->status != IBV_WC_SUCCESS) {
            fprintf(
                stderr,
                "[rdma_shim] WC error: status=%d (%s) vendor_err=0x%x opcode=%d wr_id=0x%llx\n",
                wc->status,
                ibv_wc_status_str(wc->status),
                wc->vendor_err,
                wc->opcode,
                (unsigned long long)wc->wr_id
            );
            return -1;
        }
        int is_tx    = wr_id_is_tx(wc->wr_id);
        int peer_idx = wr_id_peer(wc->wr_id);
        int slot     = wr_id_slot(wc->wr_id);
        rdma_peer_t *peer = &ctx->peers[peer_idx];

        if (is_tx) {
            if (peer->tx_in_flight > 0) {
                peer->tx_in_flight--;
            }
            uint64_t app_id = peer->tx_app_wr_id[slot];
            if (app_id != 0) {
                rdma_event_t *ev = &events[out_n++];
                memset(ev, 0, sizeof(*ev));
                ev->kind      = RDMA_EV_TX_COMPLETE;
                ev->peer_idx  = peer_idx;
                ev->app_wr_id = app_id;
            }
        } else {
            const uint8_t *slot_ptr = peer->rx_buf + (size_t)slot * RDMA_SLOT_SIZE;
            rdma_wire_hdr_t hdr;
            memcpy(&hdr, slot_ptr, RDMA_HDR_SIZE);

            if (hdr.tag == RDMA_TAG_SEND_CHUNK) {
                rdma_event_t *ev = &events[out_n++];
                memset(ev, 0, sizeof(*ev));
                ev->kind     = RDMA_EV_SEND_CHUNK;
                ev->peer_idx = peer_idx;
                ev->rx_slot  = slot;
                ev->a        = hdr.a; // total_len
                ev->b        = hdr.b; // chunk_off
                ev->c        = hdr.c; // chunk_len
                ev->data     = slot_ptr + RDMA_HDR_SIZE;
            } else if (hdr.tag == RDMA_TAG_WRITE_IMM_NOTIFY) {
                rdma_event_t *ev = &events[out_n++];
                memset(ev, 0, sizeof(*ev));
                ev->kind     = RDMA_EV_WRITE_IMM_NOTIFY;
                ev->peer_idx = peer_idx;
                ev->rx_slot  = -1;
                ev->a        = hdr.a; // mr_id
                ev->b        = hdr.b; // offset
                ev->c        = hdr.c; // len
                ev->d        = hdr.d; // imm
                // Safe to repost RX slot immediately since payload lives in app_slab!
                if (post_rx_slot(peer, peer_idx, slot) != 0) {
                    return -1;
                }
            } else if (hdr.tag == RDMA_TAG_WRITE_IMM_DATA) {
                rdma_event_t *ev = &events[out_n++];
                memset(ev, 0, sizeof(*ev));
                ev->kind     = RDMA_EV_WRITE_IMM_DATA;
                ev->peer_idx = peer_idx;
                ev->rx_slot  = slot;
                ev->a        = hdr.a; // mr_id
                ev->b        = hdr.b; // mr_offset
                ev->c        = hdr.c; // len
                ev->d        = hdr.d; // imm
                ev->data     = slot_ptr + RDMA_HDR_SIZE;
            } else {
                // Unknown tag — repost slot cleanly
                if (post_rx_slot(peer, peer_idx, slot) != 0) {
                    return -1;
                }
            }
        }
    }
    return out_n;
}

int rdma_release_rx(rdma_ctx_t *ctx, int peer_idx, int rx_slot) {
    if (!ctx || peer_idx < 0 || peer_idx >= ctx->num_nodes || !ctx->peers[peer_idx].active) {
        return -EINVAL;
    }
    return post_rx_slot(&ctx->peers[peer_idx], peer_idx, rx_slot);
}
