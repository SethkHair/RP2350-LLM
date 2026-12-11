#ifndef TLLM_MODEL_H
#define TLLM_MODEL_H

#include <stdint.h>

#define TLLM_MAGIC 0x4D4C4C54u
#define TLLM_VERSION 1u
#define TLLM_FLAG_INT8 1u
#define TLLM_FLAG_TOK 2u
#define TLLM_FLAG_Q4 4u
#define TLLM_Q4_BLOCK 32

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t flags;
    int32_t dim;
    int32_t hidden_dim;
    int32_t n_layers;
    int32_t n_heads;
    int32_t n_kv_heads;
    int32_t vocab_size;
    int32_t seq_len;
    uint32_t shared_weights;
} tllm_header;

typedef struct {
    int rows;
    int cols;
    const float *f;
    const int8_t *q;
    const float *scales;
} tllm_mat;

typedef struct {
    const float *rms_att;
    tllm_mat wq, wk, wv, wo;
    const float *rms_ffn;
    tllm_mat w1, w2, w3;
} tllm_layer;

typedef int (*tllm_read_fn)(void *ctx, uint32_t offset, void *buf, uint32_t len);

typedef struct {
    tllm_header cfg;
    int head_size;
    int kv_dim;
    int int8;
    int mode;
    tllm_mat embed;
    tllm_mat wcls;
    const float *rms_final;
    const float *freq;
    const uint8_t *image;
    const uint32_t *offsets;
    uint32_t offsets_inline[34];
    const uint8_t *tok;
    uint32_t tok_len;
    tllm_read_fn read;
    void *read_ctx;
    uint8_t *sd_hdr;
} tllm_model;

static inline const uint8_t *tllm_layer_block(const tllm_model *m, int i) {
    return m->image + m->offsets[i + 1];
}

static inline uint32_t tllm_align4(uint32_t n) { return (n + 3u) & ~3u; }

#define TLLM_CHUNK_ROWS 16

static inline uint32_t tllm_mat_bytes(int rows, int cols, int int8) {
    if (int8) {
        uint32_t full = (uint32_t)(rows / TLLM_CHUNK_ROWS);
        uint32_t rem = (uint32_t)(rows % TLLM_CHUNK_ROWS);
        uint32_t chunk_data = tllm_align4((uint32_t)TLLM_CHUNK_ROWS * cols);
        uint32_t n = full * (chunk_data + TLLM_CHUNK_ROWS * 4u);
        if (rem) n += chunk_data + rem * 4u;
        return n;
    }
    return (uint32_t)(rows * cols) * 4u;
}

static inline uint32_t tllm_chunk_bytes(int cols) {
    return tllm_align4((uint32_t)TLLM_CHUNK_ROWS * cols) + TLLM_CHUNK_ROWS * 4u;
}

static inline int tllm_q4_cols(int cols) {
    return (cols + TLLM_Q4_BLOCK - 1) & ~(TLLM_Q4_BLOCK - 1);
}

static inline uint32_t tllm_q4_chunk_bytes(int cols) {
    int qc = tllm_q4_cols(cols);
    return (uint32_t)TLLM_CHUNK_ROWS * (qc / 2) +
           (uint32_t)TLLM_CHUNK_ROWS * (qc / TLLM_Q4_BLOCK) * 2u;
}

static inline uint32_t tllm_mat_bytes_mode(int rows, int cols, int mode) {
    if (mode == 2) {
        int qc = tllm_q4_cols(cols);
        uint32_t full = (uint32_t)(rows / TLLM_CHUNK_ROWS);
        uint32_t rem = (uint32_t)(rows % TLLM_CHUNK_ROWS);
        uint32_t data = (uint32_t)TLLM_CHUNK_ROWS * (qc / 2);
        uint32_t sc = (uint32_t)TLLM_CHUNK_ROWS * (qc / TLLM_Q4_BLOCK) * 2u;
        uint32_t n = full * (data + sc);
        if (rem) n += data + (rem * (qc / TLLM_Q4_BLOCK) * 2u);
        return n;
    }
    return tllm_mat_bytes(rows, cols, mode == 1);
}

typedef struct {
    uint32_t rms_att, wq, wk, wv, wo, rms_ffn, w1, w2, w3;
} tllm_layer_off;

static inline void tllm_layer_offsets(const tllm_model *m, tllm_layer_off *o) {
    int d = m->cfg.dim, h = m->cfg.hidden_dim, kv = m->kv_dim, md = m->mode;
    o->rms_att = 0;
    o->wq = o->rms_att + (uint32_t)d * 4u;
    o->wk = o->wq + tllm_mat_bytes_mode(d, d, md);
    o->wv = o->wk + tllm_mat_bytes_mode(kv, d, md);
    o->wo = o->wv + tllm_mat_bytes_mode(kv, d, md);
    o->rms_ffn = o->wo + tllm_mat_bytes_mode(d, d, md);
    o->w1 = o->rms_ffn + (uint32_t)d * 4u;
    o->w2 = o->w1 + tllm_mat_bytes_mode(h, d, md);
    o->w3 = o->w2 + tllm_mat_bytes_mode(d, h, md);
}

static inline const uint8_t *tllm_read_mat_mode(const uint8_t *p, tllm_mat *m,
                                                int rows, int cols, int mode) {
    m->rows = rows;
    m->cols = cols;
    m->f = 0;
    m->q = 0;
    m->scales = 0;
    if (mode != 0) {
        m->q = (const int8_t *)p;
        return p + tllm_mat_bytes_mode(rows, cols, mode);
    }
    m->f = (const float *)p;
    return p + (uint32_t)(rows * cols) * 4u;
}

static inline void tllm_layer_view(const tllm_model *m, const uint8_t *block,
                                   tllm_layer *l) {
    int d = m->cfg.dim, h = m->cfg.hidden_dim, kv = m->kv_dim;
    const uint8_t *p = block;
    l->rms_att = (const float *)p;
    p += (uint32_t)d * 4u;
    p = tllm_read_mat_mode(p, &l->wq, d, d, m->mode);
    p = tllm_read_mat_mode(p, &l->wk, kv, d, m->mode);
    p = tllm_read_mat_mode(p, &l->wv, kv, d, m->mode);
    p = tllm_read_mat_mode(p, &l->wo, d, d, m->mode);
    l->rms_ffn = (const float *)p;
    p += (uint32_t)d * 4u;
    p = tllm_read_mat_mode(p, &l->w1, h, d, m->mode);
    p = tllm_read_mat_mode(p, &l->w2, d, h, m->mode);
    p = tllm_read_mat_mode(p, &l->w3, h, d, m->mode);
}

#endif