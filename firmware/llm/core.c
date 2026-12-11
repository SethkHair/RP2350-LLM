#include <math.h>
#include <string.h>

#include "core.h"


int tllm_model_open(const void *image, size_t len, tllm_model *m) {
    if (len < sizeof(tllm_header)) return -1;
    const tllm_header *h = (const tllm_header *)image;
    if (h->magic != TLLM_MAGIC || h->version != TLLM_VERSION) return -1;
    if (h->dim <= 0 || h->n_layers <= 0 || h->n_heads <= 0) return -1;
    m->cfg = *h;
    m->head_size = h->dim / h->n_heads;
    m->kv_dim = (h->dim * h->n_kv_heads) / h->n_heads;
    m->mode = (h->flags & TLLM_FLAG_Q4) ? 2 : ((h->flags & TLLM_FLAG_INT8) ? 1 : 0);
    m->int8 = m->mode != 0;
    m->image = (const uint8_t *)image;
    m->offsets = (const uint32_t *)(h + 1);
    int has_tok = (h->flags & TLLM_FLAG_TOK) != 0;
    int nb = h->n_layers + 2 + has_tok;
    if (len < sizeof(tllm_header) + (size_t)nb * 4) return -1;
    for (int i = 0; i < nb; i++)
        if (m->offsets[i] >= len) return -1;
    m->tok = 0;
    m->tok_len = 0;
    if (has_tok) {
        m->tok = m->image + m->offsets[nb - 1];
        m->tok_len = (uint32_t)len - m->offsets[nb - 1];
    }
    tllm_read_mat_mode(m->image + m->offsets[0], &m->embed, h->vocab_size, h->dim, m->mode);
    const uint8_t *fin = m->image + m->offsets[h->n_layers + 1];
    m->rms_final = (const float *)fin;
    m->freq = (const float *)(fin + (uint32_t)h->dim * 4u);
    const uint8_t *cls = fin + (uint32_t)h->dim * 4u +
                         (uint32_t)h->seq_len * m->head_size * 4u;
    if (h->shared_weights)
        m->wcls = m->embed;
    else
        tllm_read_mat_mode(cls, &m->wcls, h->vocab_size, h->dim, m->mode);
    m->read = 0;
    m->read_ctx = 0;
    m->sd_hdr = 0;
    return 0;
}

int tllm_model_open_sd(tllm_read_fn rd, void *rctx, uint32_t file_len,
                       uint8_t *hdr_scratch, uint32_t hdr_cap, tllm_model *m) {
    if (!rd || file_len < sizeof(tllm_header) + 8) return -1;
    if (hdr_cap < sizeof(tllm_header) + 34 * 4) return -1;
    if (rd(rctx, 0, hdr_scratch, sizeof(tllm_header)) != 0) return -1;
    tllm_header *h = (tllm_header *)hdr_scratch;
    if (h->magic != TLLM_MAGIC || h->version != TLLM_VERSION) return -1;
    if (h->dim <= 0 || h->n_layers <= 0 || h->n_layers > 32 || h->n_heads <= 0)
        return -1;
    int has_tok = (h->flags & TLLM_FLAG_TOK) != 0;
    int nb = h->n_layers + 2 + has_tok;
    if (rd(rctx, sizeof(tllm_header), hdr_scratch + sizeof(tllm_header),
           (uint32_t)nb * 4) != 0)
        return -1;
    const uint32_t *offs = (const uint32_t *)(hdr_scratch + sizeof(tllm_header));
    for (int i = 0; i < nb; i++)
        if (offs[i] >= file_len) return -1;
    m->cfg = *h;
    m->head_size = h->dim / h->n_heads;
    m->kv_dim = (h->dim * h->n_kv_heads) / h->n_heads;
    m->mode = (h->flags & TLLM_FLAG_Q4) ? 2 : ((h->flags & TLLM_FLAG_INT8) ? 1 : 0);
    m->int8 = m->mode != 0;
    m->image = 0;
    m->embed.f = 0;
    m->embed.q = 0;
    m->embed.scales = 0;
    m->embed.rows = h->vocab_size;
    m->embed.cols = h->dim;
    m->wcls = m->embed;
    m->rms_final = 0;
    m->freq = 0;
    for (int i = 0; i < nb; i++) m->offsets_inline[i] = offs[i];
    m->offsets = m->offsets_inline;
    m->tok = 0;
    m->tok_len = 0;
    if (has_tok) {
        m->tok_len = file_len - offs[nb - 1];
    }
    m->read = rd;
    m->read_ctx = rctx;
    m->sd_hdr = hdr_scratch;
    return 0;
}

size_t tllm_state_bytes_ex(const tllm_model *m, int logits) {
    int d = m->cfg.dim, h = m->cfg.hidden_dim, kv = m->kv_dim;
    int L = m->cfg.n_layers, S = m->cfg.seq_len, V = m->cfg.vocab_size;
    size_t floats = (size_t)(4 * d + 2 * h + kv + kv + S + (logits ? V : 0));
    size_t bytes = floats * 4;
    bytes += tllm_align4((uint32_t)(d > h ? d : h));
    if (m->int8) {
        bytes += 2 * (size_t)L * S * kv;
        bytes += 2 * (size_t)L * S * 4;
    } else {
        bytes += 2 * (size_t)L * S * kv * 4;
    }
    if (m->read) {
        bytes += 64 * 1024;              /* tile buffer */
        bytes += (size_t)m->head_size * 4; /* freq row */
    }
    return (bytes + 15u) & ~(size_t)15u;
}

void tllm_state_init_ex(const tllm_model *m, void *mem, tllm_state *s, int logits) {
    int d = m->cfg.dim, h = m->cfg.hidden_dim, kv = m->kv_dim;
    int L = m->cfg.n_layers, S = m->cfg.seq_len, V = m->cfg.vocab_size;
    uint8_t *p = (uint8_t *)mem;
    float **fa[] = {&s->x, &s->xb, &s->xb2, &s->q};
    for (int i = 0; i < 4; i++) { *fa[i] = (float *)p; p += (size_t)d * 4; }
    s->k = (float *)p; p += (size_t)kv * 4;
    s->v = (float *)p; p += (size_t)kv * 4;
    s->hb = (float *)p; p += (size_t)h * 4;
    s->hb2 = (float *)p; p += (size_t)h * 4;
    s->att = (float *)p; p += (size_t)S * 4;
    s->logits = logits ? (float *)p : 0;
    if (logits) p += (size_t)V * 4;
    s->qbuf = (int8_t *)p; p += tllm_align4((uint32_t)(d > h ? d : h));
    if (m->int8) {
        s->kc_f = s->vc_f = 0;
        s->kc_q = (int8_t *)p; p += (size_t)L * S * kv;
        s->vc_q = (int8_t *)p; p += (size_t)L * S * kv;
        s->ks = (float *)p; p += (size_t)L * S * 4;
        s->vs = (float *)p; p += (size_t)L * S * 4;
    } else {
        s->kc_q = s->vc_q = 0;
        s->ks = s->vs = 0;
        s->kc_f = (float *)p; p += (size_t)L * S * kv * 4;
        s->vc_f = (float *)p; p += (size_t)L * S * kv * 4;
    }
    if (m->read) {
        s->tile = p; p += 64 * 1024;
        s->tile_bytes = 64 * 1024;
        s->freq_row = (float *)p; p += (size_t)m->head_size * 4;
    } else {
        s->tile = 0;
        s->tile_bytes = 0;
        s->freq_row = 0;
    }
    s->sample_temp = 0.0f;
    tllm_state_reset(m, s);
}

void tllm_state_reset(const tllm_model *m, tllm_state *s) {
    size_t L = m->cfg.n_layers, S = m->cfg.seq_len, kv = m->kv_dim;
    if (m->int8) {
        memset(s->kc_q, 0, L * S * kv);
        memset(s->vc_q, 0, L * S * kv);
        memset(s->ks, 0, L * S * 4);
        memset(s->vs, 0, L * S * 4);
    } else {
        memset(s->kc_f, 0, L * S * kv * 4);
        memset(s->vc_f, 0, L * S * kv * 4);
    }
}

static float quant_vec(const float *x, int n, int8_t *q) {
    float mx = 0.0f;
    for (int i = 0; i < n; i++) {
        float a = fabsf(x[i]);
        if (a > mx) mx = a;
    }
    float scale = mx / 127.0f;
    if (scale == 0.0f) scale = 1.0f;
    for (int i = 0; i < n; i++) {
        float v = floorf(x[i] / scale + 0.5f);
        if (v > 127.0f) v = 127.0f;
        if (v < -127.0f) v = -127.0f;
        q[i] = (int8_t)v;
    }
    return scale;
}

float tllm_gumbel(float u) {
    if (u < 1e-9f) u = 1e-9f;
    if (u > 1.0f - 1e-9f) u = 1.0f - 1e-9f;
    return -logf(-logf(u));
}

static uint32_t rng_state = 0x9E3779B9u;

static float rng_uniform(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return (float)(rng_state >> 8) * (1.0f / 16777216.0f);
}

static inline float sample_score(const tllm_state *s, float v) {
    if (s->sample_temp > 0.0f)
        return v / s->sample_temp + tllm_gumbel(rng_uniform());
    return v;
}

static int32_t dot_i8(const int8_t *a, const int8_t *b, int n) {
    int32_t acc = 0;
    int i = 0;
#if defined(__ARM_FEATURE_DSP)
    for (; i + 2 <= n; i += 2) {
        uint32_t wa = (uint32_t)(uint16_t)a[i] | ((uint32_t)(uint16_t)a[i + 1] << 16);
        uint32_t wb = (uint32_t)(uint16_t)b[i] | ((uint32_t)(uint16_t)b[i + 1] << 16);
        acc = __builtin_arm_smlad(wa, wb, acc);
    }
#endif
    for (; i < n; i++) acc += (int32_t)a[i] * (int32_t)b[i];
    return acc;
}

static float fp16_to_float(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) return sign ? -0.0f : 0.0f;
        /* subnormal: normalize */
        exp = 1;
        while (!(mant & 0x400u)) { mant <<= 1; exp--; }
        mant &= 0x3FFu;
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    } else if (exp == 31) {
        bits = sign | (0xFFu << 23) | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

#if defined(__ARM_FEATURE_DSP)
static uint32_t act16_buf[2048];

static void pack_act16(const int8_t *act, int cols) {
    int pairs = cols / 2;
    for (int i = 0; i < pairs; i++) {
        uint32_t lo = (uint32_t)(uint16_t)(int16_t)act[2 * i];
        uint32_t hi = (uint32_t)(uint16_t)(int16_t)act[2 * i + 1];
        act16_buf[i] = lo | (hi << 16);
    }
}

static float dot_q4_smlad(const uint8_t *packed, const uint16_t *scales,
                          int cols) {
    float acc = 0.0f;
    int nb = cols / TLLM_Q4_BLOCK;
    for (int b = 0; b < nb; b++) {
        const uint8_t *p = packed + b * (TLLM_Q4_BLOCK / 2);
        const uint32_t *a = act16_buf + b * (TLLM_Q4_BLOCK / 2);
        int32_t isum = 0;
        for (int i = 0; i < TLLM_Q4_BLOCK / 2; i++) {
            uint8_t byte = p[i];
            uint32_t w = (uint32_t)(uint16_t)(int16_t)((int)(byte & 0xFu) - 8) |
                         ((uint32_t)(uint16_t)(int16_t)((int)(byte >> 4) - 8) << 16);
            isum = __builtin_arm_smlad(a[i], w, isum);
        }
        acc += fp16_to_float(scales[b]) * (float)isum;
    }
    return acc;
}
#endif

static float dot_q4(const uint8_t *packed, const uint16_t *scales,
                    const int8_t *act, int cols) {
    float acc = 0.0f;
    int nb = cols / TLLM_Q4_BLOCK;
    for (int b = 0; b < nb; b++) {
        const uint8_t *p = packed + b * (TLLM_Q4_BLOCK / 2);
        const int8_t *a = act + b * TLLM_Q4_BLOCK;
        int32_t isum = 0;
        for (int i = 0; i < TLLM_Q4_BLOCK / 2; i++) {
            uint8_t byte = p[i];
            isum += ((int)(byte & 0xFu) - 8) * (int32_t)a[2 * i];
            isum += ((int)(byte >> 4) - 8) * (int32_t)a[2 * i + 1];
        }
        acc += fp16_to_float(scales[b]) * (float)isum;
    }
    return acc;
}

static void matmul_rows(float *out, const tllm_mat *w, int mode,
                        const int8_t *qbuf, float sx, int r_begin, int r_end) {
    int cols = w->cols;
    if (mode == 2) {
        uint32_t chunk_bytes = tllm_q4_chunk_bytes(cols);
        uint32_t data_bytes = (uint32_t)TLLM_CHUNK_ROWS * (tllm_q4_cols(cols) / 2);
        int pb = tllm_q4_cols(cols) / 2;
        int scb = tllm_q4_cols(cols) / TLLM_Q4_BLOCK;
        for (int r0 = r_begin; r0 < r_end; r0 += TLLM_CHUNK_ROWS) {
            int nr = r_end - r0 < TLLM_CHUNK_ROWS ? r_end - r0 : TLLM_CHUNK_ROWS;
            const uint8_t *cp = (const uint8_t *)w->q + (uint32_t)(r0 / TLLM_CHUNK_ROWS) * chunk_bytes;
            const uint8_t *packed = cp;
            const uint16_t *scales = (const uint16_t *)(cp + data_bytes);
            for (int r = 0; r < nr; r++) {
#if defined(__ARM_FEATURE_DSP)
                float acc = dot_q4_smlad(packed + (size_t)r * pb,
                                         scales + (size_t)r * scb,
                                         tllm_q4_cols(cols));
#else
                float acc = dot_q4(packed + (size_t)r * pb,
                                   scales + (size_t)r * scb,
                                   qbuf, tllm_q4_cols(cols));
#endif
                out[r0 + r] = acc * sx;
            }
        }
    } else if (mode == 1) {
        uint32_t chunk_data = tllm_align4((uint32_t)TLLM_CHUNK_ROWS * cols);
        uint32_t chunk_bytes = chunk_data + TLLM_CHUNK_ROWS * 4u;
        for (int r0 = r_begin; r0 < r_end; r0 += TLLM_CHUNK_ROWS) {
            int nr = r_end - r0 < TLLM_CHUNK_ROWS ? r_end - r0 : TLLM_CHUNK_ROWS;
            const uint8_t *cp = (const uint8_t *)w->q + (uint32_t)(r0 / TLLM_CHUNK_ROWS) * chunk_bytes;
            const int8_t *q = (const int8_t *)cp;
            const float *sc = (const float *)(cp + chunk_data);
            for (int r = 0; r < nr; r++) {
                int32_t acc = dot_i8(q + (size_t)r * cols, qbuf, cols);
                out[r0 + r] = (float)acc * sc[r] * sx;
            }
        }
    }
}

#ifndef TLLM_HOST
#include "pico/multicore.h"
#include "pico/sync.h"

typedef struct {
    volatile int state;
    float *out;
    const tllm_mat *w;
    int mode;
    const int8_t *qbuf;
    float sx;
    int r_begin, r_end;
} mm_job;

static mm_job job;
static volatile int core1_ready;

static void core1_entry(void) {
    core1_ready = 1;
    for (;;) {
        uintptr_t incoming = multicore_fifo_pop_blocking();
        if (incoming == 0xACED) {
            mm_job *j = &job;
            matmul_rows(j->out, j->w, j->mode, j->qbuf, j->sx, j->r_begin, j->r_end);
            multicore_fifo_push_blocking(1);
        }
    }
}

static uint32_t core1_stack[8192];

void tllm_launch_core1(void) {
    multicore_launch_core1_with_stack(core1_entry, core1_stack,
                                      sizeof(core1_stack));
    while (!core1_ready) tight_loop_contents();
}

static void run_parallel(float *out, const tllm_mat *w, int mode,
                         const int8_t *qbuf, float sx, int rows) {
    int mid = (rows / 2) & ~(TLLM_CHUNK_ROWS - 1);
    if (mid <= 0) mid = rows / 2;
    job.out = out;
    job.w = w;
    job.mode = mode;
    job.qbuf = qbuf;
    job.sx = sx;
    job.r_begin = mid;
    job.r_end = rows;
    job.state = 1;
    __dmb();
    multicore_fifo_push_blocking(0xACED);
    matmul_rows(out, w, mode, qbuf, sx, 0, mid);
    (void)multicore_fifo_pop_blocking();
    job.state = 0;
}
#endif

static void matmul(float *out, const float *x, const tllm_mat *w, int mode,
                   int8_t *qbuf) {
    int rows = w->rows, cols = w->cols;
    if (mode == 0) {
        for (int r = 0; r < rows; r++) {
            const float *wr = w->f + (size_t)r * cols;
            float acc = 0.0f;
            for (int i = 0; i < cols; i++) acc += wr[i] * x[i];
            out[r] = acc;
        }
        return;
    }
    float sx = quant_vec(x, cols, qbuf);
#if defined(__ARM_FEATURE_DSP)
    if (mode == 2 && tllm_q4_cols(cols) <= 4096)
        pack_act16(qbuf, tllm_q4_cols(cols));
#endif
#ifndef TLLM_HOST
    if (rows * cols >= 262144) {
        run_parallel(out, w, mode, qbuf, sx, rows);
        return;
    }
#endif
    matmul_rows(out, w, mode, qbuf, sx, 0, rows);
}

static void rmsnorm(float *out, const float *x, const float *g, int n) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    ss /= (float)n;
    ss += 1e-5f;
    ss = 1.0f / sqrtf(ss);
    for (int i = 0; i < n; i++) out[i] = x[i] * ss * g[i];
}

static void rope(float *v, const float *freq, int dim, int head_size) {
    for (int i = 0; i < dim; i += 2) {
        int fi = i % head_size;
        float a = v[i], b = v[i + 1];
        float c = freq[fi], s = freq[fi + 1];
        v[i] = a * c - b * s;
        v[i + 1] = a * s + b * c;
    }
}

static void softmax(float *x, int n) {
    float mx = x[0];
    for (int i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
    float sum = 0.0f;
    for (int i = 0; i < n; i++) { x[i] = expf(x[i] - mx); sum += x[i]; }
    for (int i = 0; i < n; i++) x[i] /= sum;
}

static void forward_body(const tllm_model *m, tllm_state *s, int token, int pos) {
    int d = m->cfg.dim, kv = m->kv_dim, hs = m->head_size;
    int nh = m->cfg.n_heads, nkv = m->cfg.n_kv_heads;
    const float *freq = m->freq + (size_t)pos * hs;

    if (m->mode == 2) {
        uint32_t chunk_bytes = tllm_q4_chunk_bytes(d);
        uint32_t data_bytes = (uint32_t)TLLM_CHUNK_ROWS * (tllm_q4_cols(d) / 2);
        const uint8_t *cp = (const uint8_t *)m->embed.q +
                            (uint32_t)(token / TLLM_CHUNK_ROWS) * chunk_bytes;
        int within = token % TLLM_CHUNK_ROWS;
        const uint8_t *row = cp + (size_t)within * (tllm_q4_cols(d) / 2);
        const uint16_t *scales = (const uint16_t *)(cp + data_bytes) +
                                 (size_t)within * (tllm_q4_cols(d) / TLLM_Q4_BLOCK);
        for (int j = 0; j < d; j++) {
            int blk = j / TLLM_Q4_BLOCK;
            int nib = (j % 2 == 0) ? (row[j / 2] & 0xFu) : (row[j / 2] >> 4);
            s->x[j] = (float)(nib - 8) * fp16_to_float(scales[blk]);
        }
    } else if (m->mode == 1) {
        uint32_t chunk_data = tllm_align4((uint32_t)TLLM_CHUNK_ROWS * d);
        uint32_t chunk_bytes = chunk_data + TLLM_CHUNK_ROWS * 4u;
        const uint8_t *cp = (const uint8_t *)m->embed.q +
                            (uint32_t)(token / TLLM_CHUNK_ROWS) * chunk_bytes;
        float sc = ((const float *)(cp + chunk_data))[token % TLLM_CHUNK_ROWS];
        const int8_t *row = (const int8_t *)cp + (size_t)(token % TLLM_CHUNK_ROWS) * d;
        for (int i = 0; i < d; i++) s->x[i] = (float)row[i] * sc;
    } else {
        memcpy(s->x, m->embed.f + (size_t)token * d, (size_t)d * 4);
    }

    for (int l = 0; l < m->cfg.n_layers; l++) {
        tllm_layer ly;
        tllm_layer_view(m, tllm_layer_block(m, l), &ly);
        rmsnorm(s->xb, s->x, ly.rms_att, d);
        matmul(s->q, s->xb, &ly.wq, m->mode, s->qbuf);
        matmul(s->k, s->xb, &ly.wk, m->mode, s->qbuf);
        matmul(s->v, s->xb, &ly.wv, m->mode, s->qbuf);
        rope(s->q, freq, d, hs);
        rope(s->k, freq, kv, hs);

        size_t base = ((size_t)l * m->cfg.seq_len + pos) * kv;
        if (m->int8) {
            float ks = quant_vec(s->k, kv, s->kc_q + base);
            float vs = quant_vec(s->v, kv, s->vc_q + base);
            s->ks[(size_t)l * m->cfg.seq_len + pos] = ks;
            s->vs[(size_t)l * m->cfg.seq_len + pos] = vs;
        } else {
            memcpy(s->kc_f + base, s->k, (size_t)kv * 4);
            memcpy(s->vc_f + base, s->v, (size_t)kv * 4);
        }

        float inv_sqrt = 1.0f / sqrtf((float)hs);
        int rep = nh / nkv;
        for (int h = 0; h < nh; h++) {
            const float *qh = s->q + h * hs;
            int kvh = h / rep;
            int off = kvh * hs;
            for (int t = 0; t <= pos; t++) {
                size_t tb = ((size_t)l * m->cfg.seq_len + t) * kv + off;
                float acc = 0.0f;
                if (m->int8) {
                    float ks = s->ks[(size_t)l * m->cfg.seq_len + t];
                    const int8_t *kt = s->kc_q + tb;
                    for (int i = 0; i < hs; i++)
                        acc += qh[i] * ((float)kt[i] * ks);
                } else {
                    const float *kt = s->kc_f + tb;
                    for (int i = 0; i < hs; i++) acc += qh[i] * kt[i];
                }
                s->att[t] = acc * inv_sqrt;
            }
            softmax(s->att, pos + 1);
            float *out = s->xb2 + h * hs;
            memset(out, 0, (size_t)hs * 4);
            for (int t = 0; t <= pos; t++) {
                size_t tb = ((size_t)l * m->cfg.seq_len + t) * kv + off;
                float a = s->att[t];
                if (m->int8) {
                    float vs = s->vs[(size_t)l * m->cfg.seq_len + t];
                    const int8_t *vt = s->vc_q + tb;
                    for (int i = 0; i < hs; i++)
                        out[i] += a * ((float)vt[i] * vs);
                } else {
                    const float *vt = s->vc_f + tb;
                    for (int i = 0; i < hs; i++) out[i] += a * vt[i];
                }
            }
        }
        matmul(s->xb, s->xb2, &ly.wo, m->mode, s->qbuf);
        for (int i = 0; i < d; i++) s->x[i] += s->xb[i];
        rmsnorm(s->xb, s->x, ly.rms_ffn, d);
        matmul(s->hb, s->xb, &ly.w1, m->mode, s->qbuf);
        matmul(s->hb2, s->xb, &ly.w3, m->mode, s->qbuf);
        for (int i = 0; i < m->cfg.hidden_dim; i++) {
            float v = s->hb[i];
            v = v / (1.0f + expf(-v));
            s->hb[i] = v * s->hb2[i];
        }
        matmul(s->xb, s->hb, &ly.w2, m->mode, s->qbuf);
        for (int i = 0; i < d; i++) s->x[i] += s->xb[i];
    }
    rmsnorm(s->x, s->x, m->rms_final, d);
}

float *tllm_forward(const tllm_model *m, tllm_state *s, int token, int pos) {
    forward_body(m, s, token, pos);
    matmul(s->logits, s->x, &m->wcls, m->mode, s->qbuf);
    return s->logits;
}

int tllm_forward_argmax(const tllm_model *m, tllm_state *s, int token, int pos) {
    forward_body(m, s, token, pos);
    const tllm_mat *w = &m->wcls;
    int d = m->cfg.dim, best = 0;
    float best_val = 0.0f;
    if (m->mode == 2) {
        float sx = quant_vec(s->x, d, s->qbuf);
        uint32_t chunk_bytes = tllm_q4_chunk_bytes(d);
        uint32_t data_bytes = (uint32_t)TLLM_CHUNK_ROWS * (tllm_q4_cols(d) / 2);
        for (int r0 = 0; r0 < w->rows; r0 += TLLM_CHUNK_ROWS) {
            int nr = w->rows - r0 < TLLM_CHUNK_ROWS ? w->rows - r0 : TLLM_CHUNK_ROWS;
            const uint8_t *cp = (const uint8_t *)w->q +
                                (uint32_t)(r0 / TLLM_CHUNK_ROWS) * chunk_bytes;
            const uint8_t *packed = cp;
            const uint16_t *scales = (const uint16_t *)(cp + data_bytes);
            int pb = tllm_q4_cols(d) / 2;
            for (int r = 0; r < nr; r++) {
                float acc = dot_q4(packed + (size_t)r * pb,
                                   scales + (size_t)r * (tllm_q4_cols(d) / TLLM_Q4_BLOCK),
                                   s->qbuf, tllm_q4_cols(d));
                float val = sample_score(s, acc * sx);
                if (r0 + r == 0 || val > best_val) { best = r0 + r; best_val = val; }
            }
        }
    } else if (m->mode == 1) {
        float sx = quant_vec(s->x, d, s->qbuf);
        uint32_t chunk_data = tllm_align4((uint32_t)TLLM_CHUNK_ROWS * d);
        uint32_t chunk_bytes = chunk_data + TLLM_CHUNK_ROWS * 4u;
        for (int r0 = 0; r0 < w->rows; r0 += TLLM_CHUNK_ROWS) {
            int nr = w->rows - r0 < TLLM_CHUNK_ROWS ? w->rows - r0 : TLLM_CHUNK_ROWS;
            const uint8_t *cp = (const uint8_t *)w->q +
                                (uint32_t)(r0 / TLLM_CHUNK_ROWS) * chunk_bytes;
            const int8_t *q = (const int8_t *)cp;
            const float *sc = (const float *)(cp + chunk_data);
            for (int r = 0; r < nr; r++) {
                int32_t acc = dot_i8(q + (size_t)r * d, s->qbuf, d);
                float val = sample_score(s, (float)acc * sc[r] * sx);
                if (r0 + r == 0 || val > best_val) { best = r0 + r; best_val = val; }
            }
        }
    } else {
        for (int r = 0; r < w->rows; r++) {
            const float *wr = w->f + (size_t)r * d;
            float acc = 0.0f;
            for (int i = 0; i < d; i++) acc += wr[i] * s->x[i];
            float v2 = sample_score(s, acc);
            if (r == 0 || v2 > best_val) { best = r; best_val = v2; }
        }
    }
    return best;
}

static int sd_rd(const tllm_model *m, uint32_t off, void *buf, uint32_t len) {
    return m->read(m->read_ctx, off, buf, len) == 0 ? 0 : -1;
}

static int matmul_sd(const tllm_model *m, tllm_state *s, float *out,
                     const float *x, uint32_t mat_off, int rows, int cols) {
    if (m->mode == 2) {
        float sx = quant_vec(x, cols, s->qbuf);
        uint32_t chunk_bytes = tllm_q4_chunk_bytes(cols);
        uint32_t data_bytes = (uint32_t)TLLM_CHUNK_ROWS * (tllm_q4_cols(cols) / 2);
        if (chunk_bytes > s->tile_bytes) return -1;
        uint32_t off = mat_off;
        int pb = tllm_q4_cols(cols) / 2;
        int scb = tllm_q4_cols(cols) / TLLM_Q4_BLOCK;
        for (int r0 = 0; r0 < rows; r0 += TLLM_CHUNK_ROWS) {
            int nr = rows - r0 < TLLM_CHUNK_ROWS ? rows - r0 : TLLM_CHUNK_ROWS;
            uint32_t want = data_bytes + (uint32_t)nr * scb * 2u;
            if (sd_rd(m, off, s->tile, want)) return -1;
            off = mat_off + (uint32_t)(r0 / TLLM_CHUNK_ROWS + 1) * chunk_bytes;
            const uint8_t *packed = s->tile;
            const uint16_t *scales = (const uint16_t *)(s->tile + data_bytes);
            for (int r = 0; r < nr; r++) {
                float acc = dot_q4(packed + (size_t)r * pb,
                                   scales + (size_t)r * scb, s->qbuf, tllm_q4_cols(cols));
                out[r0 + r] = acc * sx;
            }
        }
    } else if (m->mode == 1) {
        float sx = quant_vec(x, cols, s->qbuf);
        uint32_t chunk_data = tllm_align4((uint32_t)TLLM_CHUNK_ROWS * cols);
        uint32_t chunk_bytes = chunk_data + TLLM_CHUNK_ROWS * 4u;
        if (chunk_bytes > s->tile_bytes) return -1;
        uint32_t off = mat_off;
        for (int r0 = 0; r0 < rows; r0 += TLLM_CHUNK_ROWS) {
            int nr = rows - r0 < TLLM_CHUNK_ROWS ? rows - r0 : TLLM_CHUNK_ROWS;
            uint32_t want = chunk_data + (uint32_t)nr * 4u;
            if (sd_rd(m, off, s->tile, want)) return -1;
            off = mat_off + (uint32_t)(r0 / TLLM_CHUNK_ROWS + 1) * chunk_bytes;
            const int8_t *q = (const int8_t *)s->tile;
            const float *sc = (const float *)(s->tile + chunk_data);
            for (int r = 0; r < nr; r++) {
                int32_t acc = dot_i8(q + (size_t)r * cols, s->qbuf, cols);
                out[r0 + r] = (float)acc * sc[r] * sx;
            }
        }
    } else {
        int tile_rows = (int)(s->tile_bytes / ((uint32_t)cols * 4));
        if (tile_rows < 1) tile_rows = 1;
        if (tile_rows > rows) tile_rows = rows;
        for (int r0 = 0; r0 < rows; r0 += tile_rows) {
            int nr = rows - r0 < tile_rows ? rows - r0 : tile_rows;
            uint32_t len = (uint32_t)nr * cols * 4;
            if (sd_rd(m, mat_off + (uint32_t)r0 * cols * 4, s->tile, len))
                return -1;
            const float *w = (const float *)s->tile;
            for (int r = 0; r < nr; r++) {
                const float *wr = w + (size_t)r * cols;
                float acc = 0.0f;
                for (int i = 0; i < cols; i++) acc += wr[i] * x[i];
                out[r0 + r] = acc;
            }
        }
    }
    return 0;
}

static int forward_body_sd(const tllm_model *m, tllm_state *s, int token, int pos) {
    int d = m->cfg.dim, h = m->cfg.hidden_dim, kv = m->kv_dim, hs = m->head_size;
    int nh = m->cfg.n_heads, nkv = m->cfg.n_kv_heads;
    uint32_t fin_off = m->offsets[m->cfg.n_layers + 1];
    uint32_t freq_base = fin_off + (uint32_t)d * 4u;
    if (sd_rd(m, freq_base + (uint32_t)pos * hs * 4, s->freq_row,
              (uint32_t)hs * 4))
        return -1;
    const float *freq = s->freq_row;

    uint32_t emb_off = m->offsets[0];
    if (m->mode == 2) {
        uint32_t chunk_bytes = tllm_q4_chunk_bytes(d);
        uint32_t data_bytes = (uint32_t)TLLM_CHUNK_ROWS * (tllm_q4_cols(d) / 2);
        uint32_t coff = emb_off + (uint32_t)(token / TLLM_CHUNK_ROWS) * chunk_bytes;
        int within = token % TLLM_CHUNK_ROWS;
        int pb = tllm_q4_cols(d) / 2;
        int scb = tllm_q4_cols(d) / TLLM_Q4_BLOCK;
        if (sd_rd(m, coff + (uint32_t)within * pb, s->tile, (uint32_t)pb))
            return -1;
        uint16_t scales[64];
        if (scb > 64) return -1;
        if (sd_rd(m, coff + data_bytes + (uint32_t)within * scb * 2, scales,
                  (uint32_t)scb * 2))
            return -1;
        const uint8_t *row = s->tile;
        for (int j = 0; j < d; j++) {
            int blk = j / TLLM_Q4_BLOCK;
            int nib = (j % 2 == 0) ? (row[j / 2] & 0xFu) : (row[j / 2] >> 4);
            s->x[j] = (float)(nib - 8) * fp16_to_float(scales[blk]);
        }
    } else if (m->mode == 1) {
        uint32_t chunk_data = tllm_align4((uint32_t)TLLM_CHUNK_ROWS * d);
        uint32_t chunk_bytes = chunk_data + TLLM_CHUNK_ROWS * 4u;
        uint32_t coff = emb_off + (uint32_t)(token / TLLM_CHUNK_ROWS) * chunk_bytes;
        int within = token % TLLM_CHUNK_ROWS;
        if (sd_rd(m, coff + (uint32_t)within * d, s->tile, (uint32_t)d))
            return -1;
        float sc;
        if (sd_rd(m, coff + chunk_data + (uint32_t)within * 4, &sc, 4)) return -1;
        const int8_t *row = (const int8_t *)s->tile;
        for (int i = 0; i < d; i++) s->x[i] = (float)row[i] * sc;
    } else {
        if (sd_rd(m, emb_off + (uint32_t)token * d * 4, s->x, (uint32_t)d * 4))
            return -1;
    }

    for (int l = 0; l < m->cfg.n_layers; l++) {
        uint32_t lb = m->offsets[l + 1];
        tllm_layer_off o;
        tllm_layer_offsets(m, &o);
        const float *rms_w = (const float *)s->tile;

        if (sd_rd(m, lb + o.rms_att, s->tile, (uint32_t)d * 4)) return -1;
        rmsnorm(s->xb, s->x, rms_w, d);
        if (matmul_sd(m, s, s->q, s->xb, lb + o.wq, d, d)) return -1;
        if (matmul_sd(m, s, s->k, s->xb, lb + o.wk, kv, d)) return -1;
        if (matmul_sd(m, s, s->v, s->xb, lb + o.wv, kv, d)) return -1;
        rope(s->q, freq, d, hs);
        rope(s->k, freq, kv, hs);

        size_t base = ((size_t)l * m->cfg.seq_len + pos) * kv;
        if (m->int8) {
            float ks = quant_vec(s->k, kv, s->kc_q + base);
            float vs = quant_vec(s->v, kv, s->vc_q + base);
            s->ks[(size_t)l * m->cfg.seq_len + pos] = ks;
            s->vs[(size_t)l * m->cfg.seq_len + pos] = vs;
        } else {
            memcpy(s->kc_f + base, s->k, (size_t)kv * 4);
            memcpy(s->vc_f + base, s->v, (size_t)kv * 4);
        }

        float inv_sqrt = 1.0f / sqrtf((float)hs);
        int rep = nh / nkv;
        for (int hh = 0; hh < nh; hh++) {
            const float *qh = s->q + hh * hs;
            int kvh = hh / rep;
            int off = kvh * hs;
            for (int t = 0; t <= pos; t++) {
                size_t tb = ((size_t)l * m->cfg.seq_len + t) * kv + off;
                float acc = 0.0f;
                if (m->int8) {
                    float ks = s->ks[(size_t)l * m->cfg.seq_len + t];
                    const int8_t *kt = s->kc_q + tb;
                    for (int i = 0; i < hs; i++)
                        acc += qh[i] * ((float)kt[i] * ks);
                } else {
                    const float *kt = s->kc_f + tb;
                    for (int i = 0; i < hs; i++) acc += qh[i] * kt[i];
                }
                s->att[t] = acc * inv_sqrt;
            }
            softmax(s->att, pos + 1);
            float *out = s->xb2 + hh * hs;
            memset(out, 0, (size_t)hs * 4);
            for (int t = 0; t <= pos; t++) {
                size_t tb = ((size_t)l * m->cfg.seq_len + t) * kv + off;
                float a = s->att[t];
                if (m->int8) {
                    float vs = s->vs[(size_t)l * m->cfg.seq_len + t];
                    const int8_t *vt = s->vc_q + tb;
                    for (int i = 0; i < hs; i++)
                        out[i] += a * ((float)vt[i] * vs);
                } else {
                    const float *vt = s->vc_f + tb;
                    for (int i = 0; i < hs; i++) out[i] += a * vt[i];
                }
            }
        }
        if (matmul_sd(m, s, s->xb, s->xb2, lb + o.wo, d, d)) return -1;
        for (int i = 0; i < d; i++) s->x[i] += s->xb[i];
        if (sd_rd(m, lb + o.rms_ffn, s->tile, (uint32_t)d * 4)) return -1;
        rmsnorm(s->xb, s->x, rms_w, d);
        if (matmul_sd(m, s, s->hb, s->xb, lb + o.w1, h, d)) return -1;
        if (matmul_sd(m, s, s->hb2, s->xb, lb + o.w3, h, d)) return -1;
        for (int i = 0; i < h; i++) {
            float v = s->hb[i];
            v = v / (1.0f + expf(-v));
            s->hb[i] = v * s->hb2[i];
        }
        if (matmul_sd(m, s, s->xb, s->hb, lb + o.w2, d, h)) return -1;
        for (int i = 0; i < d; i++) s->x[i] += s->xb[i];
    }

    if (sd_rd(m, fin_off, s->tile, (uint32_t)d * 4)) return -1;
    rmsnorm(s->x, s->x, (const float *)s->tile, d);
    return 0;
}

static int classify_sd(const tllm_model *m, tllm_state *s) {
    int d = m->cfg.dim, V = m->cfg.vocab_size;
    uint32_t fin_off = m->offsets[m->cfg.n_layers + 1];
    uint32_t cls_off;
    if (m->cfg.shared_weights) {
        cls_off = m->offsets[0];
    } else {
        cls_off = fin_off + (uint32_t)d * 4u +
                  (uint32_t)m->cfg.seq_len * m->head_size * 4u;
    }
    int best = 0;
    float best_val = 0.0f;
    if (m->mode == 2) {
        float sx = quant_vec(s->x, d, s->qbuf);
        uint32_t chunk_bytes = tllm_q4_chunk_bytes(d);
        uint32_t data_bytes = (uint32_t)TLLM_CHUNK_ROWS * (tllm_q4_cols(d) / 2);
        if (chunk_bytes > s->tile_bytes) return -1;
        uint32_t off = cls_off;
        int pb = tllm_q4_cols(d) / 2;
        int scb = tllm_q4_cols(d) / TLLM_Q4_BLOCK;
        for (int r0 = 0; r0 < V; r0 += TLLM_CHUNK_ROWS) {
            int nr = V - r0 < TLLM_CHUNK_ROWS ? V - r0 : TLLM_CHUNK_ROWS;
            uint32_t want = data_bytes + (uint32_t)nr * scb * 2u;
            if (sd_rd(m, off, s->tile, want)) return -1;
            off = cls_off + (uint32_t)(r0 / TLLM_CHUNK_ROWS + 1) * chunk_bytes;
            const uint8_t *packed = s->tile;
            const uint16_t *scales = (const uint16_t *)(s->tile + data_bytes);
            for (int r = 0; r < nr; r++) {
                float acc = dot_q4(packed + (size_t)r * pb,
                                   scales + (size_t)r * scb, s->qbuf, tllm_q4_cols(d));
                float val = sample_score(s, acc * sx);
                if (r0 + r == 0 || val > best_val) {
                    best = r0 + r;
                    best_val = val;
                }
            }
        }
    } else if (m->mode == 1) {
        float sx = quant_vec(s->x, d, s->qbuf);
        uint32_t chunk_data = tllm_align4((uint32_t)TLLM_CHUNK_ROWS * d);
        uint32_t chunk_bytes = chunk_data + TLLM_CHUNK_ROWS * 4u;
        if (chunk_bytes > s->tile_bytes) return -1;
        uint32_t off = cls_off;
        for (int r0 = 0; r0 < V; r0 += TLLM_CHUNK_ROWS) {
            int nr = V - r0 < TLLM_CHUNK_ROWS ? V - r0 : TLLM_CHUNK_ROWS;
            uint32_t want = chunk_data + (uint32_t)nr * 4u;
            if (sd_rd(m, off, s->tile, want)) return -1;
            off = cls_off + (uint32_t)(r0 / TLLM_CHUNK_ROWS + 1) * chunk_bytes;
            const int8_t *q = (const int8_t *)s->tile;
            const float *sc = (const float *)(s->tile + chunk_data);
            for (int r = 0; r < nr; r++) {
                int32_t acc = dot_i8(q + (size_t)r * d, s->qbuf, d);
                float val = sample_score(s, (float)acc * sc[r] * sx);
                if (r0 + r == 0 || val > best_val) {
                    best = r0 + r;
                    best_val = val;
                }
            }
        }
    } else {
        int tile_rows = (int)(s->tile_bytes / ((uint32_t)d * 4));
        if (tile_rows < 1) tile_rows = 1;
        for (int r0 = 0; r0 < V; r0 += tile_rows) {
            int nr = V - r0 < tile_rows ? V - r0 : tile_rows;
            if (sd_rd(m, cls_off + (uint32_t)r0 * d * 4, s->tile,
                      (uint32_t)nr * d * 4))
                return -1;
            const float *w = (const float *)s->tile;
            for (int r = 0; r < nr; r++) {
                const float *wr = w + (size_t)r * d;
                float acc = 0.0f;
                for (int i = 0; i < d; i++) acc += wr[i] * s->x[i];
                float v2 = sample_score(s, acc);
                if (r0 + r == 0 || v2 > best_val) {
                    best = r0 + r;
                    best_val = v2;
                }
            }
        }
    }
    return best;
}

int tllm_forward_sd(const tllm_model *m, tllm_state *s, int token, int pos) {
    if (forward_body_sd(m, s, token, pos) != 0) return -1;
    return classify_sd(m, s);
}

static int matmul_sd_batch(const tllm_model *m, tllm_state *s, float *out,
                           const float *X, int P, uint32_t mat_off,
                           int rows, int cols) {
    if (m->mode == 2) {
        uint32_t chunk_bytes = tllm_q4_chunk_bytes(cols);
        uint32_t data_bytes = (uint32_t)TLLM_CHUNK_ROWS * (tllm_q4_cols(cols) / 2);
        if (chunk_bytes > s->tile_bytes) return -1;
        int pb = tllm_q4_cols(cols) / 2;
        int scb = tllm_q4_cols(cols) / TLLM_Q4_BLOCK;
        uint32_t off = mat_off;
        float *sxs = (float *)(s->tile + s->tile_bytes - (uint32_t)P * 4u);
        for (int p = 0; p < P; p++)
            sxs[p] = quant_vec(X + (size_t)p * cols, cols,
                               (int8_t *)(s->tile + s->tile_bytes - (uint32_t)P * 4u -
                                          (uint32_t)(p + 1) * cols));
        for (int r0 = 0; r0 < rows; r0 += TLLM_CHUNK_ROWS) {
            int nr = rows - r0 < TLLM_CHUNK_ROWS ? rows - r0 : TLLM_CHUNK_ROWS;
            uint32_t want = data_bytes + (uint32_t)nr * scb * 2u;
            if (sd_rd(m, off, s->tile, want)) return -1;
            off = mat_off + (uint32_t)(r0 / TLLM_CHUNK_ROWS + 1) * chunk_bytes;
            const uint8_t *packed = s->tile;
            const uint16_t *scales = (const uint16_t *)(s->tile + data_bytes);
            for (int p = 0; p < P; p++) {
                const int8_t *qp = (const int8_t *)(s->tile + s->tile_bytes -
                                                    (uint32_t)P * 4u -
                                                    (uint32_t)(p + 1) * cols);
                float *op = out + (size_t)p * rows;
                for (int r = 0; r < nr; r++) {
                    float acc = dot_q4(packed + (size_t)r * pb,
                                       scales + (size_t)r * scb, qp,
                                       tllm_q4_cols(cols));
                    op[r0 + r] = acc * sxs[p];
                }
            }
        }
    } else if (m->mode == 1) {
        uint32_t chunk_data = tllm_align4((uint32_t)TLLM_CHUNK_ROWS * cols);
        uint32_t chunk_bytes = chunk_data + TLLM_CHUNK_ROWS * 4u;
        if (chunk_bytes > s->tile_bytes) return -1;
        uint32_t off = mat_off;
        float *sxs = (float *)(s->tile + s->tile_bytes - (uint32_t)P * 4u);
        for (int p = 0; p < P; p++)
            sxs[p] = quant_vec(X + (size_t)p * cols, cols,
                               (int8_t *)(s->tile + s->tile_bytes - (uint32_t)P * 4u -
                                          (uint32_t)(p + 1) * cols));
        for (int r0 = 0; r0 < rows; r0 += TLLM_CHUNK_ROWS) {
            int nr = rows - r0 < TLLM_CHUNK_ROWS ? rows - r0 : TLLM_CHUNK_ROWS;
            uint32_t want = chunk_data + (uint32_t)nr * 4u;
            if (sd_rd(m, off, s->tile, want)) return -1;
            off = mat_off + (uint32_t)(r0 / TLLM_CHUNK_ROWS + 1) * chunk_bytes;
            const int8_t *q = (const int8_t *)s->tile;
            const float *sc = (const float *)(s->tile + chunk_data);
            for (int p = 0; p < P; p++) {
                const int8_t *qp = (const int8_t *)(s->tile + s->tile_bytes -
                                                    (uint32_t)P * 4u -
                                                    (uint32_t)(p + 1) * cols);
                float *op = out + (size_t)p * rows;
                for (int r = 0; r < nr; r++) {
                    int32_t acc = dot_i8(q + (size_t)r * cols, qp, cols);
                    op[r0 + r] = (float)acc * sc[r] * sxs[p];
                }
            }
        }
    } else {
        int tile_rows = (int)(s->tile_bytes / ((uint32_t)cols * 4));
        if (tile_rows < 1) tile_rows = 1;
        if (tile_rows > rows) tile_rows = rows;
        uint32_t off = mat_off;
        for (int r0 = 0; r0 < rows; r0 += tile_rows) {
            int nr = rows - r0 < tile_rows ? rows - r0 : tile_rows;
            uint32_t len = (uint32_t)nr * cols * 4;
            if (sd_rd(m, off, s->tile, len)) return -1;
            off += len;
            const float *w = (const float *)s->tile;
            for (int p = 0; p < P; p++) {
                const float *xp = X + (size_t)p * cols;
                float *op = out + (size_t)p * rows;
                for (int r = 0; r < nr; r++) {
                    const float *wr = w + (size_t)r * cols;
                    float acc = 0.0f;
                    for (int i = 0; i < cols; i++) acc += wr[i] * xp[i];
                    op[r0 + r] = acc;
                }
            }
        }
    }
    return 0;
}

size_t tllm_prefill_bytes(const tllm_model *m, int P) {
    size_t floats = (size_t)P * (4 * m->cfg.dim + 2 * m->kv_dim +
                                 2 * m->cfg.hidden_dim);
    return (floats * 4 + 15u) & ~(size_t)15u;
}

int tllm_prefill_sd(const tllm_model *m, tllm_state *s, const int *tokens,
                    int P, int base_pos, void *scratch, int want_argmax) {
    int d = m->cfg.dim, h = m->cfg.hidden_dim, kv = m->kv_dim, hs = m->head_size;
    int nh = m->cfg.n_heads, nkv = m->cfg.n_kv_heads;
    float *fp = (float *)scratch;
    float *X = fp; fp += (size_t)P * d;
    float *XB = fp; fp += (size_t)P * d;
    float *XB2 = fp; fp += (size_t)P * d;
    float *Q = fp; fp += (size_t)P * d;
    float *K = fp; fp += (size_t)P * kv;
    float *Vv = fp; fp += (size_t)P * kv;
    float *HB = fp; fp += (size_t)P * h;
    float *HB2 = fp; fp += (size_t)P * h;
    (void)fp;

    uint32_t emb_off = m->offsets[0];
    uint32_t fin_off = m->offsets[m->cfg.n_layers + 1];
    uint32_t freq_base = fin_off + (uint32_t)d * 4u;

    for (int p = 0; p < P; p++) {
        int token = tokens[p];
        float *x = X + (size_t)p * d;
        if (m->mode == 2) {
            uint32_t chunk_bytes = tllm_q4_chunk_bytes(d);
            uint32_t data_bytes = (uint32_t)TLLM_CHUNK_ROWS * (tllm_q4_cols(d) / 2);
            uint32_t coff = emb_off + (uint32_t)(token / TLLM_CHUNK_ROWS) * chunk_bytes;
            int within = token % TLLM_CHUNK_ROWS;
            int pb = tllm_q4_cols(d) / 2;
            int scb = tllm_q4_cols(d) / TLLM_Q4_BLOCK;
            if (sd_rd(m, coff + (uint32_t)within * pb, s->tile, (uint32_t)pb))
                return -1;
            uint16_t scales[64];
            if (scb > 64) return -1;
            if (sd_rd(m, coff + data_bytes + (uint32_t)within * scb * 2, scales,
                      (uint32_t)scb * 2))
                return -1;
            const uint8_t *row = s->tile;
            for (int j = 0; j < d; j++) {
                int blk = j / TLLM_Q4_BLOCK;
                int nib = (j % 2 == 0) ? (row[j / 2] & 0xFu) : (row[j / 2] >> 4);
                x[j] = (float)(nib - 8) * fp16_to_float(scales[blk]);
            }
        } else if (m->mode == 1) {
            uint32_t chunk_data = tllm_align4((uint32_t)TLLM_CHUNK_ROWS * d);
            uint32_t chunk_bytes = chunk_data + TLLM_CHUNK_ROWS * 4u;
            uint32_t coff = emb_off + (uint32_t)(token / TLLM_CHUNK_ROWS) * chunk_bytes;
            int within = token % TLLM_CHUNK_ROWS;
            if (sd_rd(m, coff + (uint32_t)within * d, s->tile, (uint32_t)d))
                return -1;
            float sc;
            if (sd_rd(m, coff + chunk_data + (uint32_t)within * 4, &sc, 4))
                return -1;
            const int8_t *row = (const int8_t *)s->tile;
            for (int i2 = 0; i2 < d; i2++) x[i2] = (float)row[i2] * sc;
        } else {
            if (sd_rd(m, emb_off + (uint32_t)token * d * 4, x, (uint32_t)d * 4))
                return -1;
        }
    }

    float inv_sqrt = 1.0f / sqrtf((float)hs);
    int rep = nh / nkv;
    for (int l = 0; l < m->cfg.n_layers; l++) {
        uint32_t lb = m->offsets[l + 1];
        tllm_layer_off o;
        tllm_layer_offsets(m, &o);
        const float *rms_w = (const float *)s->tile;

        if (sd_rd(m, lb + o.rms_att, s->tile, (uint32_t)d * 4)) return -1;
        for (int p = 0; p < P; p++)
            rmsnorm(XB + (size_t)p * d, X + (size_t)p * d, rms_w, d);
        if (matmul_sd_batch(m, s, Q, XB, P, lb + o.wq, d, d)) return -1;
        if (matmul_sd_batch(m, s, K, XB, P, lb + o.wk, kv, d)) return -1;
        if (matmul_sd_batch(m, s, Vv, XB, P, lb + o.wv, kv, d)) return -1;

        for (int p = 0; p < P; p++) {
            int pos = base_pos + p;
            if (sd_rd(m, freq_base + (uint32_t)pos * hs * 4, s->freq_row,
                      (uint32_t)hs * 4))
                return -1;
            rope(Q + (size_t)p * d, s->freq_row, d, hs);
            rope(K + (size_t)p * kv, s->freq_row, kv, hs);
            size_t kvbase = ((size_t)l * m->cfg.seq_len + pos) * kv;
            if (m->int8) {
                float ks = quant_vec(K + (size_t)p * kv, kv, s->kc_q + kvbase);
                float vs = quant_vec(Vv + (size_t)p * kv, kv, s->vc_q + kvbase);
                s->ks[(size_t)l * m->cfg.seq_len + pos] = ks;
                s->vs[(size_t)l * m->cfg.seq_len + pos] = vs;
            } else {
                memcpy(s->kc_f + kvbase, K + (size_t)p * kv, (size_t)kv * 4);
                memcpy(s->vc_f + kvbase, Vv + (size_t)p * kv, (size_t)kv * 4);
            }
        }

        for (int p = 0; p < P; p++) {
            int pos = base_pos + p;
            float *qp = Q + (size_t)p * d;
            float *outp = XB2 + (size_t)p * d;
            for (int hh = 0; hh < nh; hh++) {
                const float *qh = qp + hh * hs;
                int kvh = hh / rep;
                int off = kvh * hs;
                for (int t = 0; t <= pos; t++) {
                    size_t tb = ((size_t)l * m->cfg.seq_len + t) * kv + off;
                    float acc = 0.0f;
                    if (m->int8) {
                        float ks = s->ks[(size_t)l * m->cfg.seq_len + t];
                        const int8_t *kt = s->kc_q + tb;
                        for (int i = 0; i < hs; i++)
                            acc += qh[i] * ((float)kt[i] * ks);
                    } else {
                        const float *kt = s->kc_f + tb;
                        for (int i = 0; i < hs; i++) acc += qh[i] * kt[i];
                    }
                    s->att[t] = acc * inv_sqrt;
                }
                softmax(s->att, pos + 1);
                float *out = outp + hh * hs;
                memset(out, 0, (size_t)hs * 4);
                for (int t = 0; t <= pos; t++) {
                    size_t tb = ((size_t)l * m->cfg.seq_len + t) * kv + off;
                    float a = s->att[t];
                    if (m->int8) {
                        float vs = s->vs[(size_t)l * m->cfg.seq_len + t];
                        const int8_t *vt = s->vc_q + tb;
                        for (int i = 0; i < hs; i++)
                            out[i] += a * ((float)vt[i] * vs);
                    } else {
                        const float *vt = s->vc_f + tb;
                        for (int i = 0; i < hs; i++) out[i] += a * vt[i];
                    }
                }
            }
        }

        if (matmul_sd_batch(m, s, XB, XB2, P, lb + o.wo, d, d)) return -1;
        for (int p = 0; p < P; p++) {
            float *xp = X + (size_t)p * d;
            float *xbp = XB + (size_t)p * d;
            for (int i = 0; i < d; i++) xp[i] += xbp[i];
        }
        if (sd_rd(m, lb + o.rms_ffn, s->tile, (uint32_t)d * 4)) return -1;
        for (int p = 0; p < P; p++)
            rmsnorm(XB + (size_t)p * d, X + (size_t)p * d, rms_w, d);
        if (matmul_sd_batch(m, s, HB, XB, P, lb + o.w1, h, d)) return -1;
        if (matmul_sd_batch(m, s, HB2, XB, P, lb + o.w3, h, d)) return -1;
        for (int p = 0; p < P; p++) {
            float *hbp = HB + (size_t)p * h;
            float *hb2p = HB2 + (size_t)p * h;
            for (int i = 0; i < h; i++) {
                float v = hbp[i];
                v = v / (1.0f + expf(-v));
                hbp[i] = v * hb2p[i];
            }
        }
        if (matmul_sd_batch(m, s, XB, HB, P, lb + o.w2, d, h)) return -1;
        for (int p = 0; p < P; p++) {
            float *xp = X + (size_t)p * d;
            float *xbp = XB + (size_t)p * d;
            for (int i = 0; i < d; i++) xp[i] += xbp[i];
        }
    }

    if (sd_rd(m, fin_off, s->tile, (uint32_t)d * 4)) return -1;
    rmsnorm(s->x, X + (size_t)(P - 1) * d, (const float *)s->tile, d);
    if (!want_argmax) return 0;
    return classify_sd(m, s);
}


int tllm_argmax(const float *v, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) if (v[i] > v[best]) best = i;
    return best;
}