#ifndef TLLM_CORE_H
#define TLLM_CORE_H

#include <stddef.h>
#include "model.h"

typedef struct {
    float *x, *xb, *xb2, *hb, *hb2, *q, *k, *v, *att, *logits;
    int8_t *qbuf;
    float *kc_f, *vc_f;
    int8_t *kc_q, *vc_q;
    float *ks, *vs;
    uint8_t *tile;
    uint32_t tile_bytes;
    float *freq_row;
    float sample_temp;
} tllm_state;

int tllm_model_open(const void *image, size_t len, tllm_model *m);
int tllm_model_open_sd(tllm_read_fn rd, void *rctx, uint32_t file_len,
                       uint8_t *hdr_scratch, uint32_t hdr_cap, tllm_model *m);
size_t tllm_state_bytes_ex(const tllm_model *m, int logits);
void tllm_state_init_ex(const tllm_model *m, void *mem, tllm_state *s, int logits);
void tllm_state_reset(const tllm_model *m, tllm_state *s);
float *tllm_forward(const tllm_model *m, tllm_state *s, int token, int pos);
int tllm_forward_argmax(const tllm_model *m, tllm_state *s, int token, int pos);
int tllm_forward_sd(const tllm_model *m, tllm_state *s, int token, int pos);
size_t tllm_prefill_bytes(const tllm_model *m, int P);
int tllm_prefill_sd(const tllm_model *m, tllm_state *s, const int *tokens,
                    int P, int base_pos, void *scratch, int want_argmax);
int tllm_argmax(const float *v, int n);
float tllm_gumbel(float u);

#ifndef TLLM_HOST
void tllm_launch_core1(void);
#endif

static inline size_t tllm_state_bytes(const tllm_model *m) {
    return tllm_state_bytes_ex(m, 1);
}
static inline void tllm_state_init(const tllm_model *m, void *mem, tllm_state *s) {
    tllm_state_init_ex(m, mem, s, 1);
}

#endif