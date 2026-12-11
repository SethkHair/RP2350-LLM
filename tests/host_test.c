#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TLLM_HOST 1
#include "core.h"

static int file_read(void *ctx, uint32_t off, void *buf, uint32_t len) {
    FILE *f = (FILE *)ctx;
    if (fseek(f, (long)off, SEEK_SET) != 0) return -1;
    return fread(buf, 1, len, f) == len ? 0 : -1;
}

static uint8_t hdr_scratch[44 + 34 * 4];

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: host_test image steps prompt_csv\n");
        return 2;
    }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror("open"); return 2; }
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *img = malloc(len);
    if (fread(img, 1, len, f) != (size_t)len) return 2;
    int pre_mode = argc > 4 && strcmp(argv[4], "pre") == 0;
    int sd_mode = argc > 4 && (strcmp(argv[4], "sd") == 0 || pre_mode);
    if (!sd_mode) fclose(f);

    tllm_model m;
    if (sd_mode) {
        if (tllm_model_open_sd(file_read, f, (uint32_t)len, hdr_scratch,
                               sizeof(hdr_scratch), &m) != 0) {
            fprintf(stderr, "bad sd image\n");
            return 2;
        }
    } else if (tllm_model_open(img, len, &m) != 0) {
        fprintf(stderr, "bad image\n");
        return 2;
    }
    int argmax_mode = (argc > 4 && strcmp(argv[4], "argmax") == 0) || sd_mode;
    tllm_state s;
    void *mem = malloc(tllm_state_bytes_ex(&m, !argmax_mode));
    tllm_state_init_ex(&m, mem, &s, !argmax_mode);

    int steps = atoi(argv[2]);
    int prompt[4096], np = 0;
    char *p = argv[3];
    while (*p && np < 4096) {
        prompt[np++] = (int)strtol(p, &p, 10);
        if (*p == ',') p++;
    }
    if (np == 0) prompt[np++] = 1;

    int token = prompt[0];
    printf("%d", token);
    if (pre_mode && np > 1) {
        void *scratch = malloc(tllm_prefill_bytes(&m, 4));
        int done = 0, next = -1;
        while (done < np) {
            int P = np - done;
            if (P > 4) P = 4;
            int last = (done + P == np);
            next = tllm_prefill_sd(&m, &s, prompt + done, P, done, scratch, last);
            if (next < 0) { fprintf(stderr, "prefill failed\n"); return 3; }
            done += P;
        }
        free(scratch);
        for (int i = 1; i < np; i++) printf(",%d", prompt[i]);
        token = next;
        printf(",%d", token);
        for (int pos = np; pos < np - 1 + steps; pos++) {
            token = tllm_forward_sd(&m, &s, token, pos);
            printf(",%d", token);
        }
        printf("\n");
        free(mem);
        free(img);
        return 0;
    }
    int total = np - 1 + steps;
    for (int pos = 0; pos < total; pos++) {
        int next;
        if (sd_mode) {
            next = tllm_forward_sd(&m, &s, token, pos);
        } else if (argmax_mode) {
            next = tllm_forward_argmax(&m, &s, token, pos);
        } else {
            float *logits = tllm_forward(&m, &s, token, pos);
            next = tllm_argmax(logits, m.cfg.vocab_size);
        }
        if (pos < np - 1) {
            token = prompt[pos + 1];
            printf(",%d", token);
        } else {
            token = next;
            printf(",%d", token);
        }
    }
    printf("\n");
    free(mem);
    free(img);
    return 0;
}