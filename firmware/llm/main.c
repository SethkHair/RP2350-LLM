#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "pico/stdlib.h"
#include "pico/stdio_usb.h"
#include "hardware/regs/addressmap.h"
#include "hardware/watchdog.h"
#include "hardware/spi.h"
#include "hardware/gpio.h"
#include "hardware/clocks.h"
#include "hardware/vreg.h"
#include "ff.h"
#include "sd_card.h"
#if defined(PICO_PSRAM_SIZE_BYTES) && PICO_PSRAM_SIZE_BYTES > 0
#include "hardware/psram.h"
#endif

#include "core.h"

#ifndef MODEL_OFFSET
#define MODEL_OFFSET 0x40000
#endif
#ifndef MAX_CTX
#define MAX_CTX 512
#endif

#if defined(PICO_PSRAM_SIZE_BYTES) && PICO_PSRAM_SIZE_BYTES > 0
static uint8_t __uninitialized_psram("tllm_state") state_arena[6 * 1024 * 1024];
#endif

static const uint8_t *tok_base;
static uint32_t tok_size;
static int vocab_n;
static uint32_t tok_sd_off;
static int tok_sd_mode;

static int sd_read_at(uint32_t off, void *buf, uint32_t len);

typedef struct {
    uint32_t cur;
    uint32_t start;
    uint32_t len;
    uint8_t buf[4096];
} tokstream;

static void ts_seek(tokstream *ts, uint32_t abs_pos) {
    ts->cur = abs_pos;
    ts->start = abs_pos;
    ts->len = 0;
}

static uint32_t sd_file_size_g;

static int ts_fill(tokstream *ts) {
    uint32_t want = sizeof(ts->buf);
    if (ts->cur < sd_file_size_g && sd_file_size_g - ts->cur < want)
        want = sd_file_size_g - ts->cur;
    if (want == 0 || sd_read_at(ts->cur, ts->buf, want) != 0) return -1;
    ts->start = ts->cur;
    ts->len = want;
    return 0;
}

static int ts_read(tokstream *ts, uint8_t *out, uint32_t n) {
    while (n > 0) {
        uint32_t idx = ts->cur - ts->start;
        if (idx >= ts->len) {
            if (ts_fill(ts) != 0) return -1;
            idx = 0;
        }
        uint32_t avail = ts->len - idx;
        uint32_t take = n < avail ? n : avail;
        memcpy(out, ts->buf + idx, take);
        ts->cur += take;
        out += take;
        n -= take;
    }
    return 0;
}

static int ts_skip(tokstream *ts, uint32_t n) {
    ts->cur += n;
    if (ts->cur - ts->start >= ts->len) {
        ts->start = ts->cur;
        ts->len = 0;
    }
    return 0;
}

static int piece_read_sd(int id, char *buf, int *len) {
    tokstream ts;
    ts_seek(&ts, tok_sd_off + 4);
    for (int i = 0; i <= id; i++) {
        uint8_t hdr[8];
        if (ts_read(&ts, hdr, 8) != 0) return -1;
        int n;
        memcpy(&n, hdr + 4, 4);
        if (n < 0 || n > 255) return -1;
        if (i == id) {
            if (ts_read(&ts, (uint8_t *)buf, (uint32_t)n) != 0) return -1;
            *len = n;
            return 0;
        }
        ts_skip(&ts, (uint32_t)n);
    }
    return -1;
}

static const char *piece_at(int id, int *len) {
    const uint8_t *p = tok_base + 4;
    const uint8_t *end = tok_base + tok_size;
    for (int i = 0; i <= id; i++) {
        if (p + 8 > end) return NULL;
        int n;
        memcpy(&n, p + 4, 4);
        p += 8;
        if (n < 0 || p + n > end) return NULL;
        if (i == id) { *len = n; return (const char *)p; }
        p += n;
    }
    return NULL;
}

static int load_tokenizer(const uint8_t *p, uint32_t len, int expected) {
    tok_base = p;
    tok_size = len;
    int n;
    if (!piece_at(expected - 1, &n)) return -1;
    vocab_n = expected;
    return 0;
}

static void print_piece(int id, int skip_space) {
    if (id == 1) return;
    if (tok_sd_mode) {
        char buf[256];
        int n;
        if (piece_read_sd(id, buf, &n) != 0) return;
        const char *s = buf;
        if (skip_space && n > 0 && s[0] == ' ') { s++; n--; }
        printf("%.*s", n, s);
        return;
    }
    int n;
    const char *s = piece_at(id, &n);
    if (!s) return;
    if (skip_space && n > 0 && s[0] == ' ') { s++; n--; }
    printf("%.*s", n, s);
}

static int tokenize_sd(const char *text, int *out, int max) {
    int n = 0;
    const char *p = text;
    char buf[256];
    tokstream ts;
    while (*p && n < max) {
        int best = -1, best_len = 0;
        ts_seek(&ts, tok_sd_off + 4);
        for (int i = 0; i < vocab_n; i++) {
            uint8_t hdr[8];
            if (ts_read(&ts, hdr, 8) != 0) break;
            int l;
            memcpy(&l, hdr + 4, 4);
            if (l < 0 || l > 255) break;
            if (l > best_len && l > 0) {
                if (ts_read(&ts, (uint8_t *)buf, (uint32_t)l) == 0 &&
                    strncmp(buf, p, l) == 0) {
                    best = i;
                    best_len = l;
                } else {
                    ts_skip(&ts, 0);
                }
            } else {
                ts_skip(&ts, (uint32_t)l);
            }
            watchdog_update();
        }
        if (best < 0) { p++; continue; }
        out[n++] = best;
        p += best_len;
    }
    return n;
}

static int tokenize(const char *text, int *out, int max) {
    if (tok_sd_mode) return tokenize_sd(text, out, max);
    int n = 0;
    const char *p = text;
    while (*p && n < max) {
        int best = -1, best_len = 0;
        const uint8_t *q = tok_base + 4;
        const uint8_t *end = tok_base + tok_size;
        for (int i = 0; i < vocab_n; i++) {
            int l;
            memcpy(&l, q + 4, 4);
            q += 8;
            if (l > best_len && strncmp((const char *)q, p, l) == 0) {
                best = i;
                best_len = l;
            }
            q += l;
            if (q > end) break;
        }
        if (best < 0) { p++; continue; }
        out[n++] = best;
        p += best_len;
    }
    return n;
}

static void led_toggle(void) {
#ifdef PICO_DEFAULT_LED_PIN
    static bool on;
    on = !on;
    gpio_put(PICO_DEFAULT_LED_PIN, on);
#endif
}

static void generate(tllm_model *m, tllm_state *s, const char *prompt,
                     int steps, int id_mode) {
    static int tokens[MAX_CTX + 1];
    int nt = 0;
    tokens[nt++] = 1;
    int cap = m->cfg.seq_len < MAX_CTX ? m->cfg.seq_len : MAX_CTX;
    if (prompt && *prompt)
        nt += tokenize(prompt, tokens + nt, cap - nt);
    if (steps > m->cfg.seq_len - nt) steps = m->cfg.seq_len - nt;

    tllm_state_reset(m, s);
    uint64_t t0 = time_us_64();
    int token = tokens[0];
    int generated = 0;
    if (id_mode) printf("%d", token);

    if (m->read && nt > 1) {
        /* batched prefill: weights stream once per batch of prompt tokens */
        void *scratch = NULL;
        int pmax = 0;
        for (int P = 8; P >= 2; P -= 2) {
            scratch = malloc(tllm_prefill_bytes(m, P));
            if (scratch) { pmax = P; break; }
        }
        if (scratch) {
            int done = 0;
            int next = -1;
            while (done < nt) {
                int P = nt - done;
                if (P > pmax) P = pmax;
                int last = (done + P == nt);
                next = tllm_prefill_sd(m, s, tokens + done, P, done,
                                       scratch, last);
                if (next < 0) {
                    printf("\n[sd prefill error]\n");
                    free(scratch);
                    return;
                }
                done += P;
                watchdog_update();
            }
            free(scratch);
            for (int i = 1; i < nt; i++) {
                if (id_mode) printf(",%d", tokens[i]);
            }
            token = next;
            if (id_mode) printf(",%d", token);
            else print_piece(token, nt == 1);
            generated++;
            for (int pos = nt; pos < nt - 1 + steps; pos++) {
                int nx = tllm_forward_sd(m, s, token, pos);
                if (nx < 0) {
                    printf("\n[sd read error at pos %d]\n", pos);
                    return;
                }
                watchdog_update();
                led_toggle();
                token = nx;
                if (id_mode) printf(",%d", token);
                else print_piece(token, 0);
                generated++;
            }
            uint64_t dt2 = time_us_64() - t0;
            if (id_mode) printf("\n");
            else printf("\n[%d tokens, %.2f tok/s]\n", generated,
                        generated * 1e6 / (double)dt2);
            return;
        }
    }

    for (int pos = 0; pos < nt - 1 + steps; pos++) {
        int next;
        if (m->read) {
            next = tllm_forward_sd(m, s, token, pos);
            if (next < 0) {
                printf("\n[sd read error at pos %d]\n", pos);
                return;
            }
        } else {
            next = tllm_forward_argmax(m, s, token, pos);
        }
        watchdog_update();
        led_toggle();
        if (pos < nt - 1) {
            token = tokens[pos + 1];
            if (id_mode) printf(",%d", token);
        } else {
            token = next;
            if (id_mode) printf(",%d", token);
            else print_piece(token, pos == nt - 1 && nt == 1);
            generated++;
        }
    }
    uint64_t dt = time_us_64() - t0;
    if (id_mode) printf("\n");
    else printf("\n[%d tokens, %.2f tok/s]\n", generated,
                generated * 1e6 / (double)dt);
}

static void *place_state(tllm_model *m, const char **where) {
    int cap = m->cfg.seq_len < MAX_CTX ? m->cfg.seq_len : MAX_CTX;
    m->cfg.seq_len = cap;
    size_t bytes = tllm_state_bytes_ex(m, 0);
    extern char __StackLimit;
    size_t budget = (size_t)&__StackLimit -
                    (size_t)__builtin_frame_address(0);
    if (budget > 480 * 1024) budget = 480 * 1024;
    if (budget > 128 * 1024) budget -= 128 * 1024;
    /* prefill scratch is malloc'd opportunistically in generate();
       no ctx reserve — batch size adapts to free heap instead. */
#if defined(PICO_PSRAM_SIZE_BYTES) && PICO_PSRAM_SIZE_BYTES > 0
    if (psram_is_available() && bytes <= sizeof(state_arena) &&
        psram_check_address(state_arena + bytes - 1)) {
        *where = "PSRAM";
        return state_arena;
    }
#endif
    if (bytes > budget) {
        for (int ctx = cap - 16; ctx >= 8; ctx -= 16) {
            m->cfg.seq_len = ctx;
            bytes = tllm_state_bytes_ex(m, 0);
            if (bytes <= budget) break;
        }
        if (bytes > budget) {
            m->cfg.seq_len = 8;
            bytes = tllm_state_bytes_ex(m, 0);
        }
    }
    void *mem = malloc(bytes);
    if (!mem) return NULL;
    *where = "SRAM";
    return mem;
}

static FATFS fatfs;
static FIL fil;
static int sd_model_ok;
static uint8_t sd_hdr_scratch[44 + 34 * 4];

static uint32_t sd_bytes_total;
static uint32_t sd_reads_total;

static int sd_read_at(uint32_t off, void *buf, uint32_t len) {
    sd_reads_total++;
    watchdog_update();
    if (f_tell(&fil) != off) {
        if (f_lseek(&fil, off) != FR_OK) return -1;
    }
    UINT got = 0;
    if (f_read(&fil, buf, len, &got) != FR_OK || got != len) return -1;
    sd_bytes_total += len;
    return 0;
}

static int sd_file_read(void *ctx, uint32_t off, void *buf, uint32_t len) {
    (void)ctx;
    return sd_read_at(off, buf, len);
}

static int sd_mount_bench(void) {
    if (!sd_init_driver()) {
        printf("sd: driver init failed\n");
        return -1;
    }
    printf("sd: driver initialized\n");
    FRESULT fr = f_mount(&fatfs, "0:", 1);
    if (fr != FR_OK) {
        printf("sd: mount failed fr=%d\n", (int)fr);
        return -1;
    }
    printf("sd: mounted\n");
    fr = f_open(&fil, "MODEL.TLLM", FA_READ);
    if (fr != FR_OK) {
        printf("sd: open MODEL.TLLM failed fr=%d\n", (int)fr);
        return -1;
    }
    printf("sd: MODEL.TLLM size=%u\n", (unsigned)f_size(&fil));
    sd_file_size_g = f_size(&fil);
    sd_model_ok = 1;
    return 0;
}

static void halt(const char *msg) {
    printf("%s\n", msg);
    while (true) { watchdog_update(); sleep_ms(1000); }
}

static int try_overclock(uint32_t khz) {
    vreg_set_voltage(VREG_VOLTAGE_1_15);
    sleep_ms(10);
    if (!set_sys_clock_khz(khz, true)) return -1;
    /* self-test: flash reads + SRAM pattern must survive at new clock */
    const uint8_t *flash = (const uint8_t *)(XIP_BASE + MODEL_OFFSET);
    uint32_t sum = 0;
    for (int i = 0; i < 8192; i++) sum += flash[i * 37];
    static uint8_t sram_test[4096];
    for (int i = 0; i < 4096; i++) sram_test[i] = (uint8_t)(i * 31 + 7);
    for (int i = 0; i < 4096; i++)
        if (sram_test[i] != (uint8_t)(i * 31 + 7)) return -1;
    if (sum == 0) return -1;
    return 0;
}

int main(void) {
    stdio_init_all();
    watchdog_enable(8000, 1);
    while (!stdio_usb_connected()) { watchdog_update(); sleep_ms(100); }
    sleep_ms(500);

    uint32_t target_khz = 300000;
    if (try_overclock(target_khz) != 0) {
        printf("overclock to %u MHz failed, retrying 200 MHz\r\n",
               (unsigned)(target_khz / 1000));
        target_khz = 200000;
        if (try_overclock(target_khz) != 0) {
            vreg_set_voltage(VREG_VOLTAGE_1_10);
            set_sys_clock_khz(150000, true);
            target_khz = 150000;
            printf("running at stock 150 MHz\r\n");
        } else {
            printf("running at %u MHz\r\n", (unsigned)(target_khz / 1000));
        }
    } else {
        printf("running at %u MHz\r\n", (unsigned)(target_khz / 1000));
    }
    printf("pre-launch\r\n");
#ifdef PICO_DEFAULT_LED_PIN
    gpio_init(PICO_DEFAULT_LED_PIN);
    gpio_set_dir(PICO_DEFAULT_LED_PIN, GPIO_OUT);
#endif

    size_t psram_bytes = 0;
#if defined(PICO_PSRAM_SIZE_BYTES) && PICO_PSRAM_SIZE_BYTES > 0
    if (psram_is_available()) psram_bytes = psram_get_size();
#endif
    printf("tllm: flash=%uKB psram=%uKB\n",
           (unsigned)(PICO_FLASH_SIZE_BYTES / 1024),
           (unsigned)(psram_bytes / 1024));
    sd_mount_bench();

    tllm_model m;
    int use_sd = 0;
    if (sd_model_ok &&
        tllm_model_open_sd(sd_file_read, NULL, f_size(&fil), sd_hdr_scratch,
                           sizeof(sd_hdr_scratch), &m) == 0) {
        tok_sd_off = m.offsets[m.cfg.n_layers + 2];
        tok_sd_mode = 1;
        vocab_n = m.cfg.vocab_size;
        use_sd = 1;
        printf("tllm: streaming MODEL.TLLM from SD (tok @ %u)\n", (unsigned)tok_sd_off);
    }
    if (!use_sd) {
        tok_sd_mode = 0;
        const void *image = (const void *)(XIP_BASE + MODEL_OFFSET);
        size_t flash_left = PICO_FLASH_SIZE_BYTES - MODEL_OFFSET;
        if (tllm_model_open(image, flash_left, &m) != 0)
            halt("no model at flash offset " "0x40000");
        if (!m.tok || load_tokenizer(m.tok, m.tok_len, m.cfg.vocab_size) != 0)
            halt("model has no tokenizer");
        printf("tllm: using flash model\n");
    }

    const char *where = "?";
    void *mem = place_state(&m, &where);
    if (!mem) halt("state alloc failed");
    tllm_state s;
    tllm_state_init_ex(&m, mem, &s, 0);

    printf("tllm: dim=%d layers=%d vocab=%d int8=%d ctx=%d state=%uB (%s)\n",
           m.cfg.dim, m.cfg.n_layers, m.cfg.vocab_size, m.int8,
           m.cfg.seq_len, (unsigned)tllm_state_bytes_ex(&m, 0), where);
    tllm_launch_core1();
    printf("core1 online\r\n");

    char line[256];
    while (true) {
        watchdog_update();
        printf("> ");
        int n = 0;
        while (n < (int)sizeof(line) - 1) {
            watchdog_update();
            int c = getchar_timeout_us(100000);
            if (c == PICO_ERROR_TIMEOUT) continue;
            if (c == '\r' || c == '\n') break;
            line[n++] = (char)c;
        }
        line[n] = 0;
        if (line[0] == '~') {
            s.sample_temp = (float)atof(line + 1);
            printf("[temperature %.2f%s]\r\n", (double)s.sample_temp,
                   s.sample_temp > 0 ? "" : " (greedy)");
        } else if (line[0] == '!') {
            int steps = atoi(line + 1);
            generate(&m, &s, NULL, steps > 0 ? steps : 96, 1);
        } else {
            generate(&m, &s, line, 256, 0);
        }
    }
}