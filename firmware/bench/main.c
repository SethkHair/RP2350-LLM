#include <stdio.h>
#include <string.h>

#include "pico/stdlib.h"
#include "pico/stdio_usb.h"
#include "hardware/regs/addressmap.h"
#include "hardware/watchdog.h"
#include "hardware/clocks.h"

#define BUF_BYTES (64 * 1024)
#define FLASH_TEST_OFFSET 0x40000

static uint8_t src[BUF_BYTES] __attribute__((aligned(4)));
static uint8_t dst[BUF_BYTES] __attribute__((aligned(4)));

#if defined(PICO_PSRAM_SIZE_BYTES) && PICO_PSRAM_SIZE_BYTES > 0
#include "hardware/psram.h"
static uint8_t __uninitialized_psram("bench") psram_buf[BUF_BYTES];
#endif

static double mbps(size_t bytes, uint64_t us) {
    return bytes / (double)us;
}

static void bench_memcpy(const char *name, void *d, const void *s, size_t n, int reps) {
    watchdog_update();
    uint64_t t0 = time_us_64();
    for (int i = 0; i < reps; i++) memcpy(d, s, n);
    uint64_t dt = time_us_64() - t0;
    printf("%-28s %8.2f MB/s\n", name, mbps(n * reps, dt));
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

int main(void) {
    stdio_init_all();
    watchdog_enable(8000, 1);
    while (!stdio_usb_connected()) { watchdog_update(); sleep_ms(100); }
    sleep_ms(500);

    for (size_t i = 0; i < BUF_BYTES; i++) {
        src[i] = (uint8_t)(i * 7);
        dst[i] = 0;
    }

    printf("clock: %u MHz\n", clock_get_hz(clk_sys) / 1000000);
    bench_memcpy("SRAM -> SRAM", dst, src, BUF_BYTES, 64);
    bench_memcpy("flash XIP -> SRAM", dst,
                 (const void *)(XIP_BASE + FLASH_TEST_OFFSET), BUF_BYTES, 64);
#if defined(PICO_PSRAM_SIZE_BYTES) && PICO_PSRAM_SIZE_BYTES > 0
    if (psram_is_available() && psram_check_address(psram_buf)) {
        printf("PSRAM detected: %u KB\n", (unsigned)(psram_get_size() / 1024));
        bench_memcpy("SRAM -> PSRAM", psram_buf, src, BUF_BYTES, 64);
        bench_memcpy("PSRAM -> SRAM", dst, psram_buf, BUF_BYTES, 64);
    } else {
        printf("PSRAM: none detected\n");
    }
#else
    printf("PSRAM: not configured\n");
#endif

    const int n = 1024;
    int32_t sink = 0;
    uint64_t t0 = time_us_64();
    int reps = 20000;
    for (int i = 0; i < reps; i++)
        sink += dot_i8((const int8_t *)src, (const int8_t *)src + n, n);
    uint64_t dt = time_us_64() - t0;
    printf("int8 dot: %8.2f MMAC/s (sink %d)\n",
           (double)n * reps / dt, (int)sink);

    while (true) { watchdog_update(); sleep_ms(1000); }
}