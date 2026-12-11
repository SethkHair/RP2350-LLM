#include "ff.h"
#include "diskio.h"
#include "pico/stdlib.h"
#include "hardware/spi.h"
#include "hardware/gpio.h"
#include "hardware/watchdog.h"
#include <string.h>
#include <stdio.h>

#define SD_SCK 10
#define SD_MISO 8
#define SD_MOSI 11
#define SD_CS 9

static spi_inst_t *sd_spi;
static int sd_ready;

static void sd_select(void) { gpio_put(SD_CS, 0); }
static void sd_deselect(void) { gpio_put(SD_CS, 1); }

static uint8_t sd_cmd(uint8_t cmd, uint32_t arg) {
    uint8_t frame[6];
    frame[0] = 0x40 | cmd;
    frame[1] = (uint8_t)(arg >> 24);
    frame[2] = (uint8_t)(arg >> 16);
    frame[3] = (uint8_t)(arg >> 8);
    frame[4] = (uint8_t)arg;
    frame[5] = (cmd == 8) ? 0x87 : 0x95;
    sd_select();
    uint8_t rx6[6];
    spi_write_read_blocking(sd_spi, frame, rx6, 6);
    if (cmd == 17) printf("    frame rx: %02x %02x %02x %02x %02x %02x\r\n",
                          rx6[0], rx6[1], rx6[2], rx6[3], rx6[4], rx6[5]);
    uint8_t resp = 0xFF;
    for (int i = 0; i < 64; i++) {
        spi_read_blocking(sd_spi, 0xFF, &resp, 1);
        if (cmd == 17) printf("    poll%d=0x%02x\r\n", i, resp);
        if (resp != 0xFF) break;
    }
    if (cmd == 8 || cmd == 58) {
        uint8_t tail[4];
        spi_read_blocking(sd_spi, 0xFF, tail, 4);
    }
    sd_deselect();
    uint8_t d = 0xFF;
    spi_write_read_blocking(sd_spi, &d, &d, 1);
    return resp;
}

static int sd_wait_ready(void) {
    uint8_t b = 0xFF;
    for (int i = 0; i < 200000; i++) {
        spi_read_blocking(sd_spi, 0xFF, &b, 1);
        if (b == 0xFF) return 0;
        if ((i & 0x3FF) == 0) watchdog_update();
    }
    return -1;
}

static int sd_poll_token(uint8_t *tok) {
    uint8_t b = 0xFF;
    for (int i = 0; i < 200000; i++) {
        spi_read_blocking(sd_spi, 0xFF, &b, 1);
        if (b != 0xFF) {
            *tok = b;
            printf("  poll got 0x%02x after %d bytes\r\n", b, i);
            return 0;
        }
        if ((i & 0x3FF) == 0) watchdog_update();
    }
    printf("  poll timeout after 200000 bytes\r\n");
    return -1;
}

static int sd_read_token(uint8_t *buf, int len) {
    uint8_t token;
    if (sd_poll_token(&token) != 0) { printf("  token timeout\r\n"); return -1; }
    if (token != 0xFE) { printf("  bad token=0x%02x\r\n", token); return -2; }
    spi_read_blocking(sd_spi, 0xFF, buf, len);
    uint8_t crc[4];
    spi_read_blocking(sd_spi, 0xFF, crc, 4);
    sd_deselect();
    return 0;
}

static int sd_write_byte_token(uint8_t token, const uint8_t *buf, int len) {
    if (sd_wait_ready() != 0) return -1;
    uint8_t t = token;
    spi_write_blocking(sd_spi, &t, 1);
    spi_write_blocking(sd_spi, buf, len);
    uint8_t crc[2] = {0xFF, 0xFF};
    spi_write_blocking(sd_spi, crc, 2);
    uint8_t resp = 0xFF;
    for (int i = 0; i < 16; i++) {
        spi_read_blocking(sd_spi, 0xFF, &resp, 1);
        if (resp != 0xFF) break;
    }
    if ((resp & 0x1F) != 0x05) return -2;
    return sd_wait_ready();
}

DRESULT disk_read(BYTE pdrv, BYTE *buff, LBA_t sector, UINT count) {
    (void)pdrv;
    if (!sd_ready) return RES_NOTRDY;
    printf("disk_read sector=%u count=%u baud=%u\r\n", (unsigned)sector,
           (unsigned)count, (unsigned)spi_get_baudrate(sd_spi));
    while (count > 0) {
        UINT chunk = count > 8 ? 8 : count;
        uint8_t resp = sd_cmd(17, sector);
        if (resp != 0x00) {
            printf("  CMD17 resp=0x%02x sectors_left=%u\r\n", resp, (unsigned)count);
            return RES_ERROR;
        }
        for (UINT i = 0; i < chunk; i++) {
            int trc = sd_read_token(buff, 512);
            if (trc != 0) {
                printf("  read_token rc=%d\n", trc);
                return RES_ERROR;
            }
            buff += 512;
        }
        sector += chunk;
        count -= chunk;
    }
    return RES_OK;
}

DRESULT disk_write(BYTE pdrv, const BYTE *buff, LBA_t sector, UINT count) {
    (void)pdrv;
    if (!sd_ready) return RES_NOTRDY;
    while (count > 0) {
        UINT chunk = count > 8 ? 8 : count;
        BYTE *p = (BYTE *)buff;
        uint8_t resp = sd_cmd(25, sector);
        if (resp != 0x00) return RES_ERROR;
        for (UINT i = 0; i < chunk; i++) {
            if (sd_write_byte_token(0xFC, p, 512) != 0) {
                uint8_t stop = 0xFD;
                spi_write_blocking(sd_spi, &stop, 1);
                sd_deselect();
                return RES_ERROR;
            }
            p += 512;
        }
        sd_wait_ready();
        uint8_t stop = 0xFD;
        spi_write_blocking(sd_spi, &stop, 1);
        (void)sd_wait_ready();
        sd_deselect();
        sector += chunk;
        count -= chunk;
        buff += chunk * 512;
    }
    return RES_OK;
}

DRESULT disk_ioctl(BYTE pdrv, BYTE cmd, void *buff) {
    (void)pdrv;
    DWORD *ptr = (DWORD *)buff;
    switch (cmd) {
        case CTRL_SYNC:
            return RES_OK;
        case GET_SECTOR_COUNT:
            *ptr = 0;
            return RES_OK;
        case GET_SECTOR_SIZE:
            *ptr = 512;
            return RES_OK;
        case GET_BLOCK_SIZE:
            *ptr = 8;
            return RES_OK;
        default:
            return RES_PARERR;
    }
}

DSTATUS disk_status(BYTE pdrv) {
    (void)pdrv;
    return sd_ready ? 0 : STA_NOINIT;
}

DSTATUS disk_initialize(BYTE pdrv) {
    (void)pdrv;
    sd_spi = spi1;
    spi_init(sd_spi, 400 * 1000);
    spi_set_format(sd_spi, 8, SPI_CPOL_0, SPI_CPHA_0, SPI_MSB_FIRST);
    gpio_set_function(SD_SCK, GPIO_FUNC_SPI);
    gpio_set_function(SD_MISO, GPIO_FUNC_SPI);
    gpio_set_function(SD_MOSI, GPIO_FUNC_SPI);
    gpio_init(SD_CS);
    gpio_set_dir(SD_CS, GPIO_OUT);
    gpio_put(SD_CS, 1);

    uint8_t b = 0xFF;
    spi_read_blocking(sd_spi, 0xFF, &b, 1);
    for (int i = 0; i < 10; i++) {
        uint8_t d = 0xFF;
        spi_write_read_blocking(sd_spi, &d, &d, 1);
    }
    printf("disk_init: CMD0=0x%02x\r\n", sd_cmd(0, 0));
    printf("disk_init: CMD8=0x%02x\r\n", sd_cmd(8, 0x1AA));
    uint8_t last = 0xFF;
    for (int tries = 0; tries < 200; tries++) {
        uint8_t r55 = sd_cmd(55, 0);
        last = sd_cmd(41, 0x40000000);
        if (last == 0x00) break;
        if (tries < 3) printf("  try %d: CMD55=0x%02x ACMD41=0x%02x\r\n", tries, r55, last);
        watchdog_update();
    }
    printf("disk_init: ACMD41=0x%02x\r\n", last);
    printf("disk_init: CMD16=0x%02x\r\n", sd_cmd(16, 512));
    printf("disk_init: CMD58=0x%02x\r\n", sd_cmd(58, 0));
    sd_ready = 1;
    return 0;
}