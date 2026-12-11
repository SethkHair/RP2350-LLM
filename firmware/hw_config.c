#include "hw_config.h"
#include "sd_card.h"
#include "spi.h"

/* Carrier XL microSD: SPI1, SCK=GP10, MISO=GP8, MOSI=GP11, CS=GP9, DET=GP2 */
static spi_t spi1_cfg = {
    .hw_inst = spi1,
    .miso_gpio = 8,
    .mosi_gpio = 11,
    .sck_gpio = 10,
    .baud_rate = 25000000,
    .set_drive_strength = false,
    .mosi_gpio_drive_strength = GPIO_DRIVE_STRENGTH_12MA,
    .sck_gpio_drive_strength = GPIO_DRIVE_STRENGTH_12MA,
};

static sd_card_t sd_card = {
    .pcName = "0:",
    .spi = &spi1_cfg,
    .ss_gpio = 9,
    .use_card_detect = false,
    .card_detect_gpio = 2,
    .card_detected_true = 1,
    .set_drive_strength = false,
    .ss_gpio_drive_strength = GPIO_DRIVE_STRENGTH_12MA,
};

size_t spi_get_num(void) { return 1; }
spi_t *spi_get_by_num(size_t num) { return &spi1_cfg; }
size_t sd_get_num(void) { return 1; }
sd_card_t *sd_get_by_num(size_t num) { return &sd_card; }
sd_card_t *tllm_sd_card(void) { return &sd_card; }
