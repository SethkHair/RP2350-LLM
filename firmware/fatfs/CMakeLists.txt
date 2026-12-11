add_library(tllm_fatfs STATIC
    ff.c
    ffunicode.c
    diskio.c
)

target_include_directories(tllm_fatfs PUBLIC .)

target_link_libraries(tllm_fatfs PUBLIC
    pico_stdlib
    hardware_spi
    hardware_gpio
)