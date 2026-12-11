add_executable(tllm
    main.c
    core.c
    ../hw_config.c
    ../fattime_stub.c
)

target_include_directories(tllm PRIVATE .)

target_compile_options(tllm PRIVATE -ffp-contract=off)

target_compile_definitions(tllm PRIVATE
    MODEL_OFFSET=${MODEL_OFFSET}
    MAX_CTX=${MAX_CTX}
    PICO_MALLOC_PANIC=0
)

target_link_libraries(tllm
    pico_stdlib
    hardware_watchdog
    hardware_psram
    hardware_spi
    hardware_gpio
    hardware_clocks
    hardware_vreg
    pico_multicore
    FatFs_SPI
)

pico_enable_stdio_usb(tllm 1)
pico_enable_stdio_uart(tllm 0)

pico_add_extra_outputs(tllm)