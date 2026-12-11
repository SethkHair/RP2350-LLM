add_executable(bench
    main.c
)

target_link_libraries(bench
    pico_stdlib
    hardware_clocks
    hardware_watchdog
    hardware_psram
)

target_compile_options(bench PRIVATE -ffp-contract=off)

pico_enable_stdio_usb(bench 1)
pico_enable_stdio_uart(bench 0)

pico_add_extra_outputs(bench)