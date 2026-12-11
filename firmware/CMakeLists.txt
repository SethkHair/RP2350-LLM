cmake_minimum_required(VERSION 3.16)

include(pico_sdk_import.cmake)

add_compile_definitions(PICO_MALLOC_PANIC=0)

project(tllm C CXX ASM)
set(CMAKE_C_STANDARD 11)

pico_sdk_init()

if(NOT DEFINED MODEL_OFFSET)
    set(MODEL_OFFSET 0x40000)
endif()
if(NOT DEFINED MAX_CTX)
    set(MAX_CTX 512)
endif()

add_subdirectory(third_party/FatFs_SPI)
add_subdirectory(llm)
add_subdirectory(bench)