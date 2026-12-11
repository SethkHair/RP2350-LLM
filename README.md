# RP2350-LLM

Tiny Llama-architecture LLMs running fully on-device on a **Solder Party
RP2350 Stamp XL** (Carrier XL dev board + microSD). Models stream from
flash — or from the SD card for ones too big to fit — through a tiered
memory hierarchy: SRAM → flash XIP → SD.

Every number below was measured on real hardware and verified
**token-identical** against a host numpy reference (36 test variants:
fp32/int8/Q4 × plain/streaming-argmax/SD/batched-prefill × 3 models).

## Results @ 300 MHz overclock

| Model | Quant | Where | Speed | Context |
|---|---|---|---|---|
| stories260K (0.26M) | int8 | flash | **47 tok/s** | 512 |
| stories260K (0.26M) | Q4 | flash | **48 tok/s** | 512 |
| stories15M | Q4 | flash | 1.3 tok/s | 96 |
| stories15M | Q4 | SD card | 7.5 s/token | 80 |
| stories42M | Q4 | SD card | ~16 s/token | 32 |

42M in Q4 is 24MB — larger than the 16MB flash. It streams from microSD
in sequential 16-row chunks (data + per-row scales interleaved), so model
size is bounded by the card, not the chip. Prompt prefill is batched:
weights stream once per ≤8-token batch instead of once per token.

## Hardware

- **Solder Party RP2350 Stamp XL** on **RP2xxx Stamp Carrier XL**
  (RP2350B @ 150 MHz stock, 16MB flash, 520KB SRAM; PSRAM footprint
  unpopulated on this unit — firmware auto-detects)
- microSD in the Carrier slot (SPI1: SCK=GP10, MISO=GP8, MOSI=GP11, CS=GP9)
- USB serial console (115200)

## Quickstart

Prereqs: cmake, official ARM GNU toolchain 14.2 (the Homebrew
`arm-none-eabi-gcc` formula ships without newlib and cannot link
firmware), pico-sdk ≥ 2.2, Python venv with numpy + pyserial.

```sh
# toolchain (once)
mkdir -p ~/toolchains && cd ~/toolchains
curl -LO "https://developer.arm.com/-/media/Files/downloads/gnu/14.2.rel1-darwin-arm64-arm-none-eabi.tar.xz"
tar xf arm-gnu-toolchain-14.2.rel1-darwin-arm64-arm-none-eabi.tar.xz
export PATH=~/toolchains/arm-gnu-toolchain-14.2.rel1-darwin-arm64-arm-none-eabi/bin:$PATH
git clone --depth 1 https://github.com/raspberrypi/pico-sdk ~/pico-sdk
cd <repo>
python3 -m venv .venv && .venv/bin/pip install numpy pyserial

# firmware
export PICO_SDK_PATH=~/pico-sdk
cmake -S firmware -B build/firmware -DPICO_BOARD=stamp_xl_tllm \
  -DPICO_BOARD_HEADER_DIRS="$PWD/firmware/boards" -DCMAKE_BUILD_TYPE=Release
cmake --build build/firmware -j8

# model: download + quantize (int8 or Q4) + pack a flash UF2
.venv/bin/python scripts/get_model.py stories15M          # int8
.venv/bin/python host/pack.py models/stories15M.bin models/stories15M_q4.tllm \
  --tokenizer models/tokenizer.bin --q4
.venv/bin/python scripts/make_uf2.py models/stories15M_q4.tllm models/stories15M_q4.uf2

# flash (auto-reboots via 1200-baud touch; fallback: hold BOOTSEL, tap RESET)
.venv/bin/python scripts/flash.py models/stories15M_q4.uf2 build/firmware/llm/tllm.uf2

# talk to it
screen /dev/cu.usbmodem1101 115200     # type a prompt at ">" and press Enter
```

For models bigger than flash, copy the packed image to the SD card root
as `MODEL.TLLM` — the firmware prefers it over flash when present:

```sh
.venv/bin/python host/pack.py models/stories42M.bin build/tests/sd42_q4.tllm \
  --tokenizer models/tokenizer.bin --q4
cp build/tests/sd42_q4.tllm /Volumes/"NO NAME"/MODEL.TLLM
```

## Serial REPL

| Input | Effect |
|---|---|
| `once upon a time` + Enter | generate a continuation |
| `!64` | generate 64 tokens, print raw token IDs (debug) |
| `~0.8` | set sampling temperature (Gumbel-max) |
| `~0` | back to greedy |

## Tests (no hardware needed)

```sh
.venv/bin/python tests/run_tests.py models/stories260K.bin 96
.venv/bin/python tests/run_tests.py models/stories15M.bin 64
```

Compiles the firmware C core natively and requires greedy token sequences
to match the numpy reference exactly (fp32/int8/Q4 × logits/streaming
argmax/SD-streamed/batched-prefill). Both sides use sequential float32
accumulation and `-ffp-contract=off` so quantization rounding decisions
are identical.

## Layout

```
host/       checkpoint loader, quantizers (int8 + Q4_0), packer, numpy reference
firmware/
  llm/      pico-sdk runtime: core.c/h (portable, host-tested), main.c (REPL, OC, SD)
  bench/    bandwidth + int8 throughput benchmarks
  boards/   Stamp XL board overlay (PSRAM auto-detect on GP47)
  third_party/FatFs_SPI/   vendored carlk3 SD/FatFs driver (DMA SPI)
scripts/    get_model.py, make_uf2.py, flash.py, serial_cap.py
tests/      C-vs-numpy token equivalence harness
docs/       PERF.md (measured engineering log), MEMORY.md (tier budget),
            sdio-wiring.html / sdio-bodge-annotated.html (SDIO feasibility)
```

## Design notes

- **Memory tiers:** SRAM (activations/KV) → PSRAM if fitted (auto-detected,
  graceful fallback) → flash XIP (≤15M int8 / ≤42M Q4... flash is 16MB) →
  SD card (unbounded). Decode is bandwidth-bound: tok/s ≈ tier
  bandwidth ÷ model bytes.
- **Chunked streaming layout:** int8/Q4 matrices are stored as 16-row
  chunks with scales interleaved, so an SD forward pass is one sequential
  read — backward FatFs seeks (≈0.5s each on fragmented cards) are
  eliminated from the hot path.
- **Kernels:** int8 via Cortex-M33 `SMLAD` (2 MACs/instr); Q4 via
  SMLAD-packed nibbles at equal speed; streaming classifier argmax
  (no 128KB logits buffer); integer KV cache with per-token scales.
- **300 MHz overclock** @1.15V with flash/SRAM self-test and automatic
  fallback to 200/150 MHz.
- **Dual-core** row-split matmul dispatch exists but measured *slower*
  at these model sizes (shared XIP cache contention) — kept behind a
  ≥256K-MAC threshold. See `docs/PERF.md`.

## Prior art

[llama2.c](https://github.com/karpathy/llama2.c) (inference loop +
tinyllamas checkpoints) · [pico-ai](https://github.com/kiliczsh/pico-ai)
(RP2040 int8 runtime) · [pico-faces](https://github.com/cpldcpu/pico-faces)
(RP2350 DMA streaming + QAT lessons) · [pico-llm](https://github.com/mattdeeds/pico-llm)
(streaming to 4B params via SDIO) · [FatFs_SPI](https://github.com/carlk3/no-OS-FatFs-SD-SPI-RPi-Pico)
(SD driver) · [TinyStories](https://arxiv.org/abs/2305.07763)
