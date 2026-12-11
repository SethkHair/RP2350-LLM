# Engineering log

## Host validation (Mac, no hardware)

- C core (`firmware/llm/core.c`) vs numpy reference, greedy decode, exact
  token match required:
  - stories260K: fp32 PASS, int8 PASS (96 tokens)
  - stories15M: fp32 PASS, int8 PASS (64 tokens)
- int8 semantics: per-row symmetric weights, per-vector dynamic activation
  quantization, int8 KV with per-token scales, fp32 everything else.
- Reproducibility rules (both sides): sequential float32 accumulation,
  `-ffp-contract=off`, `floor(x/scale + 0.5)` rounding, precomputed RoPE
  cos/sin tables baked into the image.
- Bugs found by the equivalence test:
  - RoPE frequencies must wrap per head (`i % head_size`) — first version
    read past the freq row.
  - numpy pairwise summation + FMA contraction drifted from C sequential
    float32; int8 rounding boundaries amplified the drift into token
    divergence at token 34 on stories15M. Fixed by matching accumulation
    order and disabling FP contraction.

## On-device measurements

Board: Solder Party RP2350 Stamp XL on Stamp Carrier XL, 32GB SD inserted.
**PSRAM: none detected** (footprint unpopulated) → SRAM-only tier path.

Bench @ 150 MHz stock, single core:

| metric | value |
|---|---|
| SRAM -> SRAM | 258.92 MB/s |
| flash XIP -> SRAM | 21.40 MB/s |
| PSRAM | none detected |
| int8 dot (compile-time packed two int8 per SMLAD halfword) | 85.51 MMAC/s* |
| stories260K int8 tok/s | 23.37 (256-token story, single core) |
| stories15M int8 tok/s | 0.66 (107 tokens, ctx clamped 256→112) |

\* packed-halfword measurement runs at ~half rate (one MAC per load+pack);
the device results above are the ground truth.

Implications: 260K decode is flash-bound (~0.29MB/token → ~70 tok/s ceiling);
15M decode ~15.4MB/token → ~1.4 tok/s ceiling from flash. 15M KV must fit
SRAM: ctx clamped at runtime (no logits buffer, streaming argmax).

## SD streaming (Carrier XL slot, SPI1, carlk3 FatFs_SPI driver)

- 25 MHz SPI (12.5 MHz config also worked): sequential read **1.54 MB/s**.
- 15M streamed from `MODEL.TLLM` on card: **~11.8 s/token** (15.9 MB/token),
  tokens match host reference exactly. Text prompts work (tokenizer streamed
  from card: buffered scan for encode, walk for decode).
- 42M streamed from SD (does not fit 16MB flash): ctx clamped to 32 (SRAM KV),
  **~28 s/token** (42.7 MB/token), tokens match host reference exactly.
  This is the pico-llm-style proof: model size bounded by the card, not RAM.
- Chunked layout (16-row tiles: data+scales interleaved) makes the SD pass
  purely sequential — backward FatFs seeks were catastrophic (~0.5s each on
  a fragmented card) and are now eliminated from the hot path.
- Hand-rolled SPI SD driver was abandoned after days-equivalent of framing
  bugs; the vendored carlk3 library (DMA + CRC) worked first try. Their
  `rtc.c` was dropped for a fixed-stamp stub.
- Bugs found: stack reserve too small (64KB→128KB fixed crashes during
  generation; deep FatFs+DMA call chains overflow otherwise), watchdog
  must be fed during long SD forwards (fed in sd_read_at).
- 50 MHz SPI baud: no gain (44s vs 45s for 6 tokens) — bottleneck is
  per-sector transaction overhead / card latency, not wire speed.
  Kept 25 MHz.

## Overclock + Q4 (2026-12-10)

- 300 MHz @ 1.15V (self-test + fallback to 200/150 MHz): measured stable.
  Flash tok/s doubled (XIP is clock-scaled via QSPI sysclk/2).
- 260K int8 flash: 23.4 tok/s @150MHz → **46.7 tok/s @300MHz**.
- 260K Q4 flash @300MHz: ~32 tok/s scalar → **48.2 tok/s** with SMLAD
  kernel (see night log below). Q4 ≥ int8 everywhere.
- 15M Q4 SD @300MHz: **7.5 s/token** (9.0MB/token), token-identical.
- 42M Q4 SD @300MHz: **~16 s/token** (24.2MB/token) vs 28s int8 @150MHz,
  token-identical to host. Cards hold: MODEL.TLLM=42M Q4,
  MODEL42.BAK=42M int8, MODEL15Q4.BAK=15M Q4.
- Q4_0 format: 32-weight blocks, fp16 scale, 4.5 bits/weight; ragged cols
  zero-padded to 32-multiples (masking via zero codes). Partial-chunk
  scale padding must NOT be written (C expects exact rem scales).

## Dual-core (measured, mostly negative — kept with high threshold)

- Row-split matmuls across cores (multicore_fifo mailbox): tokens identical.
- 260K flash: 47 tok/s single-core → **39 tok/s dual-core** (slower!):
  FIFO wake latency + shared XIP cache contention on tiny matmuls.
- 15M flash @300MHz single-effective: ~1.15 tok/s (0.87 s/token).
- Verdict: dispatch only helps ≥256K-MAC matmuls (42M-class, doesn't fit
  flash). SD overlap would hide only ~3-12% (I/O-bound). Kept code with
  `rows*cols >= 262144` threshold; core1 costs nothing when idle.
- Gotcha found: SDK default core1 stack is 2KB — crashes on first job.
  Use `multicore_launch_core1_with_stack` with a dedicated 32KB stack.
- Spinlock mailbox version hung boot (stdio mutex interaction); FIFO works.

## Prefill batching + sampling + SMLAD Q4 (2026-12-10 night)

- Batched SD prefill (`tllm_prefill_sd`): prompt tokens processed in batches
  of ≤8 (heap-adaptive 8→2); each weight chunk streams once per batch
  instead of once per token. Bit-exact vs single-token (host `pre` variant,
  36 combos green: 3 modes × 4 paths × 3 models... 260K/15M × 12, 42M spot).
  42M TTFT ("once upon a time", 6 positions): ~96s → **63s** at ctx32 (P=3);
  longer prompts scale ~batch-size× better.
- Gumbel-max sampling: `sample_score()` in streaming argmax paths;
  REPL `~<temp>` to set (0 = greedy), default greedy. Verified on device
  (different story opening at T=0.8).
- SMLAD Q4 dot kernel (RAM path): activations packed to int16 lanes once
  per matmul, nibble pairs expanded per row → 2 MACs/instr. Lane math
  proven bit-identical vs scalar on 200 random trials + host suite.
  Measured: 260K Q4 flash 32 → **48.2 tok/s** @300MHz (matches int8 46.7),
  tokens exact. Q4 now wins or ties everywhere: half the bytes of int8
  at equal compute speed.
- `PICO_MALLOC_PANIC=0` globally: SDK malloc wrapper panicked on failed
  scratch allocation instead of returning NULL, defeating fallback logic.

## On-device verification log

- stories260K: device greedy token stream == host reference, 97/97 tokens.
- stories15M: device greedy token stream == host reference, 49/49 tokens.
- Bug found + fixed on device: `__builtin_arm_smlad` does 16-bit lane
  multiplies — packing two int8 into a 32-bit word silently computed garbage.
  Short matches were coincidence; 96-token test exposed it. Fixed by packing
  int8 lanes correctly. (Host tests can't catch this — x86 has no SMLAD;
  the scalar path runs there.)
- Bug found + fixed: pico-sdk `PICO_MALLOC_PANIC=1` panics on failed malloc
  instead of returning NULL, defeating fallback logic. State placement now
  sizes ctx against the SRAM budget before allocating.
- Firmware waits for USB enumeration before printing (boot output lost on
  fast USB-C reconnect otherwise).

Expected (from prior art): pico-ai hit 41 tok/s on 260K on RP2040 with
dual-core + LUT tricks; our single-core M33 baseline should land in the
10–30 tok/s range before optimization. stories15M from flash: ~2–4 tok/s.