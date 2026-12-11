# Memory tier budget

Target board: Pimoroni Pico Plus 2 (RP2350B, 520KB SRAM, 16MB flash, 8MB PSRAM).

## Tiers (fastest → slowest)

| Tier | Size | Expected bandwidth | Role |
|---|---|---|---|
| SRAM | 520 KB | ~600 MB/s | activations, scratch, hot code, small-model KV |
| PSRAM (0x11000000, XIP-cached) | 8 MB | measure (bench) | KV cache, weight ping-pong buffers, hot-layer cache |
| Flash XIP (0x10000000 + offset) | 16 MB | ~19+ MB/s | weights for models ≤ ~15M params |
| SD over SPI | ≥1 GB | ~2–5 MB/s | weights for models > flash; KV session save/restore |

Decode is bandwidth-bound: each weight is read once per token, so
tok/s ≈ tier bandwidth / model bytes. SD streaming buys capability, not speed.

## Packed image sizes (measured)

| Model | fp32 image | int8 image | Placement |
|---|---|---|---|
| stories260K | 1,056,592 B | 292,656 B | flash @ 0x40000; state in SRAM |
| stories15M | 60,816,080 B | 15,451,600 B | flash @ 0x40000 (ends ~15.0 MB); KV in PSRAM |
| stories42M | ~168 MB | ~42 MB | SD streamed; KV in PSRAM; hot layers cached |

## Runtime state (int8 KV, per-token scales)

state ≈ (4·dim + 2·hidden + 2·kv_dim + ctx + vocab)·4 + 2·L·ctx·kv_dim + 2·L·ctx·4

| Model | ctx | state | Fits |
|---|---|---|---|
| stories260K | 512 | ~190 KB | SRAM (GQA: kv_dim=32) |
| stories15M | 256 (native) | ~1.0 MB | PSRAM arena (6 MB reserved) |
| stories42M | 512 | ~4.3 MB | PSRAM arena, tight with prefetch buffers |
| stories42M | 1024 | ~8.4 MB | does NOT fit → ctx 512 fallback |

The firmware reserves a 6 MB PSRAM arena for state; phase-4 prefetch buffers
must share the remaining 2 MB or the arena must shrink.

## Image format (TLLM v1)

Header: magic `TLLM`, version, flags (bit0 int8, bit1 tokenizer appended),
7 config ints, shared_weights. Then uint32 block offsets, 16-byte aligned
blocks: embed, one block per layer (rms_att, wq, wk, wv, wo, rms_ffn, w1, w2,
w3 — execution order), final (rms_final, interleaved cos/sin freq table,
optional wcls), optional raw tokenizer. Quantized tensor = int8 rows padded
to 4 bytes + float32 per-row scales.