import argparse
import struct
from pathlib import Path

import numpy as np

from model import load_checkpoint

MAGIC = 0x4D4C4C54
VERSION = 1
Q4_BLOCK = 32


def quantize_rows(w):
    w = np.asarray(w, dtype=np.float32)
    rows = w.reshape(w.shape[0], -1)
    scales = np.max(np.abs(rows), axis=1) / 127.0
    scales = np.where(scales == 0, 1.0, scales).astype(np.float32)
    q = np.clip(np.floor(rows / scales[:, None] + 0.5), -127, 127).astype(np.int8)
    return q.reshape(w.shape), scales


def pad4(b):
    return b + b"\x00" * (-len(b) % 4)


CHUNK_ROWS = 16


def tensor_bytes(w, int8):
    if not int8:
        return np.asarray(w, dtype=np.float32).tobytes()
    q, scales = quantize_rows(w)
    rows, cols = q.shape
    out = bytearray()
    for r0 in range(0, rows, CHUNK_ROWS):
        chunk = q[r0 : r0 + CHUNK_ROWS]
        data = chunk.tobytes() + b"\x00" * ((CHUNK_ROWS - chunk.shape[0]) * cols)
        out += pad4(data)
        out += scales[r0 : r0 + CHUNK_ROWS].astype(np.float32).tobytes()
    return bytes(out)


def quantize_q4(w):
    w = np.asarray(w, dtype=np.float32)
    rows, cols = w.shape
    padded = ((cols + Q4_BLOCK - 1) // Q4_BLOCK) * Q4_BLOCK
    if padded != cols:
        w = np.pad(w, ((0, 0), (0, padded - cols)))
        cols = padded
    blocks = w.reshape(rows, cols // Q4_BLOCK, Q4_BLOCK)
    scales = np.max(np.abs(blocks), axis=2) / 7.0
    scales = np.where(scales == 0, 1.0, scales)
    scales16 = scales.astype(np.float16)
    scales_f = scales16.astype(np.float32)
    nib = np.clip(np.floor(blocks / scales_f[:, :, None] + 0.5), -8, 7) + 8
    nib = nib.astype(np.uint8).reshape(rows, cols)
    packed = nib[:, 0::2] | (nib[:, 1::2] << 4)
    return packed, scales16


def tensor_bytes_q4(w):
    packed, scales16 = quantize_q4(w)
    rows, cols = w.shape
    packed_cols = cols // 2
    scale_cols = cols // Q4_BLOCK
    out = bytearray()
    for r0 in range(0, rows, CHUNK_ROWS):
        chunk = packed[r0 : r0 + CHUNK_ROWS]
        data = chunk.tobytes() + b"\x00" * ((CHUNK_ROWS - chunk.shape[0]) * packed_cols)
        out += data
        schunk = scales16[r0 : r0 + CHUNK_ROWS]
        out += schunk.tobytes()
    return bytes(out)


def freq_table(cfg, w):
    freq = np.empty((cfg.seq_len, cfg.head_size), dtype=np.float32)
    freq[:, 0::2] = w["freq_cos"]
    freq[:, 1::2] = w["freq_sin"]
    return freq.tobytes()


def pack(cfg, w, int8=True, tokenizer=None, q4=False):
    def tb(x):
        if q4:
            return tensor_bytes_q4(x)
        return tensor_bytes(x, int8)

    blocks = []
    blocks.append(tb(w["embed"]))
    for i in range(cfg.n_layers):
        b = w["rms_att"][i].astype(np.float32).tobytes()
        for name in ("wq", "wk", "wv", "wo"):
            b += tb(w[name][i])
        b += w["rms_ffn"][i].astype(np.float32).tobytes()
        for name in ("w1", "w2", "w3"):
            b += tb(w[name][i])
        blocks.append(b)
    final = w["rms_final"].astype(np.float32).tobytes() + freq_table(cfg, w)
    if w["wcls"] is not w["embed"]:
        final += tb(w["wcls"])
    blocks.append(final)
    flags = (4 if q4 else (1 if int8 else 0))
    if tokenizer is not None:
        blocks.append(Path(tokenizer).read_bytes())
        flags |= 2

    shared = 1 if w["wcls"] is w["embed"] else 0
    header = struct.pack(
        "<11I", MAGIC, VERSION, flags,
        cfg.dim, cfg.hidden_dim, cfg.n_layers, cfg.n_heads, cfg.n_kv_heads,
        cfg.vocab_size, cfg.seq_len, shared,
    )
    offsets_base = len(header) + 4 * len(blocks)
    offsets_base = (offsets_base + 15) & ~15
    offsets = []
    pos = offsets_base
    for b in blocks:
        offsets.append(pos)
        pos += (len(b) + 15) & ~15
    out = header + struct.pack(f"<{len(blocks)}I", *offsets)
    out += b"\x00" * (offsets_base - len(out))
    for b in blocks:
        out += b + b"\x00" * (-len(b) % 16)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--q4", action="store_true")
    ap.add_argument("--tokenizer")
    args = ap.parse_args()
    cfg, w = load_checkpoint(args.checkpoint)
    img = pack(cfg, w, int8=not args.fp32, tokenizer=args.tokenizer, q4=args.q4)
    with open(args.out, "wb") as f:
        f.write(img)
    mode = "q4" if args.q4 else ("fp32" if args.fp32 else "int8")
    print(f"{args.out}: {len(img)} bytes, mode={mode}, config={cfg}")


if __name__ == "__main__":
    main()