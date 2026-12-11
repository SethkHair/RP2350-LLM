import struct
from dataclasses import dataclass

import numpy as np


@dataclass
class Config:
    dim: int
    hidden_dim: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    vocab_size: int
    seq_len: int

    @property
    def head_size(self):
        return self.dim // self.n_heads

    @property
    def kv_dim(self):
        return (self.dim * self.n_kv_heads) // self.n_heads


def load_checkpoint(path):
    with open(path, "rb") as f:
        header = struct.unpack("7i", f.read(28))
        cfg = Config(*header)
        shared = cfg.vocab_size > 0
        cfg.vocab_size = abs(cfg.vocab_size)
        data = np.frombuffer(f.read(), dtype=np.float32)
    d, h, L, kv, V, S = (
        cfg.dim, cfg.hidden_dim, cfg.n_layers, cfg.kv_dim, cfg.vocab_size, cfg.seq_len,
    )
    w = {}
    off = 0

    def take(name, shape):
        nonlocal off
        n = int(np.prod(shape))
        w[name] = data[off : off + n].reshape(shape).copy()
        off += n

    take("embed", (V, d))
    take("rms_att", (L, d))
    take("wq", (L, d, d))
    take("wk", (L, kv, d))
    take("wv", (L, kv, d))
    take("wo", (L, d, d))
    take("rms_ffn", (L, d))
    take("w1", (L, h, d))
    take("w2", (L, d, h))
    take("w3", (L, h, d))
    take("rms_final", (d,))
    take("freq_cos", (S, cfg.head_size // 2))
    take("freq_sin", (S, cfg.head_size // 2))
    if shared:
        w["wcls"] = w["embed"]
    else:
        take("wcls", (V, d))
    assert off == data.size, f"trailing data: {off} vs {data.size}"
    return cfg, w


def load_tokenizer(path):
    pieces = []
    with open(path, "rb") as f:
        struct.unpack("i", f.read(4))
        while True:
            head = f.read(8)
            if len(head) < 8:
                break
            score, n = struct.unpack("fi", head)
            pieces.append(f.read(n).decode("utf-8"))
    return pieces