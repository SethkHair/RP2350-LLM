import argparse

import numpy as np

from model import load_checkpoint
from pack import quantize_q4, quantize_rows

F32 = np.float32


def seq_sum(a):
    acc = F32(0.0)
    for v in a:
        acc = F32(acc + v)
    return acc


def rmsnorm(x, g):
    ss = F32(seq_sum(x * x) / F32(x.size) + F32(1e-5))
    return (x * F32(1.0 / np.sqrt(ss))) * g


def quant_vec(x):
    s = np.float32(np.max(np.abs(x)) / 127.0)
    if s == 0:
        s = F32(1.0)
    q = np.clip(np.floor(x / s + 0.5), -127, 127).astype(np.int8)
    return q, s


def q4_codes(packed):
    rows, pb = packed.shape
    nib = np.empty((rows, pb * 2), dtype=np.int16)
    nib[:, 0::2] = packed & 0xF
    nib[:, 1::2] = packed >> 4
    return nib - 8


class Ref:
    def __init__(self, cfg, w, int8, q4=False):
        self.cfg = cfg
        self.int8 = int8
        self.q4 = q4
        self.w = {}
        self.scales = {}
        self.q4w = {}
        for name, arr in w.items():
            if q4 and name in ("embed", "wcls", "wq", "wk", "wv", "wo", "w1", "w2", "w3"):
                if arr.ndim == 3:
                    cs, ss = [], []
                    for layer in arr:
                        packed, s16 = quantize_q4(layer)
                        cs.append(q4_codes(packed))
                        ss.append(s16.astype(F32))
                    self.q4w[name] = (np.stack(cs), np.stack(ss))
                else:
                    packed, s16 = quantize_q4(arr)
                    self.q4w[name] = (q4_codes(packed), s16.astype(F32))
                self.w[name] = np.asarray(arr, dtype=F32)
            elif int8 and name in ("embed", "wcls", "wq", "wk", "wv", "wo", "w1", "w2", "w3"):
                if arr.ndim == 3:
                    qs, ss = [], []
                    for layer in arr:
                        q, s = quantize_rows(layer)
                        qs.append(q)
                        ss.append(s)
                    self.w[name] = np.stack(qs)
                    self.scales[name] = np.stack(ss)
                else:
                    self.w[name], self.scales[name] = quantize_rows(arr)
            else:
                self.w[name] = np.asarray(arr, dtype=F32)
        kv = cfg.kv_dim
        if int8:
            self.kc = np.zeros((cfg.n_layers, cfg.seq_len, kv), dtype=np.int8)
            self.vc = np.zeros((cfg.n_layers, cfg.seq_len, kv), dtype=np.int8)
            self.ks = np.zeros((cfg.n_layers, cfg.seq_len), dtype=F32)
            self.vs = np.zeros((cfg.n_layers, cfg.seq_len), dtype=F32)
        else:
            self.kc = np.zeros((cfg.n_layers, cfg.seq_len, kv), dtype=F32)
            self.vc = np.zeros((cfg.n_layers, cfg.seq_len, kv), dtype=F32)
        self.freq = np.empty((cfg.seq_len, cfg.head_size), dtype=F32)
        self.freq[:, 0::2] = w["freq_cos"]
        self.freq[:, 1::2] = w["freq_sin"]

    def matmul(self, name, layer, x, out_dim):
        if self.q4 and name in self.q4w:
            codes_all, scales_all = self.q4w[name]
            codes = codes_all[layer] if codes_all.ndim == 3 else codes_all
            scales = scales_all[layer] if scales_all.ndim == 3 else scales_all
            qx, sx = quant_vec(x)
            rows, cols = codes.shape
            nb = cols // 32
            if qx.size < cols:
                qx = np.pad(qx, (0, cols - qx.size))
            blk = codes.reshape(rows, nb, 32).astype(np.int32)
            sums = np.einsum("rbi,bi->rb", blk, qx.reshape(nb, 32).astype(np.int32))
            acc = np.zeros(rows, dtype=F32)
            for b in range(nb):
                acc = (acc + (scales[:, b] * sums[:, b].astype(F32))).astype(F32)
            return acc * sx
        w = self.w[name][layer] if self.w[name].ndim == 3 else self.w[name]
        if not self.int8:
            return w @ x
        s = self.scales[name][layer] if self.scales[name].ndim == 2 else self.scales[name]
        qx, sx = quant_vec(x)
        acc = w.astype(np.int32) @ qx.astype(np.int32)
        return (acc.astype(F32) * s) * sx

    def rope(self, v, pos, dim):
        f = self.freq[pos]
        hs = self.cfg.head_size
        out = v[:dim].copy().reshape(-1, hs)
        a = out[:, 0::2].copy()
        b = out[:, 1::2].copy()
        out[:, 0::2] = a * f[0::2] - b * f[1::2]
        out[:, 1::2] = a * f[1::2] + b * f[0::2]
        return out.reshape(-1)

    def embed_row(self, token):
        codes, scales = self.q4w["embed"]
        row = codes[token].reshape(-1, 32).astype(F32)
        full = (row * scales[token][:, None]).reshape(-1)
        return full[: self.cfg.dim]

    def forward(self, token, pos):
        cfg = self.cfg
        hs = cfg.head_size
        if self.q4:
            x = self.embed_row(token)
        elif self.int8:
            x = self.w["embed"][token].astype(F32) * self.scales["embed"][token]
        else:
            x = self.w["embed"][token].copy()
        for l in range(cfg.n_layers):
            xb = rmsnorm(x, self.w["rms_att"][l])
            q = self.matmul("wq", l, xb, cfg.dim)
            k = self.matmul("wk", l, xb, cfg.kv_dim)
            v = self.matmul("wv", l, xb, cfg.kv_dim)
            q = self.rope(q, pos, cfg.dim)
            k = self.rope(k, pos, cfg.kv_dim)
            if self.int8:
                kq, ks = quant_vec(k)
                vq, vs = quant_vec(v)
                self.kc[l, pos] = kq
                self.vc[l, pos] = vq
                self.ks[l, pos] = ks
                self.vs[l, pos] = vs
            else:
                self.kc[l, pos] = k
                self.vc[l, pos] = v
            att_out = np.zeros(cfg.dim, dtype=F32)
            inv_sqrt = F32(1.0 / np.sqrt(hs))
            for h in range(cfg.n_heads):
                qh = q[h * hs : (h + 1) * hs]
                kvh = (h * cfg.n_kv_heads) // cfg.n_heads
                sl = slice(kvh * hs, (kvh + 1) * hs)
                att = np.zeros(pos + 1, dtype=F32)
                for t in range(pos + 1):
                    if self.int8:
                        kt = self.kc[l, t, sl].astype(F32) * self.ks[l, t]
                    else:
                        kt = self.kc[l, t, sl]
                    att[t] = seq_sum(qh * kt) * inv_sqrt
                att -= np.max(att)
                att = np.exp(att)
                att /= seq_sum(att)
                acc = np.zeros(hs, dtype=F32)
                for t in range(pos + 1):
                    if self.int8:
                        vt = self.vc[l, t, sl].astype(F32) * self.vs[l, t]
                    else:
                        vt = self.vc[l, t, sl]
                    acc += att[t] * vt
                att_out[h * hs : (h + 1) * hs] = acc
            x = x + self.matmul("wo", l, att_out, cfg.dim)
            xb = rmsnorm(x, self.w["rms_ffn"][l])
            hb = self.matmul("w1", l, xb, cfg.hidden_dim)
            hb2 = self.matmul("w3", l, xb, cfg.hidden_dim)
            hb = hb / (F32(1.0) + np.exp(-hb))
            hb = hb * hb2
            x = x + self.matmul("w2", l, hb, cfg.dim)
        x = rmsnorm(x, self.w["rms_final"])
        return self.matmul("wcls", 0, x, cfg.vocab_size)

    def generate(self, prompt, steps):
        tokens = list(prompt) if prompt else [1]
        for pos in range(len(tokens) - 1 + steps):
            logits = self.forward(tokens[pos], pos)
            if pos < len(tokens) - 1:
                continue
            nxt = int(np.argmax(logits))
            tokens.append(nxt)
        return tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--prompt", default="1")
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--out")
    args = ap.parse_args()
    cfg, w = load_checkpoint(args.checkpoint)
    ref = Ref(cfg, w, args.int8)
    prompt = [int(t) for t in args.prompt.split(",") if t]
    tokens = ref.generate(prompt, args.steps)
    line = ",".join(map(str, tokens))
    if args.out:
        with open(args.out, "w") as f:
            f.write(line + "\n")
    print(line)


if __name__ == "__main__":
    main()