"""Weight bytes per token and on-board fit for every model x quant format.

    .venv/bin/python studies/model_sizes.py            # markdown tables

Counting rules (match the FPGA plan):
  * bytes/token = every matmul weight read once per token: all layer matrices
    + the classifier (V x dim) + ONE embedding row (the lookup) + norm vectors,
    including the per-row / per-group fp16 scales.
  * on-board storage = layer matrices + embedding table (stored once when the
    classifier is tied to it, otherwise both) + norms + an int8 KV cache for
    256 positions (K and V, every layer, one fp16 scale per (position, kv head)).
  * fits = storage <= 8 MiB (the Tang Nano 20K's 64 Mbit SDRAM).
  * stream s/token = bytes/token / 0.78 MB/s (the measured host link).
  * packing: int8 1 B, int4 0.5 B, ternary 2 bits (4 per byte; 5-trits-per-byte
    base-3 packing at 1.6 bits is shown separately); norms fp16; scales fp32,
    one 4-byte word per row / tensor / KV (position, head) as in the chip's
    image format (llm/tllm/compiler/llama2c.py); --fp16-scales for 2-byte scales.
Shapes come from the checkpoint headers / config.json, so no weights are needed.

    .venv/bin/python studies/model_sizes.py [--fp16-scales]
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # this repo's tllm, not an installed one

from tllm import paths  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import struct  # noqa: E402
import sys  # noqa: E402
from dataclasses import dataclass  # noqa: E402

CACHE = paths.CACHE      # downloads (checkpoints, tokenizers, datasets): tllm/paths.py
SDRAM = 8 * 1024 * 1024
LINK = 0.78e6
KV_LEN = 256
SCALE_B = 2 if "--fp16-scales" in sys.argv else 4   # fp32 scale words (chip format)
NORM_B = 2            # fp16 norm weights


@dataclass
class Shape:
    name: str
    n_layers: int
    dim: int
    vocab: int
    n_kv_heads: int
    head_size: int
    mats: list            # [(name, out, in)] per layer
    norms_per_layer: int  # total norm-vector elements per layer
    tied: bool

    @property
    def layer_params(self):
        return self.n_layers * sum(o * i for _, o, i in self.mats)

    @property
    def cls_params(self):
        return self.vocab * self.dim


def llama2c_shape(name, path):
    dim, hidden, L, H, Hkv, V, seq = struct.unpack("7i", open(path, "rb").read(28))
    kv = dim * Hkv // H
    mats = [("wq", dim, dim), ("wk", kv, dim), ("wv", kv, dim), ("wo", dim, dim),
            ("w1", hidden, dim), ("w2", dim, hidden), ("w3", hidden, dim)]
    return Shape(name, L, dim, abs(V), Hkv, dim // H, mats, 2 * dim, V > 0)


def hf_shape(name, path):
    c = json.load(open(path))
    d, f, H = c["hidden_size"], c["intermediate_size"], c["num_attention_heads"]
    Hkv = c.get("num_key_value_heads", H)
    hs = d // H
    mats = [("q", H * hs, d), ("k", Hkv * hs, d), ("v", Hkv * hs, d), ("o", d, H * hs),
            ("gate", f, d), ("up", f, d), ("down", d, f)]
    # input_layernorm, post_attention_layernorm, attention subln (d), ffn subln (f)
    return Shape(name, c["num_hidden_layers"], d, c["vocab_size"], Hkv, hs, mats,
                 3 * d + f, c.get("tie_word_embeddings", False))


@dataclass(frozen=True)
class Fmt:
    kind: str             # fp32 | fp16 | int8 | int4 | ternary
    group: int | None = None   # None per row, else group size along the input

    @property
    def bits(self):
        return {"fp32": 32, "fp16": 16, "int8": 8, "int4": 4, "ternary": 2}[self.kind]

    def nbytes(self, out, inp, ternary_bits=2.0):
        bits = ternary_bits if self.kind == "ternary" else self.bits
        w = out * inp * bits / 8
        if self.kind in ("fp32", "fp16"):
            return w
        if self.kind == "ternary":
            return w + SCALE_B                          # one absmean scale per tensor
        n_groups = 1 if self.group is None else -(-inp // self.group)
        return w + out * n_groups * SCALE_B

    def row_bytes(self, inp):
        """One embedding row (lookup) in this format, incl. its scale(s)."""
        return self.nbytes(1, inp) - (SCALE_B if self.kind == "ternary" else 0)

    @property
    def label(self):
        return self.kind + ("" if self.group is None else f"/g{self.group}")


I8, I4 = Fmt("int8"), Fmt("int4")
LLAMA_VARIANTS = {   # name -> (layer format, classifier/embedding format); names as in eval_ppl
    "fp32": (Fmt("fp32"), Fmt("fp32")),
    "w8": (I8, I8),
    "w4 / w4m": (I4, I4),
    "w4g128": (Fmt("int4", 128), Fmt("int4", 128)),
    "w4g64": (Fmt("int4", 64), Fmt("int4", 64)),
    "w4g32": (Fmt("int4", 32), Fmt("int4", 32)),
    "w4-c8 / w4m-c8": (I4, I8),
    "w4g64-c8": (Fmt("int4", 64), I8),
    "w8-c4": (I8, I4),
    "w4-c4g32": (I4, Fmt("int4", 32)),
    "t-c8": (Fmt("ternary"), I8),
}
BITNET_VARIANTS = {
    "ternary + fp16 head": (Fmt("ternary"), Fmt("fp16")),
    "ternary + int8 head": (Fmt("ternary"), I8),
    "ternary + int4/row head (chip)": (Fmt("ternary"), I4),
}


def account(s: Shape, layer_fmt: Fmt, cls_fmt: Fmt, ternary_bits=2.0, kv_len=KV_LEN):
    layers = s.n_layers * sum(layer_fmt.nbytes(o, i, ternary_bits) for _, o, i in s.mats)
    cls = cls_fmt.nbytes(s.vocab, s.dim)
    emb_row = cls_fmt.row_bytes(s.dim)
    norms = (s.n_layers * s.norms_per_layer + s.dim) * NORM_B
    kv = s.n_layers * 2 * kv_len * (s.n_kv_heads * s.head_size + s.n_kv_heads * SCALE_B)
    per_token = layers + cls + emb_row + norms
    storage = layers + cls * (1 if s.tied else 2) + norms + kv
    return dict(layers=layers, cls=cls, per_token=per_token, kv=kv, storage=storage,
                fits=storage <= SDRAM, stream_s=per_token / LINK)


def shapes():
    out = []
    for name, rel in [("stories260K", "tinyllamas/stories260K/stories260K.bin"),
                      ("stories15M", "tinyllamas/stories15M.bin"),
                      ("stories42M", "tinyllamas/stories42M.bin"),
                      ("stories110M", "tinyllamas/stories110M.bin")]:
        out.append(llama2c_shape(name, os.path.join(CACHE, rel)))
    bit = []
    for name, rel in [("bitnet_b1_58-large", "bitnet_b1_58-large/config.json"),
                      ("bitnet_b1_58-xl", "bitnet_b1_58-xl/config.json"),
                      ("bitnet_b1_58-3B", "bitnet_b1_58-3B/config.json"),
                      ("bitnet-b1.58-2B-4T", "bitnet-b1.58-2B-4T/config.json")]:
        bit.append(hf_shape(name, os.path.join(CACHE, rel)))
    return out, bit


def mb(x):
    return f"{x / 1e6:.3f}" if x < 1e7 else f"{x / 1e6:.1f}"


def main():
    llama, bit = shapes()
    print("### Parameter counts\n")
    print("| model | layers x dim | layer matmul params | classifier = embedding (V x dim) | cls share |")
    print("|---|---|---:|---:|---:|")
    for s in llama + bit:
        tot = s.layer_params + s.cls_params
        print(f"| {s.name} | {s.n_layers} x {s.dim} | {s.layer_params:,} | {s.cls_params:,} "
              f"({s.vocab} x {s.dim}) | {100 * s.cls_params / tot:.0f}% |")
    print(f"\n### llama2.c models: bytes/token and 8 MiB fit (int8 KV cache, {KV_LEN} positions,"
          f" {'fp16' if SCALE_B == 2 else 'fp32'} scales)\n")
    print("| model | variant | layers MB | classifier MB | **bytes/token MB** | KV MB | storage MB | fits 8 MiB | stream s/tok |")
    print("|---|---|---:|---:|---:|---:|---:|:-:|---:|")
    for s in llama:
        for v, (lf, cf) in LLAMA_VARIANTS.items():
            a = account(s, lf, cf)
            print(f"| {s.name} | {v} | {mb(a['layers'])} | {mb(a['cls'])} | **{mb(a['per_token'])}** | "
                  f"{mb(a['kv'])} | {mb(a['storage'])} | {'yes' if a['fits'] else 'no'} | {a['stream_s']:.2f} |")
    print("\n### BitNet models (ternary layer weights; 2-bit packing, 1.6-bit in brackets)\n")
    print("| model | variant | ternary layers MB | head MB | **bytes/token MB** | KV MB (256) | stream s/tok |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for s in bit:
        for v, (lf, cf) in BITNET_VARIANTS.items():
            a, a16 = account(s, lf, cf), account(s, lf, cf, ternary_bits=1.6)
            print(f"| {s.name} | {v} | {mb(a['layers'])} ({mb(a16['layers'])}) | {mb(a['cls'])} | "
                  f"**{mb(a['per_token'])}** ({mb(a16['per_token'])}) | {mb(a['kv'])} | "
                  f"{a['stream_s']:.0f} ({a16['stream_s']:.0f}) |")


if __name__ == "__main__":
    main()
