"""Synthetic models and host-command encoders used by the tests.

tiny_model()       a random BitNet-shaped model (2 layers, 64 wide, vocab 64)
                   small enough for full-chip RTL simulation
stream_commands()  host 'T' commands (raw words, or base-3 ternary) for a run's
                   weight stream, in the chunks the RTL testbench replays
tagged_words()     the same stream with each word labelled (for trace diffs)
"""
import struct
from types import SimpleNamespace

import numpy as np

from tllm.compiler.ternary import pack_base3


class QT:
    """A ternary weight matrix the way tllm.models.bitnet holds one: int8 codes
    in {-1, 0, +1} and one fp32 scale (so the compiler sees a real model)."""

    def __init__(self, q, scale):
        self.q = q
        self.scale = np.full((1, 1), np.float32(scale), np.float32)


def tiny_model(seed=5, D=64, hd=16, nh=4, I=128, nl=2, V=64):
    """Random BitNet-shaped model: ternary projections, positive norm weights,
    a Gaussian embedding (the classifier is set separately by each test)."""
    rng = np.random.default_rng(seed)
    cfg = SimpleNamespace(hidden=D, intermediate=I, n_layers=nl, n_heads=nh, n_kv_heads=nh,
                          vocab_size=V, max_pos=64, rms_eps=1e-5, rope_theta=10000.0, head_size=hd)
    layers = []
    for _ in range(nl):
        L = {}
        for k, shp in (("q", (D, D)), ("k", (D, D)), ("v", (D, D)), ("o", (D, D)),
                       ("gate", (I, D)), ("up", (I, D)), ("down", (D, I))):
            L[k] = QT(rng.integers(-1, 2, size=shp).astype(np.int8), rng.uniform(0.02, 0.2))
        for k, n in (("input", D), ("inner", D), ("post", D), ("ffn", I)):
            L[k] = rng.uniform(0.5, 1.5, size=n).astype(np.float32)
        layers.append(L)
    m = SimpleNamespace(cfg=cfg, layers=layers,
                        inv_freq=(1.0 / 10000.0 ** (np.arange(0, hd, 2) / hd)).astype(np.float32),
                        embed=rng.normal(0, 1, size=(V, D)).astype(np.float32),
                        final_norm=rng.uniform(0.5, 1.5, size=D).astype(np.float32))
    return m


def stream_commands(prog, words_list, chunk=200):
    """Turn the per-position word arrays into 'T' commands. Pure T2 runs
    (ternary matrices) are base-3 packed when their length is a multiple of 5."""
    out = []
    for arr, kind in words_list:
        arr = np.asarray(arr, dtype=np.uint32)
        n5 = (len(arr) // 5) * 5 if kind == "t2" else 0
        # ternary: the multiple-of-5 part base-3 packed (16 bytes per 5 words)...
        for i in range(0, n5, 5 * chunk):
            w = arr[i:min(i + 5 * chunk, n5)]
            codes = ((w[:, None] >> (2 * np.arange(16, dtype=np.uint32))) & 3).reshape(-1)
            trits = np.where(codes == 1, 1, np.where(codes == 3, -1, 0))
            out.append(b"T" + bytes([1]) + struct.pack("<I", len(w) // 5)[:3] + pack_base3(trits))
        # ...the rest (and everything else) raw
        for i in range(n5, len(arr), chunk):
            w = arr[i:i + chunk]
            out.append(b"T" + bytes([0]) + struct.pack("<I", len(w))[:3] + w.tobytes())
    return out


def tagged_words(prog, pos, tok, plen):
    """prog.words() with each array tagged t2 / raw (same order)."""
    out = [(prog.embed[tok].view(np.uint32), "raw")]
    for e in prog.layers:
        out += [(e["const"], "raw"), (e["input"], "raw"), (e["qkv"], "t2"), (e["inner"], "raw"),
                (e["o"], "t2"), (e["post"], "raw")]
        # ffn = per chunk [gate T2, up T2, norm raw]: split it back
        C, D = prog.C, prog.D
        nw = C * (D // 16)
        for c in range(prog.nch):
            base = c * (2 * nw + C)
            out += [(e["ffn"][base:base + 2 * nw], "t2"), (e["ffn"][base + 2 * nw:base + 2 * nw + C], "raw")]
        out += [(e["down"], "t2")]
    if pos + 1 >= plen:
        out += [(prog.final_norm, "raw"), (prog.cls_words, "raw")]
    return out


