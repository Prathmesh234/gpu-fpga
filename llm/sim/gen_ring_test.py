"""Streamed-weights system test: a tiny random BitNet-shaped model compiled
with ref/compile_bitnet.py, run in the system reference, and the exact host
byte stream ('Q', 'G', then 'T' commands per position) for sim/tb_ring.sv.

Ternary matrices go over the wire base-3 packed ('T' mode 1), everything
else raw ('T' mode 0), exactly as host/tllm_stream.py does.
  python3 llm/sim/gen_ring_test.py [ngen] [ring_lg]
"""
import os
import struct
import sys
from types import SimpleNamespace

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "ref"))
from compile_bitnet import BitnetProgram, machine  # noqa: E402
from compile_llama import image_to_array  # noqa: E402
from tern_pack import pack_base3  # noqa: E402
from vpu_ref import VpuRef  # noqa: E402  (bit-exact model of rtl/vpu.sv)


class QT:
    def __init__(self, q, scale):
        self.q = q
        self.scale = np.full((1, 1), np.float32(scale), np.float32)


def tiny_model(seed=5, D=64, hd=16, nh=4, I=128, nl=2, V=64):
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


def main():
    ngen = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    ring_lg = int(sys.argv[2]) if len(sys.argv) > 2 else 13
    kmax = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    model = tiny_model()
    prog = BitnetProgram(model, max_seq=16, chunk=64, kmax=kmax)
    # untie the classifier for the test (a tied random model just repeats its input)
    from compile_llama import quant_rows, pack_rows
    rng = np.random.default_rng(99)
    q, sc = quant_rows(rng.normal(0, 1, size=(model.cfg.vocab_size, model.cfg.hidden)).astype(np.float32), prog.cls_fmt)
    prog.cls_words, _ = pack_rows(q, prog.cls_fmt, sc)
    # shrink the ring for the test so flow control is exercised
    prog.ring_size = 1 << ring_lg
    m = machine(prog, VpuRef())
    prompt = [1, 7, 20, 5, 9]
    toks = m.run(prompt, ngen)
    seq_tokens = prompt + toks
    out = os.path.join(here, "..", "build", "ring_t")
    os.makedirs(out, exist_ok=True)
    top = max(b + len(w) for b, w in prog.img.items())
    img = image_to_array(prog.img, top)
    open(f"{out}/sdram.hex", "w").write("\n".join(f"{v:08x}" for v in img) + "\n")
    for lane in range(4):
        open(f"{out}/imem{lane}.hex", "w").write("\n".join(f"{(p >> (32 * lane)) & 0xFFFFFFFF:08x}" for p in prog.prog) + "\n")
    # host byte stream: Q, G, then T commands per position; each T is a record
    # [nwords][len bytes] so the TB can apply flow control per command
    recs = [b"Q" + struct.pack("<I", prog.ring_base)[:3] + bytes([ring_lg])]
    recs.append(b"G" + struct.pack("<HH", len(prompt), ngen) + struct.pack(f"<{len(prompt)}H", *prompt))
    # one segment list per run: the prompt in batches of kmax, then 1 per token
    p, plen = 0, len(prompt)
    while p < plen + ngen - 1:
        batch = min(kmax, plen - p) if p < plen else 1
        recs += stream_commands(prog, prog.segments(p, seq_tokens[p:p + batch], plen))
        p += batch
    with open(f"{out}/stream.hex", "w") as f:
        for r in recs:
            nwords = (int.from_bytes(r[2:5], "little") * (5 if r[1] == 1 else 1)) if r[:1] == b"T" else 0
            f.write(f"{nwords:06x} {len(r):06x}\n")
            f.write(" ".join(f"{x:02x}" for x in r) + "\n")
    open(f"{out}/expect.hex", "w").write(f"{ngen:04x}\n" + "".join(f"{t:04x}\n" for t in toks))
    total = sum(len(r) for r in recs)
    print(f"prompt {prompt} -> {toks}; {len(prog.prog)} instructions; ring {1 << ring_lg} words at "
          f"{prog.ring_base}; {len(recs)} records, {total} bytes "
          f"({prog.words_per_token()} words/token)")


if __name__ == "__main__":
    main()
