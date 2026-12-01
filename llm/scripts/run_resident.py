#!/usr/bin/env python3
"""Run a llama2.c model resident in the FPGA's SDRAM (stories260K, stories15M).

    .venv/bin/python scripts/run_resident.py <model.bin> <tokenizer.bin> "<prompt>" [ngen]
        [--fmt i8|i4] [--cls i8|i4] [--seq N] [--vocab K] [--noload] [--check [--vpu-ref]]

  --fmt / --cls  weight format of the layers / the classifier (default int8)
  --seq N        context length compiled in (default: the checkpoint's)
  --vocab K      keep only the K most frequent TinyStories tokens in the
                 classifier (studies/vocab_prune.py measures the cost)
  --noload       the image is already on the board: skip the upload
  --mhz F        the bitstream's clock, for the on-chip timing (default 54; the fast chip: 72)
  --check        also run the instruction-set simulator and compare tokens
                 (--vpu-ref: with the bit-exact VPU model, so every token must match)

Compiles the model (tllm/compiler/llama2c.py), uploads it, loads the program,
generates on the FPGA and prints tokens as they arrive with timing and the
chip's own cycle counters.
"""
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # this repo's tllm, not an installed one

from tllm import isa, paths  # noqa: E402
from tllm.compiler.common import image_to_array  # noqa: E402
from tllm.compiler.llama2c import compile_model, get_vpu, load_llama2c  # noqa: E402
from tllm.host.resident import Board  # noqa: E402
from tllm.iss.machine import Machine  # noqa: E402
from tllm.models import llama2c  # noqa: E402


def main():
    a = sys.argv[1:]
    model, tokp, prompt = a[0], a[1], a[2]
    ngen = int(a[3]) if len(a) > 3 and not a[3].startswith("--") else 64
    fmt = isa.FMT_I4 if "--fmt" in a and a[a.index("--fmt") + 1] == "i4" else isa.FMT_I8
    cls_fmt = isa.FMT_I4 if "--cls" in a and a[a.index("--cls") + 1] == "i4" else isa.FMT_I8
    seq = int(a[a.index("--seq") + 1]) if "--seq" in a else None
    cfg, w = load_llama2c(model)
    keep = None
    if "--vocab" in a:
        # keep the K most frequent TinyStories tokens (studies/vocab_prune.py counts)
        K = int(a[a.index("--vocab") + 1])
        cpath = sorted(glob.glob(os.path.join(paths.CACHE, "**", "vocab_counts_*.npy"), recursive=True))[0]
        counts = np.load(cpath)
        keep = [int(i) for i in np.argsort(-counts, kind="stable")[:K]]
        for must in (0, 1, 2):
            if must not in keep:
                keep[-1 - must] = must
        keep = sorted(set(keep))
    full_vocab = cfg["vocab"]
    img, prog, meta = compile_model(cfg, w, fmt, cls_fmt, seq, keep=keep)
    image = image_to_array(img, meta["kv_base"])        # weights only; KV region is written by the chip
    tok = llama2c.Tokenizer(tokp, full_vocab)
    ptoks_full = tok.encode(prompt, bos=True)
    if keep is not None:
        index = {t: i for i, t in enumerate(keep)}
        missing = [t for t in ptoks_full if t not in index]
        assert not missing, f"prompt tokens outside the kept vocabulary: {missing}"
        ptoks = [index[t] for t in ptoks_full]
        to_full = lambda i: keep[i]  # noqa: E731
    else:
        ptoks = ptoks_full
        to_full = lambda i: i  # noqa: E731
    assert len(ptoks) + ngen <= meta["max_seq"], "prompt + ngen exceeds the compiled context"
    b = Board()
    print(f"model {os.path.basename(model)}: {meta['n_instr']} instructions, image {len(image) * 4 / 1e6:.2f} MB, "
          f"{meta['bytes_per_token_weights'] / 1e6:.2f} MB weights/token")
    if "--noload" not in a:
        b.upload(image)
    b.load_program(prog)
    prev = ptoks[-1]

    def text(x):
        return x.decode("utf-8", "replace") if isinstance(x, (bytes, bytearray)) else x
    prev = ptoks_full[-1]
    sys.stdout.write(text(tok.decode(ptoks_full)))

    def show(t):
        nonlocal prev
        if t != 0xFFFF:
            sys.stdout.write(text(tok.decode_piece(prev, to_full(t))))
            sys.stdout.flush()
            prev = to_full(t)

    out, times, dt = b.generate(ptoks, ngen, on_token=show)
    print()
    st = b.stats(float(a[a.index("--mhz") + 1]) if "--mhz" in a else 54)
    first = times[0] if times else 0
    rate = (len(out) - 1) / (times[-1] - times[0]) if len(out) > 1 else 0
    print(f"{len(out)} tokens in {dt:.2f}s: first token {first * 1e3:.0f} ms (prompt {len(ptoks)}), "
          f"steady {rate:.1f} tok/s | on-chip: {st}")
    if "--check" in a:
        m = Machine(get_vpu("ref" if "--vpu-ref" in a else "np"))
        arr = image_to_array(img, meta["top"])
        m.sdram[:len(arr)] = arr
        m.imem = prog
        ref = m.run(ptoks, ngen)
        same = sum(1 for x, y in zip(out, ref) if x == y)
        print(f"reference agreement: {same}/{len(ref)} (first mismatch at "
              f"{next((i for i, (x, y) in enumerate(zip(out, ref)) if x != y), None)})")


if __name__ == "__main__":
    main()
