#!/usr/bin/env python3
"""Board smoke test of the streamed-weights path: the tiny random BitNet-shaped
model from sim/gen_ring_test.py, streamed by the same code as tllm_stream.py,
compared token by token with the bit-exact system reference."""
import os
import struct
import sys
import threading
import time

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
for p in (here, os.path.join(here, "..", "ref"), os.path.join(here, "..", "sim"), os.path.join(here, "..", "models")):
    sys.path.insert(0, p)
import gen_ring_test as g  # noqa: E402
from compile_bitnet import BitnetProgram, machine  # noqa: E402
from compile_llama import quant_rows, pack_rows, image_to_array  # noqa: E402
from vpu_ref import VpuRef  # noqa: E402
from tllm_stream import StreamPlan, Board  # noqa: E402
from tllm import Board as RBoard  # noqa: E402


def main():
    kmax = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    model = g.tiny_model()
    prog = BitnetProgram(model, max_seq=16, chunk=64, kmax=kmax, o_chunk=32 if kmax > 1 else None)
    rng = np.random.default_rng(99)
    q, sc = quant_rows(rng.normal(0, 1, size=(model.cfg.vocab_size, model.cfg.hidden)).astype(np.float32),
                       prog.cls_fmt)
    prog.cls_words, _ = pack_rows(q, prog.cls_fmt, sc)
    prompt, ngen = [1, 7, 20, 5, 9], 10
    ref = machine(prog, VpuRef()).run(prompt, ngen)
    plan = StreamPlan(prog)
    b = Board()
    rb = RBoard.__new__(RBoard)
    rb.p = b.p
    top = max(base + len(w) for base, w in prog.img.items())
    rb.upload(image_to_array(prog.img, top), verbose=False)
    rb.load_program(prog.prog)
    b.p.write(b"Q" + struct.pack("<I", prog.ring_base)[:3] + bytes([prog.ring_log2]))
    assert b.p.read_exact(1, 1.0) == b"q"
    th = threading.Thread(target=b.reader, daemon=True)
    th.start()
    b.p.write(b"G" + struct.pack("<HH", len(prompt), ngen) + struct.pack(f"<{len(prompt)}H", *prompt))
    seq, sent, t0 = list(prompt), 0, time.time()
    pos, plen = 0, len(prompt)
    while pos < plen + ngen - 1:
        batch = min(kmax, plen - pos) if pos < plen else 1
        if pos >= plen:
            with b.lock:
                while len(b.tokens) < pos - plen + 1:
                    b.lock.wait(1.0)
            seq.append(b.tokens[pos - plen])
        for seg in plan.segments(pos, seq[pos:pos + batch], plen):
            for n, cmd in seg.cmds:
                with b.lock:
                    while sent + n > b.credit + prog.ring_size - 8192:
                        b.lock.wait(0.5)
                b.p.write(cmd)
                sent += n
        pos += batch
    with b.lock:
        while not b.done:
            b.lock.wait(1.0)
    print("board:", b.tokens)
    print("ref  :", ref)
    print(f"kmax {kmax}: {'MATCH' if b.tokens == ref else 'MISMATCH'}; {sent} ring words sent in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
