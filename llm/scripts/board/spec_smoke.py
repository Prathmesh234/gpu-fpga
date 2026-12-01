#!/usr/bin/env python3
"""Board smoke test of speculative verification: the tiny BitNet-shaped
model, a spec-capable program (kmax 4, chunked lm_head), drafts from an
oracle (the true continuation) or half-right, checked against plain decoding
in the bit-exact reference. Prints how many weight passes were needed.
  .venv/bin/python scripts/board/spec_smoke.py [oracle|half|none] [--kmax K]
--kmax K: batches of up to K positions (default 4; up to 15: the chip's
per-position state is 16 deep)."""
import signal
import struct
import sys
import threading
import time

import numpy as np

import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # this repo's tllm, not an installed one

from tllm import testing as g  # noqa: E402
from tllm.compiler.bitnet import BitnetProgram, machine  # noqa: E402
from tllm.compiler.common import quant_rows, pack_rows, image_to_array  # noqa: E402
from tllm.iss.vpu import VpuRef  # noqa: E402
from tllm.host.stream import StreamPlan, Board  # noqa: E402
from tllm.host.resident import Board as RBoard  # noqa: E402


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "oracle"
    kmax = int(sys.argv[sys.argv.index("--kmax") + 1]) if "--kmax" in sys.argv else 4
    S = 32 if kmax <= 4 else 48
    model = g.tiny_model()

    def build():
        prog = BitnetProgram(model, max_seq=S, chunk=64, kmax=kmax, o_chunk=32, lm_chunk=20)
        rng = np.random.default_rng(99)
        q, sc = quant_rows(rng.normal(0, 1, size=(model.cfg.vocab_size, model.cfg.hidden)).astype(np.float32),
                           prog.cls_fmt)
        prog.cls_words, _ = pack_rows(q, prog.cls_fmt, sc)
        return prog
    prompt, ngen = [1, 7, 20, 5, 9], 16
    truth = prompt + machine(build(), VpuRef()).run(prompt, ngen + kmax)
    prog = build()
    plan = StreamPlan(prog)
    b = Board()
    rb = RBoard.__new__(RBoard)
    rb.p = b.p
    top = max(base + len(w) for base, w in prog.img.items())
    rb.upload(image_to_array(prog.img, top), verbose=False)
    rb.load_program(prog.prog)
    b.p.write(b"Q" + struct.pack("<I", prog.ring_base)[:3] + bytes([prog.ring_log2]))
    assert b.p.read_exact(1, 1.0) == b"q"
    b.p.write(b"V\x01")
    assert b.p.read_exact(1, 1.0) == b"v"
    threading.Thread(target=b.reader, daemon=True).start()
    b.p.write(b"G" + struct.pack("<HH", len(prompt), ngen) + struct.pack(f"<{len(prompt)}H", *prompt))
    def propose(n, k):
        """Drafts for the n tokens so far: the true continuation, 2 right + 1 wrong, or none."""
        if mode == "oracle":
            return truth[n:n + k]
        if mode == "half":
            return (truth[n:n + 2] + [0])[:k]
        return []
    seq, pos, plen, sent, runs, emit_runs, t0 = list(prompt), 0, len(prompt), 0, 0, 0, time.time()
    while len(seq) - plen < ngen:
        drafts = []
        if pos < plen:
            left = plen - pos
            run_toks = seq[pos:pos + min(kmax, left)]
            if left <= kmax:                 # the run that ends the prompt carries drafts too
                drafts = propose(len(seq), kmax - left)[:max(0, S - plen)]
                b.p.write(b"D" + bytes([len(drafts)]) + struct.pack(f"<{len(drafts)}H", *drafts))
                run_toks = seq[pos:plen] + drafts
            batch = len(run_toks)
        else:
            with b.lock:
                while b.runs_done < emit_runs and not b.done:
                    b.lock.wait(0.5)
                new = b.tokens[len(seq) - plen:]
            if not new:
                break
            seq += new
            if len(seq) - plen >= ngen:
                break
            pos = len(seq) - 1
            drafts = propose(len(seq), kmax - 1)[:max(0, S - len(seq))]
            b.p.write(b"D" + bytes([len(drafts)]) + struct.pack(f"<{len(drafts)}H", *drafts))
            batch, run_toks = 1 + len(drafts), [seq[pos]] + drafts
        if pos >= plen or pos + batch >= plen:
            emit_runs += 1
        for seg in plan.segments(pos, run_toks, plen):
            for n, cmd in seg.cmds:
                with b.lock:
                    while sent + n > b.credit + prog.ring_size - 8192:
                        b.lock.wait(0.5)
                b.p.write(cmd)
                sent += n
        runs += 1
        if pos < plen:
            pos += batch
    with b.lock:
        while not b.done:
            b.lock.wait(1.0)
    got = b.tokens[:ngen]
    exp = truth[plen:plen + ngen]
    print(f"drafts {mode}: {'MATCH' if got == exp else 'MISMATCH'}; {ngen} tokens in {runs} runs "
          f"(plain decoding: {1 + (plen - 1) // kmax + ngen}); {sent} ring words; {time.time() - t0:.2f}s")
    if got != exp:
        print("board:", got)
        print("ref  :", exp)


if __name__ == "__main__":
    signal.alarm(600)        # a chip that stops answering fails the test instead of hanging it
    main()
