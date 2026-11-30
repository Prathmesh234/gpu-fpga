#!/usr/bin/env python3
"""Board smoke test of long-context mode (host-held KV, docs/long_context.md).

The tiny BitNet-shaped model generates up to position 63 with its K/V on the
host: every run waits for the host ('V 3'), which reads the finished
positions' K/V back ('R'), loads the run's own program ('I') and streams each
(layer, head)'s past K/V with the weights. The tokens must equal plain
decoding with the on-board KV cache in the bit-exact simulator, and every K/V
word read back must equal the simulator's (on a mismatch the first differing
position, layer, head and word are printed).

  .venv/bin/python scripts/board/hostkv_smoke.py [half|none|both] [--repeat N]
     half: drafts of 2 right tokens + 1 wrong one; none: no drafts
     --repeat N: N board runs against one reference - a soak test. A marginal
     timing path that nextpnr does not report (multiplier paths are untimed)
     shows up here as occasional mismatches; `make board-soak` runs 10.
"""
import argparse
import signal
import struct
import sys
import threading
import time

import numpy as np

from tllm import testing as g
from tllm.compiler.bitnet import BitnetProgram, machine
from tllm.compiler.common import image_to_array, pack_rows, quant_rows
from tllm.host import kvstore
from tllm.host.resident import Board as RBoard
from tllm.host.stream import Board, StreamPlan, run_hostkv
from tllm.iss.vpu import VpuRef

S, KMAX = 64, 4
PROMPT = [1, 7, 20, 5, 9, 33, 2, 41, 17, 8, 3]      # two prefill runs, then the run that ends the prompt


def build(model, **kw):
    prog = BitnetProgram(model, max_seq=S, chunk=64, kmax=KMAX, o_chunk=32, lm_chunk=20, **kw)
    w = np.random.default_rng(99).normal(0, 1, size=(model.cfg.vocab_size, model.cfg.hidden)).astype(np.float32)
    q, sc = quant_rows(w, prog.cls_fmt)
    prog.cls_words, _ = pack_rows(q, prog.cls_fmt, sc)
    return prog


def board_run(model, mode, truth, sim):
    """One long-context run on the board; returns (ok, summary line). A chip
    that stops answering ends the process (SIGALRM) instead of hanging it."""
    signal.alarm(300)
    stores = []

    class Recording(kvstore.KVStore):                # keeps the board run's store
        def __init__(self, p):
            super().__init__(p)
            stores.append(self)
    prog = build(model, host_kv=True)
    plan = StreamPlan(prog)
    b = Board()
    rb = RBoard.__new__(RBoard)                     # reuse its upload
    rb.p = b.p
    top = max(base + len(w) for base, w in prog.img.items())
    rb.upload(image_to_array(prog.img, top), verbose=False)
    b.load_program(prog.program_for(0))
    b.p.write(b"Q" + struct.pack("<I", prog.ring_base)[:3] + bytes([prog.ring_log2]))
    assert b.p.read_exact(1, 1.0) == b"q"
    b.p.write(b"V\x03")
    assert b.p.read_exact(1, 1.0) == b"v"
    threading.Thread(target=b.reader, daemon=True).start()
    ngen = S - len(PROMPT)
    b.p.write(b"G" + struct.pack("<HH", len(PROMPT), ngen) + struct.pack(f"<{len(PROMPT)}H", *PROMPT))

    runs = []
    propose = (lambda seq, k: (truth[len(seq):len(seq) + 2] + [0])[:k]) if mode == "half" else None
    saved, kvstore.KVStore = kvstore.KVStore, Recording
    t0 = time.time()
    try:
        out = run_hostkv(b, prog, plan, PROMPT, ngen, propose=propose, on_run=runs.append)
    finally:
        kvstore.KVStore = saved
        b.done = True
        b.p.close()
    dt = time.time() - t0
    ok = out == truth[len(PROMPT):len(PROMPT) + ngen]
    first = next((i for i, (x, y) in enumerate(zip(out, truth[len(PROMPT):])) if x != y), None)
    nread = sum(r["positions_read"] for r in runs)
    kv = stores[0]
    kv_diff = ""
    for q in range(kv.n):
        for name, A, B in (("K", kv.k, sim.kv.k), ("V", kv.v, sim.kv.v)):
            if not kv_diff and not np.array_equal(A[q], B[q]):
                L, H, w = (int(x[0]) for x in np.nonzero(A[q] != B[q]))
                run = next(r for r in runs if r["pos"] <= q < r["pos"] + r["positions_read"])
                where = sorted({(nm, int(l), int(h)) for nm, X, Y in (("K", kv.k, sim.kv.k), ("V", kv.v, sim.kv.v))
                                for l, h, _ in zip(*np.nonzero(X[q] != Y[q]))})
                kv_diff = (f"; first K/V difference: position {q} (run {run['run']}), {name} layer {L} head {H} "
                           f"word {w}: board {A[q, L, H, w]:08x} sim {B[q, L, H, w]:08x}; differing (K/V, layer, "
                           f"head) there: {where}")
    ok = ok and not kv_diff
    return ok, (f"drafts {mode}: {'MATCH' if ok else 'MISMATCH (first at token %s)' % first}; {len(out)} tokens "
                f"to position {len(PROMPT) + len(out) - 1} in {len(runs)} runs; {nread} positions read back "
                f"({sum(r['readback_s'] for r in runs):.1f}s); {dt:.1f}s{kv_diff}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mode", nargs="?", default="half", choices=["half", "none", "both"])
    ap.add_argument("--repeat", type=int, default=1, help="board runs (a soak test: rare faults show up)")
    a = ap.parse_args()
    model = g.tiny_model()
    ngen = S - len(PROMPT)
    truth = PROMPT + machine(build(model), VpuRef()).run(PROMPT, ngen + KMAX)
    ref = build(model, host_kv=True)
    sim = kvstore.SimHost(ref)                       # the simulator's K/V, for the comparison
    machine(ref, VpuRef()).run(PROMPT, ngen, host=sim)
    modes = ["half", "none"] if a.mode == "both" else [a.mode]
    fails = 0
    for i in range(a.repeat):
        for mode in modes:
            ok, line = board_run(model, mode, truth, sim)
            fails += not ok
            print(line, flush=True)
    if a.repeat * len(modes) > 1:
        print(f"{fails} of {a.repeat * len(modes)} runs failed")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
