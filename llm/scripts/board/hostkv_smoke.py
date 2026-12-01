#!/usr/bin/env python3
"""Board smoke test of long-context mode (host-held KV, docs/long_context.md).

The tiny BitNet-shaped model generates up to position 63 with its K/V on the
host: every run waits for the host ('V 3'), which loads the run's own program
('I') and streams each (layer, head)'s past K/V with the weights, while the
last run's finished positions are read back in the background ('Y', layer by
layer). The tokens must equal plain decoding with the on-board KV cache in the
bit-exact simulator, and every K/V word read back must equal the simulator's
(on a mismatch the first differing position, layer, head and word are printed).

  .venv/bin/python scripts/board/hostkv_smoke.py [half|none|tree|both|all] [--repeat N] [--sync]
     half: drafts of 2 right tokens + 1 wrong one; none: no drafts; tree: tree
     verification ('V 7', docs/speculative.md), batches of 12: a wrong chain
     in slots 1-3 and the right path in slots 9-11 beside it (aligned so that
     the K/V must equal plain decoding's bit for bit, tllm.host.tree); both:
     half and none; all: the three
     --repeat N: N board runs against one reference - a soak test. A marginal
     timing path that nextpnr does not report (multiplier paths are untimed)
     shows up here as occasional mismatches; `make board-soak` runs 10.
     --sync: read back between runs instead ('R'), the chip idle meanwhile
"""
import argparse
import signal
import struct
import sys
import time

import numpy as np

import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # this repo's tllm, not an installed one

from tllm import testing as g  # noqa: E402
from tllm.compiler.bitnet import BitnetProgram, machine  # noqa: E402
from tllm.compiler.common import image_to_array, pack_rows, quant_rows  # noqa: E402
from tllm.host import kvstore  # noqa: E402
from tllm.host.resident import Board as RBoard  # noqa: E402
from tllm.host.stream import Board, StreamPlan, run_hostkv  # noqa: E402
from tllm.iss.vpu import VpuRef  # noqa: E402

S, KMAX = 64, 4
TREE_KMAX = 12                                      # tree mode: alternative slots start at 9
PROMPT = [1, 7, 20, 5, 9, 33, 2, 41, 17, 8, 3]      # two prefill runs, then the run that ends the prompt


def build(model, kmax=KMAX, **kw):
    prog = BitnetProgram(model, max_seq=S, chunk=64, kmax=kmax, o_chunk=32, lm_chunk=20, **kw)
    w = np.random.default_rng(99).normal(0, 1, size=(model.cfg.vocab_size, model.cfg.hidden)).astype(np.float32)
    q, sc = quant_rows(w, prog.cls_fmt)
    prog.cls_words, _ = pack_rows(q, prog.cls_fmt, sc)
    return prog


def board_run(model, mode, truth, sim, overlap=True):
    """One long-context run on the board; returns (ok, summary line). A chip
    that stops answering ends the process (SIGALRM) instead of hanging it."""
    signal.alarm(300)
    stores = []

    class Recording(kvstore.KVStore):                # keeps the board run's store
        def __init__(self, p):
            super().__init__(p)
            stores.append(self)
    prog = build(model, host_kv=True, tree=True, kmax=TREE_KMAX) if mode == "tree" else build(model, host_kv=True)
    plan = StreamPlan(prog)
    b = Board()
    rb = RBoard.__new__(RBoard)                     # reuse its upload
    rb.p = b.p
    top = max(base + len(w) for base, w in prog.img.items())
    rb.upload(image_to_array(prog.img, top), verbose=False)
    b.load_program(prog.program_for(0))
    b.p.write(b"Q" + struct.pack("<I", prog.ring_base)[:3] + bytes([prog.ring_log2]))
    assert b.p.read_exact(1, 1.0) == b"q"
    b.p.write(b"V\x07" if mode == "tree" else b"V\x03")
    assert b.p.read_exact(1, 1.0) == b"v"
    b.start_reader()
    ngen = S - len(PROMPT)
    b.p.write(b"G" + struct.pack("<HH", len(PROMPT), 0xFFFF if mode == "tree" else ngen)   # tree: the host stops
              + struct.pack(f"<{len(PROMPT)}H", *PROMPT))

    runs = []
    propose = (lambda seq, k: (truth[len(seq):len(seq) + 2] + [0])[:k]) if mode == "half" else None

    def tree(seq, k):
        """A wrong chain and the right path beside it, aligned (slots 9-11)."""
        from tllm.host.tree import aligned_layout
        nxt = truth[len(seq):] + [0, 0, 0]
        wrong = [(t + 17) % model.cfg.vocab_size for t in nxt]
        nodes = [(wrong[0], -1), (wrong[1], 0), (wrong[2], 1), (nxt[0], -1), (nxt[1], 3), (nxt[2], 4)]
        out = aligned_layout(nodes, k)
        return out if out is not None else [(nxt[0], -1)][:k]
    saved, kvstore.KVStore = kvstore.KVStore, Recording
    t0 = time.time()
    try:
        out = run_hostkv(b, prog, plan, PROMPT, ngen, propose=propose, on_run=runs.append, overlap=overlap,
                         tree=tree if mode == "tree" else None)
    finally:
        kvstore.KVStore = saved
        b.close()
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
    how = (f"in the background ({sum(r['readback_s'] for r in runs):.1f}s, the stream waited "
           f"{sum(r['kv_wait_s'] for r in runs):.1f}s)" if overlap else f"({sum(r['readback_s'] for r in runs):.1f}s)")
    return ok, (f"drafts {mode}: {'MATCH' if ok else 'MISMATCH (first at token %s)' % first}; {len(out)} tokens "
                f"to position {len(PROMPT) + len(out) - 1} in {len(runs)} runs; {nread} positions read back "
                f"{how}; {dt:.1f}s{kv_diff}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mode", nargs="?", default="half", choices=["half", "none", "tree", "both", "all"])
    ap.add_argument("--repeat", type=int, default=1, help="board runs (a soak test: rare faults show up)")
    ap.add_argument("--sync", action="store_true", help="read back between runs ('R') instead of during them")
    a = ap.parse_args()
    model = g.tiny_model()
    ngen = S - len(PROMPT)
    truth = PROMPT + machine(build(model), VpuRef()).run(PROMPT, ngen + KMAX)
    ref = build(model, host_kv=True)
    sim = kvstore.SimHost(ref)                       # the simulator's K/V, for the comparison
    machine(ref, VpuRef()).run(PROMPT, ngen, host=sim)
    modes = {"both": ["half", "none"], "all": ["half", "none", "tree"]}.get(a.mode, [a.mode])
    fails = 0
    for i in range(a.repeat):
        for mode in modes:
            ok, line = board_run(model, mode, truth, sim, overlap=not a.sync)
            fails += not ok
            print(line, flush=True)
    if a.repeat * len(modes) > 1:
        print(f"{fails} of {a.repeat * len(modes)} runs failed")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
