#!/usr/bin/env python3
"""On-board unit tests: one chip operation at a time, bit-exact against the
instruction-set simulator.

Each test is a tiny program - load inputs from SDRAM, run one VPU / MXU / DMA
operation, store the result back to SDRAM - executed both by the simulator
(tllm/iss/, with the bit-exact VPU model) and by the chip on the board (inputs
written with 'W', the program loaded with 'I', one run with 'G', results read
back with 'R'). Any difference names the unit that is broken - the tool for
bring-up of a new clock frequency or a changed unit, where the full model
only says "wrong token".

    .venv/bin/python scripts/board/unit_ops.py [--only PATTERN] [--seed N] [--n N]
"""
import argparse
import sys

import numpy as np

import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # this repo's tllm, not an installed one

from tllm import isa  # noqa: E402
from tllm.compiler.common import pack_rows  # noqa: E402
from tllm.host.resident import Board  # noqa: E402
from tllm.iss.machine import Machine  # noqa: E402
from tllm.iss.vpu import VpuRef  # noqa: E402

# SDRAM word addresses used by the tests
IN_A, IN_B, IN_M, OUT = 0x01000, 0x03000, 0x08000, 0x40000
# scratch word addresses
SA, SB, SD, SX = 0, 1024, 2048, 4096
V = isa.VOPS


def f32(x):
    return np.asarray(x, dtype=np.float32).view(np.uint32)


def vop(name, dst=SD, a=SA, b=SB, n=1, s=0, t=0, r=0, ds=1, as_=1, bs=1, bswap=0):
    return isa.encode(isa.OP_VOP, vop=V[name], dst=dst, a=a, b=b, n=n, s=s, t=t, r=r,
                      ds=ds, **{"as": as_}, bs=bs, bswap=bswap)


def dma(mode, base, local, n, **kw):
    return isa.encode(isa.OP_DMA, mode=mode, base=base, local=local, n=n, **kw)


def sets(r, value_bits):
    return isa.encode(isa.OP_SETS, r=r, imm=int(value_bits))


END = isa.encode(isa.OP_END)


class Test:
    def __init__(self, name, prog, inputs, out_words, token=False):
        self.name, self.prog, self.inputs, self.out_words, self.token = name, prog + [END], inputs, out_words, token


def tests(rng, n):
    out = []
    a = rng.normal(0, 2, n).astype(np.float32)
    b = rng.normal(0, 2, n).astype(np.float32)
    edge = np.array([0.0, -0.0, 1e-40, -1e-40, 1e30, -1e30, 1.0, -1.0, 0.5, 3.4e38, 1.1754944e-38, 2.0 ** -126 * 0.999],
                    dtype=np.float32)
    a[:len(edge)] = edge
    s1, s2 = np.float32(rng.normal(0, 2)), np.float32(rng.normal(0, 2))
    ins = {IN_A: f32(a), IN_B: f32(b)}
    load = [dma(isa.DMA_LOAD, IN_A, SA, n), dma(isa.DMA_LOAD, IN_B, SB, n), sets(1, f32(s1)), sets(2, f32(s2))]
    store = [dma(isa.DMA_STORE, OUT, SD, n)]
    # elementwise ops, unit strides
    for name in ("ADD", "SUB", "MUL", "MULS", "ADDS", "MULADD", "SILUMUL"):
        out.append(Test(f"vpu {name}", load + [vop(name, n=n, s=1, t=2)] + store, ins, n))
    # EXPS on a range where exp does not overflow
    e = rng.uniform(-20, 5, n).astype(np.float32)
    out.append(Test("vpu EXPS", [dma(isa.DMA_LOAD, IN_A, SA, n), sets(1, f32(np.float32(1.5))),
                                 vop("EXPS", n=n, s=1)] + store, {IN_A: f32(e)}, n))
    # strides: broadcast B, stride-2 A, swapped pairs of B (RoPE)
    out.append(Test("vpu ADD bs=0", load + [vop("ADD", n=n, bs=0)] + store, ins, n))
    out.append(Test("vpu MUL as=2", load + [vop("MUL", n=n // 2, as_=2)] + [dma(isa.DMA_STORE, OUT, SD, n // 2)],
                    ins, n // 2))
    out.append(Test("vpu MUL bswap", load + [vop("MUL", n=n, bswap=1)] + store, ins, n))
    # reductions -> a scalar register -> SDRAM (DMA SREG)
    for name in ("SUM", "SUMSQ", "MAX", "ABSMAX"):
        out.append(Test(f"vpu {name}", load + [vop(name, n=n, r=5), dma(isa.DMA_SREG, OUT, 0, 1, sreg=5)], ins, 1))
    # scalar ops
    pos = np.float32(abs(s1) + 0.1)
    for name, s, t in (("SRSQRT", 3, 0), ("SRECIP", 1, 0), ("SMUL", 1, 2), ("SADD", 1, 2)):
        out.append(Test(f"vpu {name}", load + [sets(3, f32(pos)), vop(name, s=s, t=t, r=5),
                                               dma(isa.DMA_SREG, OUT, 0, 1, sreg=5)], ins, 1))
    # QUANT8 -> XBUF, dumped with DMA XROW ([scale word][n bytes])
    qs = np.float32(127.0 / np.max(np.abs(b)))
    out.append(Test("vpu QUANT8", [dma(isa.DMA_LOAD, IN_B, SB, n), sets(1, f32(qs)),
                                   vop("QUANT8", dst=0, a=SB, n=n, s=1),
                                   dma(isa.DMA_XROW, OUT, 0, n, sreg=1)], {IN_B: f32(b)}, 1 + (n + 3) // 4))
    # MXU: x quantized into XBUF, matrix with fp32 row headers, all formats, store and argmax
    rows = 37
    xq = [dma(isa.DMA_LOAD, IN_B, SB, n), sets(1, f32(qs)), vop("QUANT8", dst=0, a=SB, n=n, s=1),
          sets(4, f32(np.float32(1.0) / qs))]
    for fmt, lo, hi in ((isa.FMT_I8, -127, 128), (isa.FMT_I4, -8, 8), (isa.FMT_T2, -1, 2)):
        q = rng.integers(lo, hi, size=(rows, n))
        sc = rng.uniform(0.01, 0.1, rows).astype(np.float32)
        words, nw = pack_rows(q, fmt, sc)
        mx = isa.encode(isa.OP_MXU, base=IN_M, rows=rows, rwords=nw, fmt=fmt, hdr=1, scale=4, xbase=0, out=SX)
        fmt_name = {isa.FMT_I8: "int8", isa.FMT_I4: "int4", isa.FMT_T2: "ternary"}[fmt]
        inp = {IN_B: f32(b), IN_M: words}
        out.append(Test(f"mxu {fmt_name}", xq + [mx, dma(isa.DMA_STORE, OUT, SX, rows)], inp, rows))
        am = isa.encode(isa.OP_MXU, base=IN_M, rows=rows, rwords=nw, fmt=fmt, hdr=1, scale=4, xbase=0, out=SX,
                        argmax=1)
        out.append(Test(f"mxu {fmt_name} argmax", xq + [am], inp, 0, token=True))
    # DMA DEQ (embedding lookup through the MXU's post stage)
    for fmt, lo, hi in ((isa.FMT_I8, -127, 128), (isa.FMT_I4, -8, 8)):
        q = rng.integers(lo, hi, size=(1, n))
        words, _ = pack_rows(q, fmt, np.array([0.0371], dtype=np.float32))
        out.append(Test(f"dma DEQ {'int8' if fmt == isa.FMT_I8 else 'int4'}",
                        [dma(isa.DMA_DEQ, IN_M, SD, n, fmt=fmt)] + store, {IN_M: words}, n))
    return out


def run_iss(t):
    m = Machine(VpuRef())
    for addr, w in t.inputs.items():
        m.sdram[addr:addr + len(w)] = w
    m.imem = t.prog
    tok = m.run([1], 1)
    return m.sdram[OUT:OUT + t.out_words].copy(), tok


def run_board(b, t):
    for addr, w in t.inputs.items():
        b.write(addr, np.asarray(w, dtype=np.uint32))
    b.write(OUT, np.zeros(max(t.out_words, 1), dtype=np.uint32))
    b.load_program(t.prog)
    tok, _, _ = b.generate([1], 1, timeout=10)
    return (b.read(OUT, t.out_words) if t.out_words else np.zeros(0, np.uint32)), tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="run tests whose name contains this")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n", type=int, default=300, help="vector length")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    ts = [t for t in tests(rng, a.n) if a.only is None or a.only in t.name]
    b = Board()
    fails = 0
    for t in ts:
        exp, etok = run_iss(t)
        got, gtok = run_board(b, t)
        bad = np.nonzero(got != exp)[0]
        ok = len(bad) == 0 and (not t.token or gtok[:1] == etok[:1])
        fails += not ok
        detail = ""
        if len(bad):
            i = bad[0]
            detail = f"  {len(bad)}/{len(exp)} words differ, first [{i}] got {got[i]:08x} exp {exp[i]:08x}"
        if t.token and gtok[:1] != etok[:1]:
            detail += f"  token got {gtok[:1]} exp {etok[:1]}"
        print(f"{'PASS' if ok else 'FAIL'}  {t.name}{detail}", flush=True)
    print(f"{len(ts) - fails}/{len(ts)} bit-exact")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
