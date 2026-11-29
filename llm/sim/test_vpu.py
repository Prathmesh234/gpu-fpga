"""Random command-stream test of rtl/vpu.sv against llm/ref/vpu_ref.py (bit exact).

    llm/.venv/bin/python llm/sim/test_vpu.py [--cmds 400] [--runs 3] [--seed 1] [--keep DIR]

Each run: a random SCRATCH image (regions with different value mixes), a
random XBUF image and a stream of random commands (every op, n = 0/1/edge
sizes/long, strides 0/1/2, bswap, exact in-place, wrap-around addresses,
edge-case scalars). llm/sim/tb_vpu.sv executes the stream on the RTL and
snapshots SCRATCH/XBUF after every command; the snapshots and every
reduction/scalar result r are compared with vpu_ref. Also reports the
measured cycles per element and per-command overhead of each op.
Exit status 0 = all bit exact and no protocol errors.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LLM = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(LLM, "ref"))
import fp32  # noqa: E402
import vpu_ref as V  # noqa: E402

SRCS = [os.path.join(HERE, "tb_vpu.sv"), os.path.join(LLM, "rtl", "vpu.sv"),
        os.path.join(LLM, "rtl", "fp32_units.sv"), os.path.join(LLM, "rtl", "fp32_tables.sv")]
SPW, XBB = 8192, 16384
MASK = SPW - 1
F = fp32.bits
EDGE_SCALARS = [0, 0x80000000, 0x00000001, 0x807FFFFF, 0x00800000, 0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000,
                0xFF800000, 0x7FC00000, F(1.0), F(-1.0), F(0.5), F(2.0), F(3.0), F(127.0), F(1e-5),
                F(2.0 ** -70), F(2.0 ** 60), F(1.0 / 288), F(-0.75)]


def f32(x):
    return np.asarray(x, np.float32).view(np.uint32)


def gen_scratch(rng):
    k = SPW // 8
    sgn = lambda m: np.where(rng.random(m) < 0.5, -1.0, 1.0)           # noqa: E731
    parts = [
        f32(rng.standard_normal(k)),                                       # activations
        f32(rng.standard_normal(k) * 4),
        f32(sgn(k) * np.ldexp(rng.uniform(1, 2, k), rng.integers(-40, 41, k))),   # wide range
        f32(sgn(k) * np.ldexp(rng.uniform(1, 2, k), rng.integers(-70, -55, k))),  # products underflow
        f32(sgn(k) * np.ldexp(rng.uniform(1, 2, k), rng.integers(-127, -118, k))),  # sums near 2^-126
        f32(np.concatenate([sgn(k // 2) * rng.integers(0, 300, k // 2) * 0.5,      # ties for rounding
                            sgn(k - k // 2) * (2.0 ** 24 + rng.integers(-5, 6, k - k // 2))])),
        f32(np.where(rng.random(k) < 0.5, rng.uniform(-30, 10, k),              # exp / silu ranges
                     sgn(k) * np.ldexp(1.0, rng.integers(55, 66, k)))),
        rng.integers(0, 1 << 32, k, dtype=np.uint64).astype(np.uint32),     # anything (NaN/Inf/denormal)
    ]
    sp = np.concatenate(parts).astype(np.uint32)
    sp[rng.integers(0, SPW, 200)] = np.array(EDGE_SCALARS, np.uint32)[rng.integers(0, len(EDGE_SCALARS), 200)]
    return sp


def addr_set(base, n, stride, swap=0):
    i = np.arange(n, dtype=np.int64)
    return set((((base + ((i * stride) ^ swap)) & MASK)).tolist())


OPW = {V.ADD: 3, V.SUB: 3, V.MUL: 3, V.MULS: 2, V.ADDS: 2, V.EXPS: 3, V.SILUMUL: 4, V.MULADD: 3,
       V.SUM: 3, V.SUMSQ: 3, V.MAX: 2, V.ABSMAX: 2, V.QUANT8: 3, V.SRSQRT: 2, V.SRECIP: 2,
       V.SMUL: 1, V.SADD: 1}
BINARY = (V.ADD, V.SUB, V.MUL, V.MULADD, V.SILUMUL)


def rand_n(rng):
    u = rng.random()
    if u < 0.3:
        return int(rng.choice([0, 1, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33]))
    if u < 0.93:
        return int(rng.integers(1, 300))
    return int(rng.integers(300, 2500))


def rand_scalar(rng, op):
    u = rng.random()
    if u < 0.2:
        return int(rng.choice(EDGE_SCALARS))
    if op == V.EXPS:
        return F(rng.uniform(-10, 10)) if u < 0.8 else F(rng.uniform(-100, 100))
    if op == V.QUANT8:
        return F(rng.uniform(0.5, 1000) if u < 0.7 else rng.uniform(-50, 50))
    if op == V.SRSQRT and u < 0.7:
        return F(np.ldexp(rng.uniform(1, 2), int(rng.integers(-126, 128))))
    return F(rng.standard_normal() * 10.0 ** rng.integers(-3, 4))


def gen_commands(rng, ncmd):
    ops = list(OPW)
    w = np.array([OPW[o] for o in ops], float)
    out = []
    for _ in range(ncmd):
        op = int(rng.choice(ops, p=w / w.sum()))
        n = rand_n(rng)
        st = lambda: int(rng.choice([0, 1, 2], p=[0.15, 0.6, 0.25]))  # noqa: E731
        ds, as_, bs = st(), st(), st()
        bswap = int(rng.random() < 0.3)
        a, b = int(rng.integers(0, SPW)), int(rng.integers(0, SPW))
        dst = int(rng.integers(0, SPW))
        if op in V.ELEMENTWISE:
            A = addr_set(a, n, as_)
            B = addr_set(b, n, bs, bswap) if op in BINARY else set()
            u = rng.random()
            if u < 0.12 and as_ > 0:
                dst, ds = a, as_                                       # in place on A
                if addr_set(dst, n, ds) & B:                           # must not clobber B
                    dst = None
            elif u < 0.24 and op in BINARY and bs > 0:
                dst, ds = b, bs                                        # in place on B (maybe bswap)
                if addr_set(dst, n, ds) & A:                           # must not clobber A
                    dst = None
            else:
                dst = None
            for _ in range(200):
                if dst is not None:
                    break
                cand = int(rng.integers(0, SPW))
                if not (addr_set(cand, n, ds) & (A | B)):
                    dst = cand
            if dst is None:
                n, dst = 1, (a + 4096) & MASK
                b = (a + 1) & MASK
                as_ = bs = ds = 1
        s, t = rand_scalar(rng, op), rand_scalar(rng, op)
        out.append(dict(op=op, dst=dst, a=a, b=b, n=n, ds=ds, as_=as_, bs=bs, bswap=bswap, s=s, t=t))
    return out


def directed_commands():
    """n = 0 and n = 1 for every op, then every stride combination for a few ops."""
    out = []
    for op in OPW:
        for n in (0, 1):
            out.append(dict(op=op, dst=5000 + op, a=100, b=300, n=n, ds=1, as_=1, bs=1, bswap=0,
                            s=F(1.5), t=F(-0.25)))
    for op in (V.SUM, V.SUMSQ, V.MAX, V.ABSMAX, V.QUANT8):           # maximum length (reads wrap)
        out.append(dict(op=op, dst=8000, a=3, b=0, n=16383, ds=1, as_=1, bs=1, bswap=0, s=F(0.03), t=0))
    for op in (V.ADD, V.SILUMUL, V.MULADD, V.EXPS):                     # long: A=B in one half, D other
        out.append(dict(op=op, dst=4096, a=0, b=0, n=4096, ds=1, as_=1, bs=1, bswap=1, s=F(-0.5), t=0))
    for op in (V.ADD, V.MUL, V.MULADD, V.SILUMUL, V.EXPS, V.SUM, V.SUMSQ, V.MAX, V.QUANT8):
        for ds in (0, 1, 2):
            for as_ in (0, 1, 2):
                for bs in (0, 1, 2):
                    for bswap in (0, 1):
                        out.append(dict(op=op, dst=6000, a=1000, b=2000, n=9, ds=ds, as_=as_, bs=bs,
                                        bswap=bswap, s=F(0.75), t=0))
    return out


def encode(c):
    return ("%02x%04x%04x%04x%04x%x%x%x%x%08x%08x" % (c["op"], c["dst"], c["a"], c["b"], c["n"], c["ds"],
                                                       c["as_"], c["bs"], c["bswap"], c["s"], c["t"]))


def build(work):
    vvp = os.path.join(work, "tb_vpu.vvp")
    subprocess.run(["iverilog", "-g2012", "-o", vvp] + SRCS, check=True)
    return vvp


def run_rtl(vvp, work, sp, xb, cmds, seed):
    for name, data, fmt in (("sp.hex", sp, "%08x"), ("xb.hex", xb, "%02x")):
        with open(os.path.join(work, name), "w") as fh:
            fh.write("\n".join(fmt % v for v in data.tolist()) + "\n")
    with open(os.path.join(work, "cmd.hex"), "w") as fh:
        fh.write("\n".join(encode(c) for c in cmds) + "\n")
    out = os.path.join(work, "out.bin")
    res = subprocess.run(["vvp", "-n", vvp, f"+NCMD={len(cmds)}", f"+SEED={seed}",
                          f"+SP={os.path.join(work, 'sp.hex')}", f"+XB={os.path.join(work, 'xb.hex')}",
                          f"+CMD={os.path.join(work, 'cmd.hex')}", f"+OUT={out}"],
                         check=True, capture_output=True, text=True)
    rec = 2 + SPW + XBB // 4
    raw = np.fromfile(out, dtype="<u4")
    assert raw.size == rec * len(cmds), (raw.size, rec * len(cmds), res.stdout[-2000:])
    raw = raw.reshape(len(cmds), rec)
    return raw[:, 0], raw[:, 1], raw[:, 2:2 + SPW], raw[:, 2 + SPW:].copy().view(np.uint8), res.stdout


def describe(c):
    return (f"{V.OPNAME.get(c['op'], c['op'])} dst={c['dst']} a={c['a']} b={c['b']} n={c['n']} ds={c['ds']} "
            f"as={c['as_']} bs={c['bs']} bswap={c['bswap']} s={c['s']:08x} t={c['t']:08x}")


def check(cmds, sp0, xb0, r_rtl, cyc, sp_rtl, xb_rtl):
    ref = V.VPU(xbuf_bytes=XBB)
    ref.scratch[:] = sp0
    ref.xbuf[:] = xb0
    bad = 0
    for i, c in enumerate(cmds):
        r = ref.run(c["op"], c["dst"], c["a"], c["b"], c["n"], c["ds"], c["as_"], c["bs"], c["bswap"],
                    c["s"], c["t"])
        errs = []
        if int(r_rtl[i]) != (r & 0xFFFFFFFF):
            errs.append(f"r rtl={int(r_rtl[i]):08x} ref={r & 0xFFFFFFFF:08x}")
        d = np.nonzero(sp_rtl[i] != ref.scratch)[0]
        if len(d):
            errs.append(f"{len(d)} scratch words differ, e.g. " + ", ".join(
                f"[{j}] rtl={sp_rtl[i][j]:08x} ref={ref.scratch[j]:08x}" for j in d[:4]))
        d = np.nonzero(xb_rtl[i] != ref.xbuf)[0]
        if len(d):
            errs.append(f"{len(d)} xbuf bytes differ, e.g. " + ", ".join(
                f"[{j}] rtl={xb_rtl[i][j]:02x} ref={ref.xbuf[j]:02x}" for j in d[:4]))
        if errs:
            bad += 1
            print(f"  MISMATCH cmd {i}: {describe(c)}\n    " + "\n    ".join(errs))
            ref.scratch[:] = sp_rtl[i]                       # resynchronise, keep checking
            ref.xbuf[:] = xb_rtl[i]
            if bad >= 8:
                print("  (stopping after 8 mismatching commands)")
                break
    return bad


def timing_table(cmds_all, cyc_all):
    by = defaultdict(list)
    for c, k in zip(cmds_all, cyc_all):
        nn = 1 if c["op"] in V.SCALAR else c["n"]
        by[c["op"]].append((nn, int(k)))
    print("\nmeasured cycles (start pulse to done pulse):")
    print("  op        cycles/element  overhead(n->0)  samples")
    rows = {}
    for op in sorted(by):
        pts = np.array(by[op], float)
        if op in V.SCALAR or len(np.unique(pts[:, 0])) < 2:
            print(f"  {V.OPNAME[op]:8s}  {'-':>14s}  {np.median(pts[:, 1]):14.0f}  {len(pts):7d}")
            rows[op] = (None, float(np.median(pts[:, 1])))
            continue
        big = pts[pts[:, 0] >= 9] if len(np.unique(pts[pts[:, 0] >= 9][:, 0])) >= 2 else pts
        slope, icpt = np.polyfit(big[:, 0], big[:, 1], 1)
        print(f"  {V.OPNAME[op]:8s}  {slope:14.3f}  {icpt:14.1f}  {len(pts):7d}")
        rows[op] = (slope, icpt)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmds", type=int, default=400)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--keep", default=None)
    a = ap.parse_args()
    work = a.keep or tempfile.mkdtemp(prefix="tllm_vpu_")
    os.makedirs(work, exist_ok=True)
    vvp = build(work)
    bad = 0
    proto = 0
    cmds_all, cyc_all = [], []
    nelem = 0
    for run in range(a.runs + 1):
        rng = np.random.default_rng(a.seed + run)
        sp0 = gen_scratch(rng)
        xb0 = rng.integers(0, 256, XBB).astype(np.uint8)
        cmds = directed_commands() if run == 0 else gen_commands(rng, a.cmds)
        r_rtl, cyc, sp_rtl, xb_rtl, log = run_rtl(vvp, work, sp0, xb0, cmds, a.seed + run)
        line = [l for l in log.splitlines() if l.startswith("tb_vpu") or l.startswith("ERR")]
        print("\n".join(line[-6:]))
        if "0 protocol errors" not in log:
            proto += 1
        b = check(cmds, sp0, xb0, r_rtl, cyc, sp_rtl, xb_rtl)
        bad += b
        cmds_all += cmds
        cyc_all += list(cyc)
        nelem += sum(c["n"] for c in cmds)
        kind = "directed" if run == 0 else f"random seed {a.seed + run}"
        print(f"run {run} ({kind}): {len(cmds)} commands, {sum(c['n'] for c in cmds)} elements, "
              f"{b} mismatching commands")
    timing_table(cmds_all, cyc_all)
    if not a.keep:
        shutil.rmtree(work, ignore_errors=True)
    ok = bad == 0 and proto == 0
    print(f"\n{'PASS' if ok else 'FAIL'}: {len(cmds_all)} commands, {nelem} elements, "
          f"{bad} mismatching commands, {proto} runs with protocol errors")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
