"""Random + corner-case test of rtl/fp32_units.sv against llm/ref/fp32.py and
llm/ref/vpu_ref.py (bit exact), through llm/sim/tb_fp32.sv under iverilog.

    llm/.venv/bin/python llm/sim/test_fp32.py [--n 1000000] [--runs 4] [--seed 1] [--keep DIR]

Each run feeds n vectors (x, y) to fadd, fmul, itof (x as int32), ftoi8,
exp, recip and rsqrt (x as fp32). Exit status 0 = all bit exact.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LLM = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(LLM, "ref"))
import fp32  # noqa: E402
import vpu_ref  # noqa: E402

SRCS = [os.path.join(HERE, "tb_fp32.sv"), os.path.join(LLM, "rtl", "fp32_units.sv"),
        os.path.join(LLM, "rtl", "fp32_tables.sv")]
SPECIALS = np.array([0x00000000, 0x80000000, 0x00000001, 0x807FFFFF, 0x00400000, 0x00800000, 0x80800000,
                     0x00800001, 0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00000,
                     0x7F800001, 0xFFBFFFFF, 0x3F800000, 0xBF800000, 0x3F000000, 0xBF000000, 0x3FC00000,
                     0x4B000000, 0x4B800000, 0x4F000000, 0xCF000000, 0x42FE0000, 0x42FF0000, 0xC2FF0000,
                     0x7F000000, 0x00FFFFFF, 0x3F7FFFFF, 0x3F800001, 0x7FFFFFFF, 0xFFFFFFFF], np.uint32)


def mk(s, e, m):
    return ((np.asarray(s, np.uint64) << 31) | (np.asarray(e, np.uint64) << 23)
            | np.asarray(m, np.uint64)).astype(np.uint32)


def gen(n, rng):
    """n (x, y) pairs from a mix of categories."""
    def bits(k):
        return rng.integers(0, 1 << 32, k, dtype=np.uint64).astype(np.uint32)

    def sgn(k):
        return rng.integers(0, 2, k)

    def man(k):
        return rng.integers(0, 1 << 23, k)

    def normal(k, lo=1, hi=254):
        return mk(sgn(k), rng.integers(lo, hi + 1, k), man(k))

    cats = []
    k = max(1, n // 12)
    cats.append((bits(k), bits(k)))                                      # anything
    cats.append((normal(k, 100, 154), normal(k, 100, 154)))              # moderate
    x = normal(k, 2, 253)                                                # cancellation
    y = ((x.astype(np.int64) + rng.integers(-4, 5, k)) & 0x7FFFFFFF).astype(np.uint32) | (~x & 0x80000000)
    cats.append((x, y))
    ex = rng.integers(31, 255, k)                                        # alignment edges
    cats.append((mk(sgn(k), ex, man(k)), mk(sgn(k), ex - rng.integers(0, 31, k), man(k))))
    ex = rng.integers(26, 255, k)                                        # ties / half ulps
    mtie = np.where(rng.random(k) < 0.5, 0, rng.integers(0, 4, k))
    cats.append((mk(sgn(k), ex, np.where(rng.random(k) < 0.3, 0, man(k))),
                 mk(sgn(k), ex - rng.integers(23, 27, k), mtie)))
    # fmul near underflow: product exponent around 0 and significand product near 2
    ex = rng.integers(1, 255, k)
    t = rng.integers(-2, 3, k)
    ey = np.clip(127 + t - ex, 1, 254)
    mx = rng.integers(0, 1 << 23, k)
    target = (1 << 47) - rng.integers(0, 1 << 25, k)
    my = np.clip(target // (mx + (1 << 23)) + rng.integers(0, 2, k) - (1 << 23), 0, (1 << 23) - 1)
    my = np.where(rng.random(k) < 0.25, man(k), my)
    cats.append((mk(sgn(k), ex, mx), mk(sgn(k), ey, my)))
    ex = rng.integers(127, 255, k)                                       # fmul near overflow
    cats.append((mk(sgn(k), ex, man(k)), mk(sgn(k), np.clip(127 + rng.integers(125, 130, k) - ex, 1, 254),
                                            man(k))))
    cats.append((SPECIALS[rng.integers(0, len(SPECIALS), k)],            # specials vs anything
                 np.where(rng.random(k) < 0.5, SPECIALS[rng.integers(0, len(SPECIALS), k)], normal(k))))
    iv = np.concatenate([rng.integers(-1000, 1001, k // 4),               # itof
                         (rng.integers(-128, 128, k // 4) << 24) + rng.integers(-3, 4, k // 4),
                         (1 << rng.integers(0, 31, k // 4)) * np.where(rng.random(k // 4) < 0.5, -1, 1)
                         + rng.integers(-2, 3, k // 4),
                         rng.integers(-2 ** 31, 2 ** 31, k - 3 * (k // 4))]).astype(np.int64)
    cats.append(((iv & 0xFFFFFFFF).astype(np.uint32), bits(k)))
    f = np.concatenate([rng.uniform(-200, 200, k // 3),                  # ftoi8 / exp ranges
                        rng.integers(-130, 131, k // 3) + 0.5,
                        rng.uniform(-100, 100, k - 2 * (k // 3))]).astype(np.float32)
    f[: k // 20] = np.float32(127.5) * np.where(rng.random(k // 20) < 0.5, -1, 1)
    cats.append((fp32.f2u(f), bits(k)))
    k3 = k - k // 2 - k // 4
    f = np.concatenate([rng.uniform(-90, 90, k // 2), rng.uniform(-1, 1, k // 4),
                        np.ldexp(rng.uniform(-1, 1, k3), rng.integers(-40, 2, k3))])
    cats.append((fp32.f2u(f.astype(np.float32)), bits(k)))
    rest = n - sum(len(c[0]) for c in cats)
    assert rest >= 0, rest
    cats.append((normal(rest), normal(rest)))
    x = np.concatenate([c[0] for c in cats]).astype(np.uint32)
    y = np.concatenate([c[1] for c in cats]).astype(np.uint32)
    p = rng.permutation(n)
    return x[p], y[p]


def expected(x, y):
    return {
        "fadd": fp32.fadd(x, y),
        "fmul": fp32.fmul(x, y),
        "itof": fp32.itof(x.view(np.int32)),
        "ftoi8": fp32.ftoi8(x).view(np.uint8).astype(np.uint32),
        "exp": vpu_ref.sfu_exp(x),
        "recip": vpu_ref.sfu_recip(x),
        "rsqrt": vpu_ref.sfu_rsqrt(x),
    }


def build(work, nmax):
    vvp = os.path.join(work, "tb_fp32.vvp")
    subprocess.run(["iverilog", "-g2012", f"-DNMAX={nmax}", "-o", vvp] + SRCS, check=True)
    return vvp


def run_once(vvp, work, x, y):
    vec = os.path.join(work, "vec.hex")
    out = os.path.join(work, "out.bin")
    with open(vec, "w") as fh:
        fh.write("\n".join("%08x%08x" % (a, b) for a, b in zip(x.tolist(), y.tolist())))
        fh.write("\n")
    subprocess.run(["vvp", "-n", vvp, f"+N={len(x)}", f"+VEC={vec}", f"+OUT={out}"], check=True,
                   stdout=subprocess.DEVNULL)
    got = np.fromfile(out, dtype="<u4").reshape(len(x), 7)
    return dict(zip(("fadd", "fmul", "itof", "ftoi8", "exp", "recip", "rsqrt"), got.T))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--keep", default=None, help="work directory to keep (default: temporary)")
    a = ap.parse_args()
    work = a.keep or tempfile.mkdtemp(prefix="tllm_fp32_")
    os.makedirs(work, exist_ok=True)
    vvp = build(work, a.n)
    bad = 0
    total = 0
    for r in range(a.runs):
        rng = np.random.default_rng(a.seed + r)
        x, y = gen(a.n, rng)
        t0 = time.time()
        got = run_once(vvp, work, x, y)
        want = expected(x, y)
        total += len(x)
        line = []
        for k in want:
            mism = np.nonzero(got[k] != want[k])[0]
            line.append(f"{k} {len(mism)}")
            bad += len(mism)
            for j in mism[:5]:
                print(f"  MISMATCH {k}: x={x[j]:08x} y={y[j]:08x} rtl={got[k][j]:08x} ref={int(want[k][j]):08x}")
        print(f"run {r} seed {a.seed + r}: {len(x)} vectors in {time.time() - t0:.1f}s; mismatches: "
              + ", ".join(line))
    if not a.keep:
        shutil.rmtree(work, ignore_errors=True)
    print(f"{'PASS' if bad == 0 else 'FAIL'}: {total} vectors x 7 units, {bad} mismatches")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
