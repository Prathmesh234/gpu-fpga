"""Checks of llm/ref/vpu_ref.py and fp32.py against numpy float64 / float32.

    llm/.venv/bin/python llm/ref/test_vpu_ref.py      (exit status 0 = all pass)

Reports max / rms relative errors of the special functions over their normal
range and checks the documented edge cases, table reproducibility and the
fp32 ops against numpy.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fp32  # noqa: E402
import vpu_ref as V  # noqa: E402

rng = np.random.default_rng(1)
FAILS = []


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        print("FAIL:", msg)


def f32bits(x):
    return np.asarray(x, np.float32).view(np.uint32)


def relerr(got_bits, exact):
    got = fp32.u2f(got_bits).astype(np.float64)
    return np.abs(got - exact) / np.abs(exact)


def report(name, err, limit):
    mx, rms = float(np.max(err)), float(np.sqrt(np.mean(err ** 2)))
    print(f"{name:28s} max rel err {mx:.3e}  rms {rms:.3e}  ({len(err)} points)")
    check(mx <= limit, f"{name}: max rel err {mx:.3e} > {limit:.1e}")
    return mx


def test_tables():
    tabs = V.gen_tables()
    words = V.table_words(tabs)
    loaded = V.tables()
    for n in V.TABLE_NAMES:
        check(np.array_equal(tabs[n][0], loaded[n][0]) and np.array_equal(tabs[n][1], loaded[n][1]),
              f"table {n}: regenerated != {V.TABLE_FILE}")
    sv = open(V.ROM_SV).read()
    for n in V.TABLE_NAMES:
        for i in (0, 1, 255, 256, 511):
            check(f"t_{n}[{i}] = 36'h{int(words[n][i]):09x};" in sv, f"{V.ROM_SV} entry {n}[{i}] stale")
    for n in V.TABLE_NAMES:
        print(f"table {n}: fit bound {tabs[n][2]:.1f} x 2^-26, C1 max {int(tabs[n][1].max())}")


def test_exp():
    xs = [rng.uniform(-87.3, 88.7, 400000),               # whole normal-output range
          rng.uniform(-20, 0, 200000),                    # softmax range
          rng.uniform(-1, 1, 100000),
          np.ldexp(rng.uniform(-1, 1, 100000), rng.integers(-40, 0, 100000))]
    x = np.concatenate(xs).astype(np.float32)
    got = V.sfu_exp(f32bits(x))
    ex = np.exp(x.astype(np.float64))
    ok = (ex > 2.0 ** -126) & (ex < 2.0 ** 128 * (1 - 2 ** -25))
    report("exp  (x in [-87.3, 88.7])", relerr(got[ok], ex[ok]), 2e-6)
    sm = (x <= 0) & (x >= -20)
    report("exp  (softmax, x in [-20,0])", relerr(got[sm], ex[sm]), 1.5e-6)
    edge = {0.0: 1.0, -0.0: 1.0, 1e-30: 1.0, -1e-30: 1.0, float("-inf"): 0.0, float("inf"): float("inf"),
            -87.0: None, -88.0: 0.0, -104.0: 0.0, -1000.0: 0.0, 89.0: float("inf"), 1000.0: float("inf")}
    for xv, want in edge.items():
        g = float(fp32.u2f(V.sfu_exp(f32bits(xv))))
        if want is None:
            check(abs(g - np.exp(xv)) / np.exp(xv) < 2e-6, f"exp({xv}) = {g}")
        else:
            check(g == want and np.signbit(g) == np.signbit(want), f"exp({xv}) = {g}, want {want}")
    check(int(V.sfu_exp(0x7FC00001)) == 0x7FC00000, "exp(NaN) != NaN")
    check(int(V.sfu_exp(0x00000005)) == 0x3F800000, "exp(denormal) != 1")
    # exp of exact integers*ln2 neighbourhood: results must be normal and positive
    g = V.sfu_exp(f32bits(np.linspace(-87.5, -87.0, 20001)))
    e = (g >> 23) & 0xFF
    check(np.all((e >= 1) | (g == 0)) and np.all((g >> 31) == 0), "exp near underflow not FTZ-clean")


def test_recip_rsqrt():
    x = np.ldexp(rng.uniform(1, 2, 600000), rng.integers(-125, 126, 600000)).astype(np.float32)
    x = np.concatenate([x, np.float32(1) + np.arange(1, 5000, dtype=np.float32) * np.float32(2 ** -23),
                        np.float32(2) - np.arange(1, 5000, dtype=np.float32) * np.float32(2 ** -22)])
    x = x * np.where(rng.random(len(x)) < 0.5, -1, 1).astype(np.float32)
    got = V.sfu_recip(f32bits(x))
    ex = 1.0 / x.astype(np.float64)
    ok = np.abs(ex) >= 2.0 ** -126
    report("recip (normal range)", relerr(got[ok], ex[ok]), 2e-6)
    ax = np.abs(x)
    got = V.sfu_rsqrt(f32bits(ax))
    report("rsqrt (normal range)", relerr(got, 1.0 / np.sqrt(ax.astype(np.float64))), 2e-6)
    for v, want in {1.0: 1.0, 2.0: 0.5, 0.5: 2.0, -4.0: -0.25, 2.0 ** 126: 2.0 ** -126}.items():
        check(float(fp32.u2f(V.sfu_recip(f32bits(v)))) == want, f"recip({v}) not exact")
    check(int(V.sfu_recip(0)) == 0x7F000000 and int(V.sfu_recip(0x80000000)) == 0xFF000000, "recip(+-0)")
    check(int(V.sfu_recip(0x00000123)) == 0x7F000000, "recip(denormal) != 2^127")
    check(int(V.sfu_recip(0x7F800000)) == 0 and int(V.sfu_recip(0xFF800000)) == 0x80000000, "recip(+-inf)")
    check(int(V.sfu_recip(f32bits(2.0 ** 127))) == 0, "recip(2^127) not flushed")
    check(int(V.sfu_recip(0x7F7FFFFF)) == 0, "recip(max) not flushed")
    check(int(V.sfu_recip(0x7FC00000)) == 0x7FC00000, "recip(NaN)")
    for v, want in {1.0: 1.0, 4.0: 0.5, 0.25: 2.0, 2.0 ** -126: 2.0 ** 63, 2.0 ** 126: 2.0 ** -63}.items():
        check(float(fp32.u2f(V.sfu_rsqrt(f32bits(v)))) == want, f"rsqrt({v}) not exact")
    g0 = float(fp32.u2f(V.sfu_rsqrt(0)))
    check(abs(g0 / (np.sqrt(2) * 2.0 ** 63) - 1) < 2e-6 and V.sfu_rsqrt(0) == V.sfu_rsqrt(0x80000000),
          f"rsqrt(+-0) = {g0}")
    check(int(V.sfu_rsqrt(0x7F800000)) == 0, "rsqrt(inf) != 0")
    for bad in (f32bits(-1.0), 0xFF800000, 0x7FC00000, f32bits(-1e-30)):
        check(int(V.sfu_rsqrt(bad)) == 0x7FC00000, f"rsqrt({bad:#x}) != NaN")


def test_silu():
    x = np.concatenate([rng.uniform(-20, 20, 300000), rng.uniform(-4, 4, 100000)]).astype(np.float32)
    got = V.silu(f32bits(x))
    x64 = x.astype(np.float64)
    ex = x64 / (1.0 + np.exp(-x64))
    ok = np.abs(ex) > 1e-30
    report("silu  (x in [-20, 20])", relerr(got[ok], ex[ok]), 5e-6)
    sig = fp32.u2f(V.sfu_recip(fp32.fadd(fp32.ONE, V.sfu_exp(f32bits(x) ^ fp32.SIGN)))).astype(np.float64)
    report("sigmoid (x in [-20, 20])", np.abs(sig - 1 / (1 + np.exp(-x64))) * (1 + np.exp(-x64)), 3e-6)
    for v, want in {0.0: 0.0, -200.0: -0.0, 200.0: 200.0}.items():
        g = float(fp32.u2f(V.silu(f32bits(v))))
        check(g == want and np.signbit(g) == np.signbit(want), f"silu({v}) = {g}")


def test_fp32_ops():
    n = 400000
    a = rng.integers(0, 2 ** 32, n, dtype=np.uint64).astype(np.uint32)
    b = rng.integers(0, 2 ** 32, n, dtype=np.uint64).astype(np.uint32)
    # numpy float32 arithmetic on FTZ'd inputs: identical except FTZ / NaN canon / fmul corner
    fa, fb = fp32.ftz(a).view(np.float32), fp32.ftz(b).view(np.float32)
    with np.errstate(all="ignore"):
        s32 = fp32.canon(fp32.ftz((fa + fb).view(np.uint32)))
        p32 = fp32.canon(fp32.ftz((fa * fb).view(np.uint32)))
    check(np.array_equal(fp32.fadd(a, b), s32), "fadd != numpy float32 add (+FTZ)")
    pm = fp32.fmul(a, b)
    diff = pm != p32
    # the only allowed difference: products rounding to the min normal at 24 bits
    check(np.all(((pm[diff] & 0x7FFFFFFF) == 0x00800000) | ((p32[diff] & 0x7FFFFFFF) == 0x00800000)),
          "fmul differs from numpy outside the FTZ corner")
    # FTZ corner of fmul: significand product P = Mx*My (Mx, My in [2^23, 2^24)), product
    # exponent -127. Rounds up to 2^-126 iff P >= 2^47 - 2^22 (24-bit RNE, unbounded
    # exponent); IEEE-then-flush would also round up P in [2^47 - 2^23, 2^47 - 2^22).
    ncase = [0, 0]
    for mx in rng.integers(2 ** 23, 2 ** 24, 2000):
        mx = int(mx)
        for lo, want_up in ((2 ** 47 - 2 ** 22, True), (2 ** 47 - 2 ** 23, False)):
            my = -(-lo // mx)
            P = mx * my
            if my >= 2 ** 24 or P >= 2 ** 47 or (not want_up and P >= 2 ** 47 - 2 ** 22):
                continue
            x = np.uint32(((127 - 63) << 23) | (mx - 2 ** 23))     # Mx * 2^-23 * 2^-63
            y = np.uint32(((127 - 64) << 23) | (my - 2 ** 23))     # My * 2^-23 * 2^-64
            for sx in (0, 1):
                g = int(fp32.fmul(x | np.uint32(sx << 31), y))
                want = (sx << 31) | (0x00800000 if want_up else 0)
                check(g == want, f"fmul FTZ corner Mx={mx} My={my}: {g:#x} want {want:#x}")
            ncase[want_up] += 1
    check(min(ncase) > 100, f"too few FTZ corner cases {ncase}")
    # signs of zeros and NaN canonicalisation
    pz, nz, inf = 0x00000000, 0x80000000, 0x7F800000
    check(int(fp32.fadd(nz, nz)) == nz and int(fp32.fadd(pz, nz)) == pz, "fadd zero signs")
    check(int(fp32.fadd(f32bits(1.5), f32bits(-1.5))) == pz, "x + -x != +0")
    check(int(fp32.fadd(inf, inf | 0x80000000)) == 0x7FC00000, "inf - inf != qnan")
    check(int(fp32.fmul(inf, nz)) == 0x7FC00000, "inf * 0 != qnan")
    check(int(fp32.fadd(f32bits(1.5 * 2.0 ** -126), f32bits(-1.25 * 2.0 ** -126))) == pz, "tiny sum")
    check(int(fp32.fadd(f32bits(-1.5 * 2.0 ** -126), f32bits(1.25 * 2.0 ** -126))) == nz, "tiny sum sign")
    # itof
    iv = np.concatenate([rng.integers(-2 ** 31, 2 ** 31, 100000), [0, 1, -1, 2 ** 31 - 1, -2 ** 31,
                                                                  2 ** 24 + 1, 2 ** 24 + 3, -(2 ** 25 + 2)]])
    check(np.array_equal(fp32.itof(iv), iv.astype(np.int32).astype(np.float32).view(np.uint32)), "itof")
    # ftoi8
    v = np.array([0.5, 1.5, 2.5, -0.5, -1.5, 126.5, 127.49, 127.5, 300, -300, -126.5, 1e-40], np.float32)
    want = np.array([0, 2, 2, 0, -2, 126, 127, 127, 127, -127, -126, 0])
    check(np.array_equal(fp32.ftoi8(f32bits(v)), want), f"ftoi8 {fp32.ftoi8(f32bits(v))}")
    check(list(fp32.ftoi8([0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00000])) == [127, -127, 0, 0],
          "ftoi8 inf/nan")


def test_reductions():
    x = rng.standard_normal(5000).astype(np.float32)
    r = fp32.val(V.reduce_sum(f32bits(x)))
    check(abs(r - x.astype(np.float64).sum()) < 1e-4 * np.abs(x).sum(), "reduce_sum accuracy")
    check(V.reduce_sum(np.zeros(0, np.uint32)) == 0x80000000, "empty sum != -0")
    check(V.reduce_sum(np.array([0x80000000], np.uint32)) == 0x80000000, "sum(-0) != -0")
    check(V.reduce_max(f32bits([-0.0, 0.0])) == 0 and V.reduce_max(f32bits([-3.0, -0.0])) == 0x80000000,
          "max zero ordering")
    check(V.reduce_max(np.zeros(0, np.uint32)) == V.NEG_INF, "empty max")
    check(V.reduce_absmax(f32bits([-3.0, 2.0, 1e-40])) == fp32.bits(3.0), "absmax")
    vpu = V.VPU()
    vpu.scratch[:8] = f32bits(np.arange(8) + 1.0)
    check(vpu.run(V.SUM, a=0, n=8) == fp32.bits(36.0), "VPU SUM")
    vpu.run(V.QUANT8, dst=5, a=0, n=8, s=fp32.bits(20.0))
    check(list(vpu.xbuf[5:13].view(np.int8)) == [20, 40, 60, 80, 100, 120, 127, 127], "VPU QUANT8")


if __name__ == "__main__":
    for f in (test_tables, test_fp32_ops, test_exp, test_recip_rsqrt, test_silu, test_reductions):
        f()
    print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILURES")
    sys.exit(1 if FAILS else 0)
