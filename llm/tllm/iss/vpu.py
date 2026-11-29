"""Bit-exact model of the TLLM VPU (hw/rtl/vpu/vpu.sv), the definition of its numerics.

Data are uint32 fp32 bit patterns; fadd/fmul/ftoi8 are the hardware ops from
fp32.py (RNE, FTZ, canonical NaN). This file defines the special functions
and the command semantics that docs/architecture.md leaves to the VPU.

Special functions (all inputs FTZ'd; results always normal, +-0, +-Inf or NaN)
------------------------------------------------------------------------------
Shared core: a 512-entry table per function, entry = C1[11:0] : C0[23:0]
(36 bits, one BSRAM each), and a 17-bit segment fraction T:
    Z  = 4*C0 + ((C1*T) >> 11)                    (units of 2^-26, Z < 2^26)
    y  = 2^26 + Z  (exp)   or   2^27 - Z (recip, rsqrt)        y in [2^26, 2^27]
    S  = (y + 4) >> 3        24-bit significand incl. hidden bit; S == 2^24
                             (y rounded up to 2.0) -> mantissa 0, exponent + 1
The tables hold an increasing function h on each segment (h(0) = 0 at the
start of the first segment, so exact powers give exact results):
    exp   : h(u) = 2^u - 1,            u = f in [0, 1),   512 segments
    recip : h(u) = 2 - 2/(1+u),        u = m in [0, 1),   512 segments
    rsqrt : h(u) = 2 - 2/sqrt(v),      v = 1+u (even E) or 2(1+u) (odd E),
                                       256 segments each
Entries are a minimax fit (exact Decimal arithmetic, see gen_tables) of
Z(t) to h on each segment, the first segment anchored at 0.

exp(x):  L = round(log2(e) * 2^26) = 96817625 (27 bits); M = 1.m (24 bits,
    0 for x = +-0); P = M*L; for 100 <= e <= 133: Y = (P >> 17) >> (133 - e)
    (|x|*log2e with 26 fraction bits, truncated), e < 100: Y = 0,
    e >= 134 (|x| >= 128, also Inf): result +Inf (x > 0) / +0 (x < 0).
    Ys = x < 0 ? -Y : Y; n = Ys >> 26 (floor); f = Ys mod 2^26;
    index = f >> 17, T = f & 0x1FFFF; exponent = n + 127 (+1 on S carry);
    exponent <= 0 -> +0, >= 255 -> +Inf. NaN -> NaN.
recip(x): index = m >> 14, T = (m & 0x3FFF) << 3, exponent = 253 - e (+carry),
    sign kept, exponent <= 0 -> +-0. recip(+-0) = +-2^127, recip(+-Inf) = +-0.
rsqrt(x): E = e - 127 odd (e even) uses the upper half: index = odd*256 +
    (m >> 15), T = (m & 0x7FFF) << 2, exponent = ((380 - e) >> 1) (+carry).
    rsqrt(+-0) = sqrt(2) * 2^63 (large finite), rsqrt(+Inf) = +0,
    rsqrt(x < 0) = NaN (x = -0 counts as 0).
sigmoid / silu (SILUMUL only):
    silu(A) = fmul(A, recip(fadd(1.0, exp(-A))));   D = fmul(silu(A), B)

Commands (docs/architecture.md "VPU commands"), element i < n:
------------------------------------------------------
    A[i] = SP[(a + i*as) mod 2^13],  B[i] = SP[(b + ((i*bs) ^ bswap)) mod 2^13],
    D[i] -> SP[(dst + i*ds) mod 2^13];  QUANT8 writes XBUF byte (dst + i)
    (ds ignored), byte address mod the XBUF size (RTL: 14 bits).
    All operands are read before any result is written (vector semantics). The
    RTL matches this whenever dst does not overlap a/b, or overlaps one of them
    exactly (same base and stride, in-place, with or without bswap).
    Duplicate destinations (ds = 0): the last element wins.
    ADD fadd(A,B)  SUB fsub(A,B)  MUL fmul(A,B)  MULS fmul(A,s)  ADDS fadd(A,s)
    EXPS exp(fsub(A,s))  SILUMUL silu(A)*B as above  MULADD fadd(fmul(A,s),B)
    QUANT8 ftoi8(fmul(A,s))
Reductions (r = result bits):
    SUM / SUMSQ: NACC = 8 interleaved partial sums, each a sequential fadd
      chain in index order starting from -0:  p[j] = (...((-0 + X[j]) +
      X[j+8]) + ...), X = A (SUM) or fmul(A,A) (SUMSQ); then
      r = (((((((p0 + p1) + p2) + p3) + p4) + p5) + p6) + p7).  n = 0 -> -0.
    MAX: total order on FTZ'd bit patterns (-0 < +0; a NaN sorts by its sign
      beyond the infinities), start value -Inf. ABSMAX: max |FTZ(A)|, start +0.
Scalar ops: SRSQRT rsqrt(s), SRECIP recip(s), SMUL fmul(s,t), SADD fadd(s,t).
Elementwise ops (and unknown opcodes) return r = 0.
"""
from tllm import paths
import functools
import os
import sys
from decimal import Decimal, localcontext, ROUND_HALF_EVEN

import numpy as np

from tllm.arith.fp32 import fadd, fsub, fmul, ftoi8, ftz, u32, SIGN, ONE, QNAN

OPS = {"ADD": 0, "SUB": 1, "MUL": 2, "MULS": 3, "ADDS": 4, "EXPS": 5, "SILUMUL": 6, "MULADD": 7,
       "SUM": 16, "SUMSQ": 17, "MAX": 18, "ABSMAX": 19, "QUANT8": 24,
       "SRSQRT": 32, "SRECIP": 33, "SMUL": 34, "SADD": 35}
globals().update(OPS)
OPNAME = {v: k for k, v in OPS.items()}
ELEMENTWISE = (ADD, SUB, MUL, MULS, ADDS, EXPS, SILUMUL, MULADD)
REDUCTIONS = (SUM, SUMSQ, MAX, ABSMAX)
SCALAR = (SRSQRT, SRECIP, SMUL, SADD)

NACC = 8                       # partial sums in SUM / SUMSQ
AW = 13                        # scratch address bits
L_LOG2E = 96817625             # round(log2(e) * 2^26)
POS_INF, NEG_INF = 0x7F800000, 0xFF800000

TAB_BITS_C0, TAB_BITS_C1 = 24, 12
_HERE = os.path.dirname(os.path.abspath(__file__))
TABLE_FILE = os.path.join(_HERE, "vpu_tables.hex")
ROM_SV = str(paths.RTL / "vpu" / "fp32_tables.sv")   # the same tables as a Verilog ROM (write_tables)
TABLE_NAMES = ("exp", "rcp", "rsq")


# ----------------------------------------------------------------------------
# Table generation (deterministic: Decimal arithmetic only)
# ----------------------------------------------------------------------------
def _segment_fn(name, i):
    """Return (H, dH_inverse) for segment i: H(t) in units of 2^-26 for t in
    [0, 1]; tstar(k) = t where dH/dt = k (may fall outside [0, 1])."""
    D = Decimal
    two26 = D(2) ** 26
    if name == "exp":
        delta, u0 = D(1) / 512, D(i) / 512
        ln2 = D(2).ln()

        def H(t):
            return ((ln2 * (u0 + t * delta)).exp() - 1) * two26

        def tstar(k):                    # H' = 2^26 delta ln2 2^u
            r = k / (two26 * delta * ln2)
            if r <= 0:
                return None
            return (r.ln() / ln2 - u0) / delta
    elif name == "rcp":
        delta, u0 = D(1) / 512, D(i) / 512

        def H(t):
            return (2 - 2 / (1 + u0 + t * delta)) * two26

        def tstar(k):                    # H' = 2^26 delta 2/(1+u)^2
            if k <= 0:
                return None
            return ((2 * two26 * delta / k).sqrt() - 1 - u0) / delta
    elif name == "rsq":
        delta = D(1) / 256
        u0 = D(i % 256) / 256
        c = D(2) if i < 256 else D(2).sqrt()     # h = 2 - c / sqrt(1+u)

        def H(t):
            return (2 - c / (1 + u0 + t * delta).sqrt()) * two26

        def tstar(k):                    # H' = 2^26 delta (c/2) (1+u)^-1.5
            if k <= 0:
                return None
            r = two26 * delta * c / (2 * k)
            return (((r.ln() * 2) / 3).exp() - 1 - u0) / delta
    else:
        raise ValueError(name)
    return H, tstar


def _round(x):
    return int(x.to_integral_value(rounding=ROUND_HALF_EVEN))


# Largest segment fraction T each table can see (recip/rsqrt left-align 14/15 bits).
T_MAX = {"exp": (1 << 17) - 1, "rcp": ((1 << 14) - 1) << 3, "rsq": ((1 << 15) - 1) << 2}


def _fit_segment(name, i):
    """(C0, C1, err) for one segment. Z(t) = 4 C0 + floor(64 C1 t) - so H - Z
    lies in [g - 4C0, g - 4C0 + 1) with g(t) = H(t) - 64 C1 t. C0 is clamped so
    that Z < 2^26 for every reachable T (keeps y inside [2^26, 2^27])."""
    H, tstar = _segment_fn(name, i)
    anchored = (i == 0)              # exp, rcp, rsq(even): h(0) = 0 -> Z(0) = 0
    h0, h1 = H(Decimal(0)), H(Decimal(1))
    c = _round((h1 - h0) / 64)
    best = None
    for c1 in range(max(0, c - 3), min(4095, c + 3) + 1):
        k = Decimal(64 * c1)
        vals = [h0, h1 - k]
        ts = tstar(k)
        if ts is not None and 0 < ts < 1:
            vals.append(H(ts) - k * ts)
        gmin, gmax = min(vals), max(vals)
        c0 = 0 if anchored else _round((gmin + gmax + 1) / 8)
        c0 = min(c0, ((1 << 26) - 1 - ((c1 * T_MAX[name]) >> 11)) // 4)
        if c0 < 0:
            continue
        err = max(gmax - 4 * c0 + 1, 4 * c0 - gmin)
        if best is None or err < best[2]:
            best = (c0, c1, err)
    c0, c1, err = best
    assert 0 <= c0 < (1 << TAB_BITS_C0) and 0 <= c1 < (1 << TAB_BITS_C1), (name, i, c0, c1)
    assert 4 * c0 + ((c1 * T_MAX[name]) >> 11) < (1 << 26), (name, i)
    return c0, c1, err


def gen_tables():
    """Regenerate the three tables: {name: (C0 array, C1 array)} (+ max err)."""
    out = {}
    with localcontext() as ctx:
        ctx.prec = 50
        for name in TABLE_NAMES:
            rows = [_fit_segment(name, i) for i in range(512)]
            out[name] = (np.array([r[0] for r in rows], np.int64),
                         np.array([r[1] for r in rows], np.int64),
                         float(max(r[2] for r in rows)))
    return out


def table_words(tabs):
    return {n: (tabs[n][1] << TAB_BITS_C0) | tabs[n][0] for n in TABLE_NAMES}


def write_tables(tabs=None):
    """Write llm/tllm/iss/vpu_tables.hex and the RTL ROM hw/rtl/vpu/fp32_tables.sv."""
    tabs = tabs or gen_tables()
    words = table_words(tabs)
    with open(TABLE_FILE, "w") as f:
        f.write("# TLLM VPU special-function tables (generated by vpu_ref.write_tables)\n")
        f.write("# 3 x 512 lines: exp, rcp, rsq; word = C1[11:0] C0[23:0]\n")
        for n in TABLE_NAMES:
            for w in words[n]:
                f.write("%09x\n" % int(w))
    lines = [
        "`default_nettype none",
        "// GENERATED by llm/tllm/iss/vpu.py (write_tables) - do not edit.",
        "// Special-function tables of the VPU SFU: 3 x 512 x 36 bit ROMs (one BSRAM",
        "// each), word = C1[11:0] : C0[23:0]; see llm/tllm/iss/vpu.py for the math.",
        "// Synchronous read: q_* is the entry for addr of the previous cycle.",
        "module fp32_sfu_rom (",
        "    input  wire        clk,",
        "    input  wire [8:0]  addr,",
        "    output reg  [35:0] q_exp,",
        "    output reg  [35:0] q_rcp,",
        "    output reg  [35:0] q_rsq",
        ");",
        "    reg [35:0] t_exp [0:511];",
        "    reg [35:0] t_rcp [0:511];",
        "    reg [35:0] t_rsq [0:511];",
        "    always @(posedge clk) begin",
        "        q_exp <= t_exp[addr];",
        "        q_rcp <= t_rcp[addr];",
        "        q_rsq <= t_rsq[addr];",
        "    end",
        "    initial begin",
    ]
    for n in TABLE_NAMES:
        for i, w in enumerate(words[n]):
            lines.append("        t_%s[%d] = 36'h%09x;" % (n, i, int(w)))
    lines += ["    end", "endmodule", "`default_nettype wire", ""]
    with open(ROM_SV, "w") as f:
        f.write("\n".join(lines))


@functools.lru_cache(maxsize=1)
def tables():
    """{name: (C0, C1)} loaded from vpu_tables.hex (generated if missing)."""
    if not os.path.exists(TABLE_FILE):
        write_tables()
    vals = [int(l, 16) for l in open(TABLE_FILE) if l.strip() and not l.startswith("#")]
    assert len(vals) == 3 * 512, TABLE_FILE
    out = {}
    for k, n in enumerate(TABLE_NAMES):
        w = np.array(vals[512 * k:512 * (k + 1)], np.int64)
        out[n] = (w & ((1 << TAB_BITS_C0) - 1), w >> TAB_BITS_C0)
    return out


# ----------------------------------------------------------------------------
# Special functions (uint32 bits in, uint32 bits out, vectorised)
# ----------------------------------------------------------------------------
def _fields(x):
    x = u32(x).astype(np.int64)
    s, e, m = (x >> 31) & 1, (x >> 23) & 0xFF, x & 0x7FFFFF
    m = np.where(e == 0, 0, m)                       # FTZ
    return s, e, m


def _core(name, idx, t, add):
    """Table interpolation -> (mantissa[22:0], carry)."""
    c0, c1 = tables()[name]
    C0, C1 = c0[idx], c1[idx]
    z = 4 * C0 + ((C1 * t) >> 11)
    y = ((1 << 26) + z) if add else ((1 << 27) - z)
    S = (y + 4) >> 3
    carry = S >> 24
    return np.where(carry == 1, 0, S & 0x7FFFFF), carry


def sfu_exp(x):
    """exp(x), x fp32 bits (the VPU's EXPS / sigmoid exponential)."""
    s, e, m = _fields(x)
    nan = (e == 255) & (m != 0)
    M = np.where(e != 0, m | 0x800000, 0)
    P34 = (M * L_LOG2E) >> 17
    Y = np.where((e >= 100) & (e <= 133), P34 >> np.clip(133 - e, 0, 33), 0)
    Ys = np.where(s == 1, -Y, Y)
    n, f = Ys >> 26, Ys & ((1 << 26) - 1)
    mant, carry = _core("exp", f >> 17, f & 0x1FFFF, True)
    E = n + 127 + carry
    r = np.where(E <= 0, 0, np.where(E >= 255, POS_INF, (np.clip(E, 0, 255) << 23) | mant))
    r = np.where(e >= 134, np.where(s == 1, 0, POS_INF), r)
    r = np.where(nan, int(QNAN), r)
    return r.astype(np.uint32)


def sfu_recip(x):
    """1/x, x fp32 bits."""
    s, e, m = _fields(x)
    nan = (e == 255) & (m != 0)
    mant, carry = _core("rcp", m >> 14, (m & 0x3FFF) << 3, False)
    E = 253 - e + carry
    r = (s << 31) | np.where(E <= 0, 0, (np.clip(E, 0, 255) << 23) | mant)
    r = np.where(nan, int(QNAN), r)
    return r.astype(np.uint32)


def sfu_rsqrt(x):
    """1/sqrt(x), x fp32 bits."""
    s, e, m = _fields(x)
    nan = ((e == 255) & (m != 0)) | ((s == 1) & (e != 0))
    pinf = (s == 0) & (e == 255) & (m == 0)
    odd = (e & 1) == 0
    mant, carry = _core("rsq", (odd.astype(np.int64) << 8) | (m >> 15), (m & 0x7FFF) << 2, False)
    E = ((380 - e) >> 1) + carry
    r = (E << 23) | mant
    r = np.where(pinf, 0, r)
    r = np.where(nan, int(QNAN), r)
    return r.astype(np.uint32)


def silu(a):
    """silu(A) = fmul(A, recip(fadd(1.0, exp(-A))))."""
    a = u32(a)
    return fmul(a, sfu_recip(fadd(ONE, sfu_exp(a ^ SIGN))))


def _key(x):
    """Total-order sort key of fp32 bit patterns (MAX)."""
    x = u32(x).astype(np.int64)
    return np.where(x >> 31, (~x) & 0xFFFFFFFF, x | 0x80000000)


def reduce_sum(x):
    """NACC-way interleaved fadd reduction of uint32 vector x (see module doc)."""
    x = u32(x)
    n = len(x)
    rounds = max(1, -(-n // NACC))
    xp = np.full(rounds * NACC, SIGN, np.uint32)        # -0 = exact identity
    xp[:n] = x
    xp = xp.reshape(rounds, NACC)
    p = np.full(NACC, SIGN, np.uint32)
    for k in range(rounds):
        p = fadd(p, xp[k])
    r = p[0]
    for j in range(1, NACC):
        r = fadd(r, p[j])
    return int(r)


def reduce_max(x):
    x = ftz(x)
    if len(x) == 0:
        return NEG_INF
    k = _key(x)
    j = int(np.argmax(k))
    return int(x[j]) if k[j] > _key(NEG_INF) else NEG_INF


def reduce_absmax(x):
    x = ftz(x) & np.uint32(0x7FFFFFFF)
    return int(x.max()) if len(x) else 0


# ----------------------------------------------------------------------------
# Command model
# ----------------------------------------------------------------------------
def _scatter_last(arr, idx, vals):
    """arr[idx] = vals with the last occurrence winning for duplicate idx."""
    if len(idx) == 0:
        return
    _, first_rev = np.unique(idx[::-1], return_index=True)
    last = len(idx) - 1 - first_rev
    arr[idx[last]] = vals[last]


class VpuRef:
    """Executes VPU commands on a scratch array (uint32, 2^13 words) and an XBUF
    byte array (uint8 or int8, power-of-two size), like hw/rtl/vpu/vpu.sv.

    execute(...) has the signature of llm/tllm/iss/machine.py's pluggable VPU and
    returns the scalar result r as an int (0 for elementwise ops)."""

    def __init__(self, aw=AW):
        self.mask = (1 << aw) - 1

    def addresses(self, n, dst, a, b, ds, as_, bs, bswap):
        i = np.arange(n, dtype=np.int64)
        ia = (a + i * as_) & self.mask
        ib = (b + ((i * bs) ^ (1 if bswap else 0))) & self.mask
        idd = (dst + i * ds) & self.mask
        return ia, ib, idd

    def execute(self, op, sp, xb, dst, a, b, n, ds, as_, bs, bswap, s, t):
        op, n = int(op), int(n)
        s, t = np.uint32(int(s) & 0xFFFFFFFF), np.uint32(int(t) & 0xFFFFFFFF)
        if op in SCALAR:
            f = {SRSQRT: lambda: sfu_rsqrt(s), SRECIP: lambda: sfu_recip(s),
                 SMUL: lambda: fmul(s, t), SADD: lambda: fadd(s, t)}[op]
            return int(f())
        ia, ib, idd = self.addresses(n, int(dst), int(a), int(b), int(ds), int(as_), int(bs), int(bswap))
        A = sp[ia].astype(np.uint32)
        if op in REDUCTIONS:
            if op == SUM:
                return reduce_sum(A)
            if op == SUMSQ:
                return reduce_sum(fmul(A, A))
            if op == MAX:
                return reduce_max(A)
            return reduce_absmax(A)
        if op == QUANT8:
            q = ftoi8(fmul(A, s))
            xi = (int(dst) + np.arange(n, dtype=np.int64)) & (len(xb) - 1)
            _scatter_last(xb, xi, q.view(np.uint8).astype(xb.dtype) if xb.dtype == np.uint8 else q)
            return 0
        if op not in ELEMENTWISE:
            return 0
        B = sp[ib].astype(np.uint32)
        S = np.full(n, s, np.uint32)
        if op == ADD:
            D = fadd(A, B)
        elif op == SUB:
            D = fsub(A, B)
        elif op == MUL:
            D = fmul(A, B)
        elif op == MULS:
            D = fmul(A, S)
        elif op == ADDS:
            D = fadd(A, S)
        elif op == EXPS:
            D = sfu_exp(fsub(A, S))
        elif op == SILUMUL:
            D = fmul(silu(A), B)
        else:                                            # MULADD
            D = fadd(fmul(A, S), B)
        _scatter_last(sp, idd, u32(D))
        return 0


class VPU(VpuRef):
    """VpuRef with its own memories (for tests): .scratch, .xbuf, run(...)."""

    def __init__(self, aw=AW, xbuf_bytes=1 << 14):
        super().__init__(aw)
        self.scratch = np.zeros(1 << aw, np.uint32)
        self.xbuf = np.zeros(xbuf_bytes, np.uint8)

    def run(self, op, dst=0, a=0, b=0, n=0, ds=1, as_=1, bs=1, bswap=0, s=0, t=0):
        return self.execute(op, self.scratch, self.xbuf, dst, a, b, n, ds, as_, bs, bswap, s, t)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "gen":
        tabs = gen_tables()
        write_tables(tabs)
        for nme in TABLE_NAMES:
            print(f"{nme}: max |H - Z| bound = {tabs[nme][2]:.3f} x 2^-26")
        print("wrote", TABLE_FILE, "and", ROM_SV)
    else:
        print(__doc__)
