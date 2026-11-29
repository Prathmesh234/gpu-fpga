"""Bit-exact models of the TLLM fp32 hardware operations (hw/rtl/vpu/fp32_units.sv).

All functions take and return uint32 bit patterns (numpy arrays or scalars,
broadcast like numpy; results are np.uint32 arrays, 0-d for scalar inputs).

Number format: IEEE-754 binary32, round-to-nearest-even, with these rules
(the contract the RTL implements exactly):

FTZ (flush to zero)
    * Inputs: an operand with exponent field 0 (zero or denormal) is treated
      as a zero of the same sign.
    * Results: the exact result is rounded to 24 significant bits as if the
      exponent range were unbounded (RNE). If the rounded magnitude is below
      2^-126 the result is a zero with the sign of the exact result.
      So an exact product in [2^-126 - 2^-151, 2^-126) rounds UP to the min
      normal 2^-126; anything smaller becomes +-0. (For fadd a result below
      2^-126 is always exact, so this corner only exists for fmul.)
      Note this differs from "IEEE with gradual underflow, then flush the
      denormal": that would also round [2^-126 - 2^-150, 2^-126 - 2^-151) up.
    * Rounded magnitude >= 2^128 -> +-Inf (IEEE overflow under RNE).
Zeros (IEEE): x + (-x) = +0; (-0) + (-0) = -0; product sign = xor of signs.
Inf/NaN (IEEE): Inf - Inf, 0 * Inf, any NaN operand -> NaN. Every NaN result
    is the canonical quiet NaN 0x7FC00000 (payloads are not propagated).
itof:  int32 -> fp32, RNE (always exact or normal, no FTZ case).
ftoi8: (QUANT8) q = clamp(rint(v), -127, 127) with rint = round half to
    even; NaN -> 0; +-Inf -> +-127; FTZ input (denormal -> 0).
"""
import numpy as np

SIGN = np.uint32(0x80000000)
QNAN = np.uint32(0x7FC00000)
ONE = np.uint32(0x3F800000)
_EXPM = np.uint32(0x7F800000)
_MANM = np.uint32(0x007FFFFF)
_MIN_NORMAL = 2.0 ** -126
_ROUND_UP_TO_MIN = 2.0 ** -126 - 2.0 ** -151   # exact in float64


def u32(x):
    """Coerce to a uint32 array (python ints may be negative-free bit patterns)."""
    return np.asarray(x).astype(np.uint32)


def f2u(f):
    """float(s) -> uint32 bit pattern(s) (via float32, so RNE)."""
    return np.asarray(f, dtype=np.float32).view(np.uint32)


def u2f(u):
    """uint32 bit pattern(s) -> float32 values (no FTZ)."""
    return u32(u).view(np.float32)


def is_nan(u):
    u = u32(u)
    return ((u & _EXPM) == _EXPM) & ((u & _MANM) != 0)


def ftz(u):
    """Denormals (exponent field 0) -> signed zero."""
    u = u32(u)
    return np.where((u & _EXPM) == 0, u & SIGN, u).astype(np.uint32)


def canon(u):
    """Any NaN -> 0x7FC00000."""
    u = u32(u)
    return np.where(is_nan(u), QNAN, u).astype(np.uint32)


def _f64(u):
    with np.errstate(all="ignore"):
        return ftz(u).view(np.float32).astype(np.float64)


def fadd(a, b):
    """a + b. The float64 sum of two float32 values rounded once more to float32
    is the correctly rounded float32 sum (53 >= 2*24 + 2, no double-rounding
    error); results below 2^-126 are exact (both operands are multiples of
    2^-149) and are flushed with their sign."""
    with np.errstate(all="ignore"):
        r = (_f64(a) + _f64(b)).astype(np.float32).view(np.uint32)
    return canon(ftz(r))


def fsub(a, b):
    """a - b = fadd(a, b with its sign flipped)."""
    return fadd(a, u32(b) ^ SIGN)


def fmul(a, b):
    """a * b. The float64 product of two float32 values is exact; rounding to
    float32 is then a single correct RNE rounding, except below 2^-126 where
    the FTZ rule above is applied explicitly."""
    x, y = _f64(a), _f64(b)
    with np.errstate(all="ignore"):
        p = x * y
        r = p.astype(np.float32).view(np.uint32)
    ap = np.abs(p)
    sgn = np.where(np.signbit(p), SIGN, np.uint32(0)).astype(np.uint32)
    tiny = ap < _MIN_NORMAL                     # False for NaN
    up = ap >= _ROUND_UP_TO_MIN
    r = np.where(tiny, np.where(up, sgn | np.uint32(0x00800000), sgn), r).astype(np.uint32)
    return canon(r)


def itof(i):
    """int32 -> fp32 (RNE). int32 -> float64 is exact, float64 -> float32 is
    one IEEE RNE rounding."""
    v = np.asarray(i).astype(np.int64).astype(np.int32)
    return v.astype(np.float64).astype(np.float32).view(np.uint32).astype(np.uint32)


def ftoi8(u):
    """fp32 bits -> int8: clamp(rint(v), -127, 127); NaN -> 0; Inf -> +-127."""
    u = ftz(u)
    nan = is_nan(u)
    inf = (u & ~SIGN) == _EXPM
    neg = (u & SIGN) != 0
    v = np.where(nan | inf, np.float32(0), u.view(np.float32)).astype(np.float64)
    q = np.clip(np.rint(v), -127, 127)
    q = np.where(inf, np.where(neg, -127, 127), q)
    q = np.where(nan, 0, q)
    return q.astype(np.int8)


def quant8(a, s):
    """QUANT8 element: ftoi8(fmul(a, s))."""
    return ftoi8(fmul(a, s))


def bits(x):
    """Python float -> int bit pattern (via float32)."""
    return int(np.float32(x).view(np.uint32))


def val(u):
    """int bit pattern -> python float."""
    return float(np.uint32(u).view(np.float32))
