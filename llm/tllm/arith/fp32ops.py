"""Vectorised fp32 ops on uint32 bit patterns: IEEE RNE, denormals flushed
to zero (inputs and results, sign kept). Matches the RTL fp units for all
normal results. (llm/tllm/arith/fp32.py, from the VPU work, is the bit-exact
definition including the FTZ corner; these agree with it on normal data.)
"""
import numpy as np

_MINNORM = np.float32(1.17549435e-38)


def _u(x):
    return np.asarray(x, dtype=np.uint32)


def _ftz_bits(u):
    u = _u(u)
    den = (u & 0x7F800000) == 0
    return np.where(den, u & 0x80000000, u).astype(np.uint32)


def to_f(u):
    return _ftz_bits(u).view(np.float32)


def to_u(f):
    f = np.asarray(f, dtype=np.float32)
    return _ftz_bits(f.view(np.uint32))


def fmul(a, b):
    with np.errstate(all="ignore"):
        return to_u(to_f(a) * to_f(b))


def fadd(a, b):
    with np.errstate(all="ignore"):
        return to_u(to_f(a) + to_f(b))


def itof(i):
    return to_u(np.asarray(i, dtype=np.int64).astype(np.float32))


def f2u(x):
    return int(np.float32(x).view(np.uint32))


def u2f(u):
    return float(np.uint32(u).view(np.float32))
