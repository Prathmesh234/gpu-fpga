"""Stand-in VPU model on numpy float32 (special functions from numpy).
Same command semantics as docs/architecture.md; NOT bit-exact with the RTL special
functions - tllm/iss/vpu.py (the VPU unit's own model) replaces it for RTL
comparison. Useful for compiler bring-up and accuracy studies.
"""
import numpy as np

from tllm.arith.fp32ops import to_f, to_u, fmul, fadd

ADD, SUB, MUL, MULS, ADDS, EXPS, SILUMUL, MULADD = 0, 1, 2, 3, 4, 5, 6, 7
SUM, SUMSQ, MAX, ABSMAX = 16, 17, 18, 19
QUANT8 = 24
SRSQRT, SRECIP, SMUL, SADD = 32, 33, 34, 35


class VpuNp:
    def execute(self, op, sp, xb, dst, a, b, n, ds, as_, bs, bswap, s, t):
        i = np.arange(n)
        ia = (a + i * as_) & 0x1FFF
        ib = (b + ((i * bs) ^ (1 if bswap else 0))) & 0x1FFF
        idd = (dst + i * ds) & 0x1FFF
        A = sp[ia]
        B = sp[ib]
        S = np.uint32(s)
        with np.errstate(all="ignore"):
            if op == ADD:
                sp[idd] = fadd(A, B)
            elif op == SUB:
                sp[idd] = fadd(A, B ^ np.uint32(0x80000000))
            elif op == MUL:
                sp[idd] = fmul(A, B)
            elif op == MULS:
                sp[idd] = fmul(A, np.full(n, S, dtype=np.uint32))
            elif op == ADDS:
                sp[idd] = fadd(A, np.full(n, S, dtype=np.uint32))
            elif op == EXPS:
                x = to_f(fadd(A, np.full(n, S ^ np.uint32(0x80000000), dtype=np.uint32)))
                sp[idd] = to_u(np.exp(x.astype(np.float64)).astype(np.float32))
            elif op == SILUMUL:
                x = to_f(A).astype(np.float64)
                sil = (x / (1.0 + np.exp(-x))).astype(np.float32)
                sp[idd] = fmul(to_u(sil), B)
            elif op == MULADD:
                sp[idd] = fadd(fmul(A, np.full(n, S, dtype=np.uint32)), B)
            elif op in (SUM, SUMSQ, MAX, ABSMAX):
                acc = np.uint32(0)
                if op == SUM:
                    for v in A:
                        acc = fadd(acc, v)
                elif op == SUMSQ:
                    for v in A:
                        acc = fadd(acc, fmul(v, v))
                elif op == MAX:
                    best = A[0] if n else np.uint32(0)
                    for v in A[1:]:
                        if to_f(v) > to_f(best):
                            best = v
                    return int(best)
                else:
                    best = (A[0] & np.uint32(0x7FFFFFFF)) if n else np.uint32(0)
                    for v in A[1:]:
                        v = v & np.uint32(0x7FFFFFFF)
                        if to_f(v) > to_f(best):
                            best = v
                    return int(best)
                return int(acc)
            elif op == QUANT8:
                q = np.clip(np.rint(to_f(fmul(A, np.full(n, S, dtype=np.uint32)))), -127, 127).astype(np.int64)
                xb[(dst + i) & 0x1FFF] = (q & 0xFF).astype(np.uint8)
            elif op == SRSQRT:
                return int(to_u(np.float32(1.0 / np.sqrt(np.float64(to_f(S))))))
            elif op == SRECIP:
                return int(to_u(np.float32(1.0 / np.float64(to_f(S)))))
            elif op == SMUL:
                return int(fmul(S, np.uint32(t)))
            elif op == SADD:
                return int(fadd(S, np.uint32(t)))
            else:
                raise ValueError(f"vop {op}")
        return 0
