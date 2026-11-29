"""Integer quantization primitives: the arithmetic contract for the FPGA datapath.

Both the llama2.c reference (llama2c.py) and the BitNet reference (bitnet.py)
use these helpers, so the definitions below are what the hardware must match.

Weights (offline, symmetric, no zero point)
    W[n, k] ~= q[n, k] * s[n, g(k)]       q integer in [-qmax, qmax]
    int8: qmax = 127, s = absmax / 127      (absmax over the scale's block)
    int4: qmax = 7,   s = absmax / 7        (range [-7, 7]; -8 is never used)
    ternary: qmax = 1, s = mean(|W|) of the block ("absmean", BitNet b1.58)
  Scale granularity: one scale per tensor, per output row, or per group of G
  consecutive input elements of a row (g(k) = k // G). Scales are rounded to
  fp16 (what would be stored on the board) before q is computed from them.

Activations (dynamic, per vector = per token row, every matmul input)
    inv = 127 / max(absmax(x), 1e-5)      (float32)
    q_x = clip(rint(x * inv), -128, 127)  (rint = round half to even; |q_x| <= 127)
    s_x = 1 / inv                          (float32)

Matmul y = x @ W^T
    acc[t, n, g] = sum_{k in group g} q_x[t, k] * q_w[n, k]     exact integer (int32)
    y[t, n]      = s_x[t] * sum_g s_w[n, g] * acc[t, n, g]       float32
  The integer part is computed exactly (float32 BLAS on blocks short enough
  that every partial sum is an integer below 2^24, i.e. exactly representable,
  accumulated in float64). For per-row / per-tensor scales there is a single
  group, so y = s_x * s_w * acc with acc a plain int32 dot product.
"""
from dataclasses import dataclass

import numpy as np

QMAX = {"int8": 127, "int4": 7, "ternary": 1}
BITS = {"int8": 8, "int4": 4, "ternary": 2}   # storage bits/weight (ternary packed 2b)
ACT_QMAX = 127
EPS = 1e-5
_F32_EXACT = 1 << 24                           # integers below this are exact in fp32


@dataclass(frozen=True)
class WeightQuant:
    """How to quantize one weight matrix.

    kind:  "int8" | "int4" | "ternary"
    group: None = one scale per output row, 0 = one scale per tensor,
           G > 0 = one scale per G consecutive inputs within a row.
    """
    kind: str
    group: int | None = None

    def __post_init__(self):
        assert self.kind in QMAX, self.kind

    @property
    def label(self):
        g = {None: "row", 0: "tensor"}.get(self.group, f"g{self.group}")
        return f"{self.kind}/{g}"


@dataclass
class QTensor:
    """A quantized (out, in) weight matrix.

    q:     float32 array of integers in [-qmax, qmax], shape (out, in)
           (float32 so BLAS can be used; values are exact integers)
    scale: float32 array, shape (out or 1, n_groups); group size = in // n_groups
    """
    q: np.ndarray
    scale: np.ndarray
    kind: str

    @property
    def qmax(self):
        return QMAX[self.kind]

    @property
    def shape(self):
        return self.q.shape

    @property
    def group_size(self):
        return self.q.shape[1] // self.scale.shape[1]

    def dequant(self, rows=None):
        """Float32 weights q * s (optionally only the given rows, e.g. an embedding lookup)."""
        q = self.q if rows is None else self.q[rows]
        s = self.scale if (rows is None or self.scale.shape[0] == 1) else self.scale[rows]
        g = self.group_size
        return (q.reshape(*q.shape[:-1], -1, g) * s[..., None]).reshape(q.shape).astype(np.float32)

    def storage_bytes(self, scale_bytes=2):
        """Bytes to store this tensor packed (bits/weight from BITS) plus fp16 scales."""
        n_out, n_in = self.q.shape
        return n_out * n_in * BITS[self.kind] // 8 + self.scale.size * scale_bytes


def quantize_weight(w, wq: WeightQuant, scale_dtype=np.float16) -> QTensor:
    """Quantize a float (out, in) matrix according to `wq` (see module docstring)."""
    w = np.asarray(w, dtype=np.float32)
    n_out, n_in = w.shape
    if wq.group == 0:
        blocks = w.reshape(1, 1, -1)                         # one block: whole tensor
    elif wq.group is None:
        blocks = w.reshape(n_out, 1, n_in)                   # one block per row
    else:
        assert n_in % wq.group == 0, f"in dim {n_in} not divisible by group {wq.group}"
        blocks = w.reshape(n_out, n_in // wq.group, wq.group)
    a = np.abs(blocks.astype(np.float64))
    if wq.kind == "ternary":
        stat = a.mean(axis=-1)                               # absmean (BitNet b1.58)
    else:
        stat = a.max(axis=-1) / QMAX[wq.kind]                # absmax / qmax
    scale = np.maximum(stat, EPS).astype(scale_dtype).astype(np.float32)
    qmax = QMAX[wq.kind]
    if wq.group == 0:
        q = np.clip(np.rint(w / scale[0, 0]), -qmax, qmax)
    else:
        q = np.clip(np.rint(blocks / scale[..., None]), -qmax, qmax).reshape(n_out, n_in)
    return QTensor(q=q.astype(np.float32), scale=scale, kind=wq.kind)


def quantize_act(x, qmax=ACT_QMAX):
    """Dynamic symmetric int8 quantization of each row (last axis) of x.

    Returns (q, s) with q integer-valued float32 and s float32 of shape x.shape[:-1] + (1,),
    so that x ~= q * s.
    """
    x = np.asarray(x, dtype=np.float32)
    absmax = np.max(np.abs(x), axis=-1, keepdims=True)
    inv = (np.float32(qmax) / np.maximum(absmax, np.float32(EPS))).astype(np.float32)
    q = np.clip(np.rint(x * inv), -qmax - 1, qmax).astype(np.float32)
    return q, (np.float32(1.0) / inv).astype(np.float32)


def fake_quant_act(x, qmax=ACT_QMAX):
    """x rounded through the int8 activation format (q * s), for non-matmul uses."""
    q, s = quantize_act(x, qmax)
    return q * s


def int_matmul(a, b, amax, bmax):
    """Exact a @ b.T for integer-valued float32 a (T, K), b (N, K) with |a|<=amax, |b|<=bmax.

    Splits K so each float32 BLAS partial sum stays below 2^24 (exact), and
    accumulates the chunks in float64. Returns float64 (T, N) of exact integers.
    """
    k = a.shape[-1]
    chunk = max(1, (_F32_EXACT - 1) // (amax * bmax))
    if k <= chunk:
        return (a @ b.T).astype(np.float64)
    acc = np.zeros((a.shape[0], b.shape[0]), dtype=np.float64)
    for k0 in range(0, k, chunk):
        acc += a[:, k0:k0 + chunk] @ b[:, k0:k0 + chunk].T
    return acc


def qlinear(x, w, act_bits=8):
    """y = x @ W^T for a QTensor W, with int8 activations if act_bits == 8.

    act_bits=None means weight-only quantization (float activations times
    dequantized weights) and is only used to isolate error sources.
    """
    x = np.asarray(x, dtype=np.float32)
    lead, k = x.shape[:-1], x.shape[-1]
    x2 = x.reshape(-1, k)
    if act_bits is None:
        y = x2 @ w.dequant().T
        return y.reshape(*lead, -1)
    assert act_bits == 8, "only int8 activations are modelled"
    xq, sx = quantize_act(x2)
    n_groups = w.scale.shape[1]
    if n_groups == 1:
        acc = int_matmul(xq, w.q, ACT_QMAX, w.qmax)              # (T, N) exact
        y = (acc * w.scale[:, 0].astype(np.float64)) * sx.astype(np.float64)
    else:
        g = w.group_size
        y = np.zeros((x2.shape[0], w.q.shape[0]), dtype=np.float32)
        for j in range(n_groups):
            sl = slice(j * g, (j + 1) * g)
            part = int_matmul(xq[:, sl], w.q[:, sl], ACT_QMAX, w.qmax).astype(np.float32)
            part *= w.scale[:, j]                                 # exact ints * fp16 scale
            y += part
        y = y.astype(np.float64) * sx.astype(np.float64)
    return y.astype(np.float32).reshape(*lead, -1)


def linear(x, w, act_bits=None):
    """Dispatch: float matrix (out, in) or QTensor. Activation quantization applies
    to quantized weights (the int8 x low-bit datapath); act_bits with a float weight
    fake-quantizes x only (to isolate the activation error)."""
    if isinstance(w, QTensor):
        return qlinear(x, w, act_bits)
    x = np.asarray(x, dtype=np.float32)
    if act_bits is not None:
        x = fake_quant_act(x)
    return x @ w.T


def quant_error_report(w, wq: WeightQuant):
    """Relative Frobenius error ||W - deq(Q(W))|| / ||W|| (diagnostic)."""
    qt = quantize_weight(w, wq)
    d = qt.dequant() - w
    return float(np.linalg.norm(d) / max(np.linalg.norm(w), 1e-30))
