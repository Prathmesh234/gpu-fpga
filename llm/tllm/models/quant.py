"""Integer quantization primitives: the arithmetic contract for the FPGA datapath.

Both the llama2.c reference (llama2c.py) and the BitNet reference (bitnet.py)
use these helpers, so the definitions below are what the hardware must match.

Weights (offline, symmetric, no zero point)
    W[n, k] ~= q[n, k] * s[n, g(k)]       q integer in [-qmax, qmax]
    int8: qmax = 127, s = absmax / 127      (absmax over the scale's block)
    int4: qmax = 7,   s = absmax / 7        (range [-7, 7]; -8 is never used)
    ternary: qmax = 1, s = mean(|W|) of the block ("absmean", BitNet b1.58)
    clip="mse": offline search s = a * absmax / qmax, a in {1.00, 0.98, ..., 0.50},
                keeping the a with the least squared error per block (same format,
                only a better scale; AWQ-style clipping without activations)
  Scale granularity: one scale per tensor, per output row, or per group of G
  consecutive input elements of a row (g(k) = k // G). Scales are rounded to
  fp16 by default before q is computed from them (WeightQuant.scale_dtype;
  "float32" matches the fp32 row headers of llm/tllm/compiler/llama2c.py).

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
  group: y = (float32(acc) * s_w) * s_x in float32, acc a plain int32 dot
  product. Group-wise: fp32 accumulation of float32(acc_g) * s_w[g] over the
  groups in order, then * s_x.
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
    clip:  "absmax" (s = absmax/qmax), "mse" (searched clipping) or "gptq"
           (absmax scales, GPTQ-chosen integers; see gptq.py); the last two int8/int4 only
    scale_dtype: precision of the stored scales, "float16" (default) or "float32"
    """
    kind: str
    group: int | None = None
    clip: str = "absmax"
    scale_dtype: str = "float16"

    def __post_init__(self):
        assert self.kind in QMAX, self.kind
        assert self.clip in ("absmax", "mse", "gptq") and not (
            self.clip != "absmax" and self.kind == "ternary")
        assert self.scale_dtype in ("float16", "float32")

    @property
    def label(self):
        g = {None: "row", 0: "tensor"}.get(self.group, f"g{self.group}")
        return (f"{self.kind}/{g}" + ("" if self.clip == "absmax" else f"/{self.clip}")
                + ("/s32" if self.scale_dtype == "float32" else ""))


@dataclass
class QTensor:
    """A quantized (out, in) weight matrix.

    q:     integers in [-qmax, qmax], shape (out, in); int8 storage (converted
           to float32 for BLAS at each use) or float32
    scale: float32 array, shape (out or 1, n_groups)
    group: group size along `in`; group j covers inputs [j*group, (j+1)*group),
           the last group may be partial (in % group != 0, e.g. hidden_dim 172)
    """
    q: np.ndarray
    scale: np.ndarray
    kind: str
    group: int

    @property
    def qmax(self):
        return QMAX[self.kind]

    @property
    def shape(self):
        return self.q.shape

    def scale_per_input(self, rows=None):
        """Scales expanded to one per weight element: (rows or out or 1, in)."""
        s = self.scale if (rows is None or self.scale.shape[0] == 1) else self.scale[rows]
        return np.repeat(s, self.group, axis=-1)[..., :self.q.shape[1]]

    def qf32(self):
        """Integer values as float32 (for BLAS)."""
        return self.q if self.q.dtype == np.float32 else self.q.astype(np.float32)

    def dequant(self, rows=None):
        """Float32 weights q * s (optionally only the given rows, e.g. an embedding lookup)."""
        q = self.qf32() if rows is None else self.q[rows].astype(np.float32)
        return (q * self.scale_per_input(rows)).astype(np.float32)

    def storage_bytes(self, scale_bytes=2):
        """Bytes to store this tensor packed (bits/weight from BITS) plus fp16 scales."""
        n_out, n_in = self.q.shape
        return n_out * n_in * BITS[self.kind] // 8 + self.scale.size * scale_bytes


def quantize_weight(w, wq: WeightQuant, scale_dtype=None) -> QTensor:
    """Quantize a float (out, in) matrix according to `wq` (see module docstring)."""
    scale_dtype = np.dtype(scale_dtype or wq.scale_dtype)
    w = np.asarray(w, dtype=np.float32)
    n_out, n_in = w.shape
    if wq.group == 0:                                        # one block: whole tensor
        group, blocks = n_in, w.reshape(1, 1, -1)
    elif wq.group is None:                                   # one block per row
        group, blocks = n_in, w.reshape(n_out, 1, n_in)
    else:                                                    # row split in groups
        group = min(wq.group, n_in)
        n_groups = -(-n_in // group)
        pad = n_groups * group - n_in                        # zero-pad a partial last group
        blocks = np.pad(w, ((0, 0), (0, pad))).reshape(n_out, n_groups, group)
    a = np.abs(blocks.astype(np.float64))
    if wq.kind == "ternary":                                 # absmean (BitNet b1.58)
        count = np.full(a.shape[1], a.shape[2], dtype=np.float64)
        if wq.group not in (None, 0):
            count[-1] = n_in - (a.shape[1] - 1) * group      # real elements in last group
        stat = a.sum(axis=-1) / count
    elif wq.clip == "mse":                                   # searched clipping
        stat = _mse_scale(blocks, a.max(axis=-1), QMAX[wq.kind], scale_dtype)
    else:                                                    # absmax / qmax
        stat = a.max(axis=-1) / QMAX[wq.kind]
    scale = np.maximum(stat, EPS).astype(scale_dtype).astype(np.float32)
    qt = QTensor(q=w, scale=scale, kind=wq.kind, group=group)
    s = qt.scale_per_input()                                 # (out or 1, in)
    qt.q = np.clip(np.rint(w / s), -qt.qmax, qt.qmax).astype(np.int8)
    return qt


def _mse_scale(blocks, absmax, qmax, scale_dtype):
    """Per-block scale a*absmax/qmax minimizing sum((w - q*s)^2), a in [0.5, 1]."""
    best_err = np.full(absmax.shape, np.inf)
    best = absmax / qmax
    for a in np.arange(1.0, 0.499, -0.02):
        s = np.maximum(a * absmax / qmax, EPS).astype(scale_dtype).astype(np.float32)
        q = np.clip(np.rint(blocks / s[..., None]), -qmax, qmax)
        err = np.sum((blocks - q * s[..., None]) ** 2, axis=-1, dtype=np.float64)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best = np.where(better, s, best)
    return best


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
    accumulates the chunks in float64. Returns the exact integers (T, N):
    float32 when a single chunk suffices, else float64.
    """
    k = a.shape[-1]
    chunk = max(1, (_F32_EXACT - 1) // (amax * bmax))
    if k <= chunk:
        return a @ b.T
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
    wq = w.qf32()
    if n_groups == 1:
        acc = int_matmul(xq, wq, ACT_QMAX, w.qmax)               # (T, N) exact
        y = acc.astype(np.float32, copy=False)
        y *= w.scale[:, 0]                                        # per-row / tensor scale
        y *= sx                                                   # per-token scale
    else:
        g = w.group
        assert g * ACT_QMAX * w.qmax < _F32_EXACT, "group partial sums must be fp32-exact"
        y = np.zeros((x2.shape[0], w.q.shape[0]), dtype=np.float32)
        for j in range(n_groups):
            sl = slice(j * g, min((j + 1) * g, k))
            part = xq[:, sl] @ wq[:, sl].T                        # exact int partial sums
            part *= w.scale[:, j]                                 # times fp16 group scale
            y += part                                             # fp32 accumulate
        y *= sx
    return y.reshape(*lead, -1)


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
