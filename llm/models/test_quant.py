"""Self-checks for the arithmetic contract (quant.py) and the reference forward.

    llm/.venv/bin/python llm/models/test_quant.py        # ~30 s, prints OK

1. qlinear == an independent int64 implementation of the contract, for every
   weight format (int8/int4/ternary; per row / tensor / group, partial groups).
2. int_matmul is exact where plain fp32 would not be (int8 x int8, K=4096).
3. Without requantization noise, the batched forward == the token-by-token
   forward (fp32 and int8-weight models), and attention chunking is bit-exact.
4. GPTQ lowers the output error ||X W^T - X Q^T|| versus round-to-nearest.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gptq  # noqa: E402
import llama2c  # noqa: E402
import quant  # noqa: E402
from llama2c import QuantConfig  # noqa: E402
from quant import WeightQuant as W  # noqa: E402


def reference_qlinear(x, qt):
    """The contract spelled out with int64 integers (quant.py docstring)."""
    xq, sx = quant.quantize_act(x)
    xi, wi = xq.astype(np.int64), qt.q.astype(np.int64)
    k, g = x.shape[1], qt.group
    y = np.zeros((x.shape[0], qt.q.shape[0]))
    for j in range(qt.scale.shape[1]):
        sl = slice(j * g, min((j + 1) * g, k))
        acc = xi[:, sl] @ wi[:, sl].T                         # exact int (fits int32)
        assert np.abs(acc).max() < 2 ** 31
        y += acc * qt.scale[:, j].astype(np.float64)
    return y * sx.astype(np.float64)


def test_qlinear(rng):
    for kind, group, k in [("int8", None, 2048), ("int4", None, 768), ("int4", 32, 172),
                           ("int4", 64, 768), ("int4", 128, 300), ("ternary", 0, 1376),
                           ("int8", 64, 4096)]:
        w = rng.standard_normal((129, k)).astype(np.float32) * 0.05
        x = rng.standard_normal((7, k)).astype(np.float32)
        qt = quant.quantize_weight(w, W(kind, group))
        assert qt.q.dtype == np.int8 and np.abs(qt.q).max() <= qt.qmax
        ref = reference_qlinear(x, qt)
        rel = np.max(np.abs(quant.qlinear(x, qt) - ref)) / np.max(np.abs(ref))
        assert rel < 1e-6, (kind, group, rel)
    print("qlinear == int64 reference for all formats")


def test_int_matmul():
    a = np.full((2, 4096), 127, np.float32)
    b = np.full((3, 4096), -127, np.float32)
    exact = (a.astype(np.int64) @ b.astype(np.int64).T).astype(np.float64)
    assert np.array_equal(quant.int_matmul(a, b, 127, 127), exact)       # -66,064,384
    print("int_matmul exact at the int8 x int8 worst case, K=4096")


def test_forward_modes():
    model, _ = llama2c.load("stories260K")
    seq = llama2c.generate(model, [llama2c.BOS], 96, stop_at_bos=False)
    for qc in [QuantConfig(), QuantConfig(W("int8"), W("int8"))]:   # no activation requant
        m = model if qc == QuantConfig() else model.quantized(qc)
        cache = m.new_cache(96)
        step = np.stack([m.forward(np.array([[t]]), cache, p)[0, 0] for p, t in enumerate(seq[:96])])
        batched = m.logits_for([seq[:96]])[0]
        assert np.max(np.abs(step - batched)) < 1e-3, qc.describe()
        llama2c.ATTN_CHUNK = 100                    # force one kv head per chunk
        chunked = m.logits_for([seq[:96]])[0]
        llama2c.ATTN_CHUNK = 1 << 24
        assert np.array_equal(chunked, batched)
    print("batched == step-by-step forward; chunked attention bit-exact")


def test_gptq(rng):
    n, k = 4096, 256
    mix = rng.standard_normal((k, k)) * 0.3 + np.eye(k)          # correlated inputs
    x = (rng.standard_normal((n, k)) @ mix).astype(np.float32)
    w = rng.standard_normal((64, k)).astype(np.float32) * 0.05
    H = x.astype(np.float64).T @ x / n
    for wq in [W("int4"), W("int4", 64)]:
        rtn = quant.quantize_weight(w, wq).dequant()
        gq = gptq.gptq_quantize(w, H, W(wq.kind, wq.group, "gptq")).dequant()
        e_rtn = np.linalg.norm(x @ (w - rtn).T)
        e_gq = np.linalg.norm(x @ (w - gq).T)
        assert e_gq < 0.9 * e_rtn, (wq.label, e_gq, e_rtn)
    print("GPTQ output error < RTN output error")


if __name__ == "__main__":
    r = np.random.default_rng(0)
    test_qlinear(r)
    test_int_matmul()
    test_forward_modes()
    test_gptq(r)
    print("OK")
