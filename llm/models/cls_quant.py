"""Classifier (lm_head) quantization for the chip's row format: integer
weights q (V, D) and one fp32 scale per row, y = (q . x_q) * s_row * s_x.

  absmax    s = absmax / qmax (round to nearest)              - the old default
  mse       per-row clipping search minimising ||W - s q||^2
  gptq-mse  GPTQ (column-wise rounding with error feedback through the input
            Hessian of the final hidden states) on the mse scales

models/head_eval.py measures them: on BitNet-large, int4 absmax costs +2.09%
ppl and agrees with the fp32 argmax 91.1% of the time; int4 gptq-mse +0.35%
and 96.5%, at the same 4 bits/weight and on the same MXU.
classifier_rows() caches its result in models/cache/ (the 3B's calibration
pass takes minutes).
"""
import os
import sys
import time

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import bitnet  # noqa: E402
import gptq  # noqa: E402

QMAX = {"int8": 127, "int4": 7}
BYTES = {"int8": 1.0, "int4": 0.5}


def rows_absmax(W, kind):
    """The chip's quantizer (compile_llama.quant_rows): s = absmax / qmax."""
    s = (np.max(np.abs(W), axis=1) / QMAX[kind]).astype(np.float32)
    s[s == 0] = 1.0
    return s


def rows_mse(W, kind, alphas=np.arange(1.0, 0.495, -0.02)):
    """Per-row clipping search: s = a * absmax / qmax minimising sum_j (W_ij - s q_ij)^2."""
    qmax = QMAX[kind]
    amax = np.max(np.abs(W), axis=1)
    best_s = (amax / qmax).astype(np.float32)
    best_e = np.full(W.shape[0], np.inf)
    for a in alphas:
        s = np.maximum((a * amax / qmax).astype(np.float32), np.float32(1e-12))
        q = np.clip(np.rint(W / s[:, None]), -qmax - 1, qmax)
        e = ((W - q * s[:, None]) ** 2).sum(axis=1)
        better = e < best_e
        best_e[better], best_s[better] = e[better], s[better]
    return best_s


def int_rows(W, s, kind):
    qmax = QMAX[kind]
    return np.clip(np.rint(W / s[:, None]), -qmax - 1, qmax).astype(np.float32)


def gptq_rows(W, H, s, kind, block=128, damp=0.01):
    """GPTQ with a given per-row scale s (gptq.gptq_quantize's algorithm, act-order):
    round column by column, pushing each column's rounding error onto the
    not-yet-rounded columns through the inverse input Hessian."""
    qmax = QMAX[kind]
    Wd = np.array(W, dtype=np.float64)
    n_out, n_in = Wd.shape
    H = np.array(H, dtype=np.float64)
    perm = np.argsort(-np.diag(H), kind="stable")
    Wd, H = Wd[:, perm], H[perm][:, perm]
    H[np.diag_indices(n_in)] += damp * np.mean(np.diag(H))
    U = np.linalg.cholesky(np.linalg.inv(H)).T
    sd = s.astype(np.float64)
    Q = np.zeros((n_out, n_in))
    for i1 in range(0, n_in, block):
        i2 = min(i1 + block, n_in)
        W1, U1 = Wd[:, i1:i2].copy(), U[i1:i2, i1:i2]
        E1 = np.zeros_like(W1)
        for i in range(i2 - i1):
            q = np.clip(np.rint(W1[:, i] / sd), -qmax - 1, qmax)
            Q[:, i1 + i] = q
            e = (W1[:, i] - q * sd) / U1[i, i]
            W1[:, i:] -= np.outer(e, U1[i, i:])
            E1[:, i] = e
        Wd[:, i2:] -= E1 @ U[i1:i2, i2:]
    out = np.empty_like(Q)
    out[:, perm] = Q
    return out.astype(np.float32)


def hidden_states(model, docs):
    """Final normed hidden states predicting doc[1:] from doc[:-1]."""
    eye = np.eye(model.cfg.hidden, dtype=np.float32)
    head, bits = model.lm_head, model.act_bits_head
    model.lm_head, model.act_bits_head = eye, None      # forward() then returns x itself
    H, T, t0 = [], [], time.time()
    try:
        for i, doc in enumerate(docs):
            H.append(model.logits_for([list(doc[:-1])])[0])
            T.append(np.asarray(doc[1:]))
            print(f"  body {i + 1}/{len(docs)} ({time.time() - t0:.0f} s)", file=sys.stderr, end="\r")
    finally:
        model.lm_head, model.act_bits_head = head, bits
    print(file=sys.stderr)
    return np.concatenate(H).astype(np.float32), np.concatenate(T)


def calib_docs(name, sp, n):
    if name == "tinystories":                 # train shard (disjoint from the validation windows)
        return [[bitnet.BOS] + list(w[:256]) for w in gptq.calibration_windows(32000, n, 257)]
    return bitnet.pack_lines(bitnet.c4_lines(), sp, 257, n)             # C4 validation, web text



def classifier_rows(model, kind="int4", method="gptq-mse", calib="c4", ncalib=64, verbose=True):
    """(q int64 (V, D) in [-qmax-1, qmax], s float32 (V,)) for model.embed."""
    W = model.embed
    if method == "absmax":
        s = rows_absmax(W, kind)
        return int_rows(W, s, kind).astype(np.int64), s
    if method == "mse":
        s = rows_mse(W, kind)
        return int_rows(W, s, kind).astype(np.int64), s
    assert method == "gptq-mse", method
    path = os.path.join(bitnet.CACHE, f"cls_{model.name}_{kind}_{method}_{calib}{ncalib}.npz")
    if os.path.exists(path):
        z = np.load(path)
        return z["q"].astype(np.int64), z["s"]
    t0 = time.time()
    Hc, _ = hidden_states(model, calib_docs(calib, bitnet.sp_tokenizer(), ncalib))
    Hess = (Hc.astype(np.float64).T @ Hc.astype(np.float64)) / len(Hc)
    s = rows_mse(W, kind)
    q = gptq_rows(W, Hess, s, kind)
    np.savez(path, q=q.astype(np.int8), s=s)
    if verbose:
        print(f"classifier {kind} {method}: {len(Hc)} {calib} calibration tokens, {time.time() - t0:.0f} s"
              f" -> {path}", file=sys.stderr)
    return q.astype(np.int64), s
