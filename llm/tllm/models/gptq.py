"""GPTQ (Frantar et al., 2022) for the llama2.c models.

Same storage format as round-to-nearest (quant.QTensor: int4/int8 values,
fp16 per-row or per-group scales), so the FPGA datapath does not change; only
the integer values are chosen better, offline, from calibration activations.

For a matmul y = x W^T with calibration inputs X (n x in):
    H = X^T X / n + 1% * mean(diag) * I
    U = upper Cholesky factor of H^-1
    for each input column c (blocks of 128, lazy updates):
        q_c   = clip(rint(W[:, c] / s), -qmax, qmax)
        e     = (W[:, c] - q_c * s) / U[c, c]
        W[:, c+1:] -= e U[c, c+1:]          # push the rounding error onto later columns
Per-row scales (s = absmax/qmax of the original row) use act-order (columns by
decreasing H diagonal; the order does not affect a per-row scale). Group scales
are taken from the error-updated weights when the group starts.

Calibration: 128 windows x 256 tokens from the first TinyStories *train*
shard (disjoint from the validation slice), inputs captured from the float
model (llama2c.Transformer.capture hook).
"""
from tllm import paths
import os

import numpy as np

from tllm.models.quant import EPS, QMAX, QTensor, WeightQuant

CACHE = paths.CACHE      # downloads (checkpoints, tokenizers, datasets): tllm/paths.py
TRAIN = os.path.join(CACHE, "tinystories", "data", "train-00000-of-00004-2d5a1467fff1081b.parquet")
SPM = {32000: os.path.join(CACHE, "llama2c_tokenizer", "tokenizer.model"),
       512: os.path.join(CACHE, "tinyllamas", "stories260K", "tok512.model")}
# which captured input feeds which matrix (q/k/v share one, w1/w3 share one)
INPUT_OF = {"wq": "wq", "wk": "wq", "wv": "wq", "wo": "wo", "w1": "w1", "w3": "w1",
            "w2": "w2", "wcls": "wcls"}


def calibration_windows(vocab_size, n_windows=128, window=256):
    """BOS-delimited token stream of TinyStories train stories, cut in windows."""
    import pyarrow.parquet as pq
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=SPM[vocab_size])
    texts = pq.read_table(TRAIN).column("text").to_pylist()
    need, out, i = n_windows * window, [], 0
    while len(out) < need:
        batch = [t.strip() for t in texts[i:i + 512] if t.strip()]
        out.extend(tok for ids in sp.encode(batch) for tok in [1] + ids)
        i += 512
    return np.array(out[:need], dtype=np.int64).reshape(n_windows, window)


def collect_hessians(model, windows, batch=8):
    """H[name][layer] = mean x x^T of the float model's input to that matmul."""
    acc, count = {}, {}

    def capture(name, layer, x):
        x = x.reshape(-1, x.shape[-1]).astype(np.float64)
        key = (name, layer)
        acc[key] = acc.get(key, 0.0) + x.T @ x
        count[key] = count.get(key, 0) + x.shape[0]

    model.capture = capture
    try:
        for b0 in range(0, len(windows), batch):
            model.logits_for(windows[b0:b0 + batch])
    finally:
        model.capture = None
    return {k: acc[k] / count[k] for k in acc}


def gptq_quantize(w, H, wq: WeightQuant, block=128, damp=0.01, actorder=True) -> QTensor:
    """GPTQ-quantize a float (out, in) matrix given the input Hessian H (in, in)."""
    assert wq.kind in ("int8", "int4") and wq.group != 0, "GPTQ: int8/int4, per row or group"
    scale_dtype = np.dtype(wq.scale_dtype)
    W = np.array(w, dtype=np.float64)
    n_out, n_in = W.shape
    qmax = QMAX[wq.kind]
    per_row = wq.group is None
    G = n_in if per_row else min(wq.group, n_in)
    assert per_row or block % G == 0, "groups must not straddle GPTQ blocks"
    H = np.array(H, dtype=np.float64)
    dead = np.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0
    perm = np.argsort(-np.diag(H), kind="stable") if (actorder and per_row) else np.arange(n_in)
    W, H = W[:, perm], H[perm][:, perm]
    H[np.diag_indices(n_in)] += damp * np.mean(np.diag(H))
    U = np.linalg.cholesky(np.linalg.inv(H)).T                   # H^-1 = U^T U, U upper

    def fp16_scale(cols):
        return np.maximum(np.abs(cols).max(axis=1) / qmax, EPS).astype(scale_dtype).astype(np.float64)

    n_groups = 1 if per_row else -(-n_in // G)
    scale = np.zeros((n_out, n_groups))
    if per_row:
        scale[:, 0] = fp16_scale(W)
    Q = np.zeros((n_out, n_in))
    for i1 in range(0, n_in, block):
        i2 = min(i1 + block, n_in)
        W1, U1 = W[:, i1:i2].copy(), U[i1:i2, i1:i2]
        E1 = np.zeros_like(W1)
        for i in range(i2 - i1):
            c = i1 + i
            if not per_row and c % G == 0:
                scale[:, c // G] = fp16_scale(W1[:, i:i + G])
            s = scale[:, 0 if per_row else c // G]
            q = np.clip(np.rint(W1[:, i] / s), -qmax, qmax)
            Q[:, c] = q
            e = (W1[:, i] - q * s) / U1[i, i]
            W1[:, i:] -= np.outer(e, U1[i, i:])
            E1[:, i] = e
        W[:, i2:] -= E1 @ U[i1:i2, i2:]
    q_int = np.empty_like(Q)
    q_int[:, perm] = Q
    return QTensor(q=q_int.astype(np.int8), scale=scale.astype(np.float32), kind=wq.kind, group=G)
