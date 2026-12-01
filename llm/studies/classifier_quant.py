#!/usr/bin/env python3
"""Classifier (lm_head) quantization study for BitNet b1.58.

The chip streams the classifier every token (for the 3B: 51 MB at int4, the
second-largest item on the wire), so its format trades link time against
accuracy. Only the classifier changes between variants, so the transformer
body runs once per document; the final normed hidden states are cached
(build/head_eval_<model>_<docs>_<calib>.npz) and each variant is scored on them:
  ppl        perplexity of held-out TinyStories windows (BOS first)
  top1       how often its argmax equals the fp32 classifier's (= greedy
             decoding agrees with the full-precision model at that step)
  MB/pass    classifier bytes on the wire per weight pass for the 3B
plus the logit margin of ' Paris' over ' the' after "The capital of France is".

Integer variants are evaluated exactly as the MXU computes them: int8
activations (per-vector absmax, round-half-even) times integer weights in
exact integer arithmetic, scaled by the row scale and the activation scale.
GPTQ calibration uses TinyStories *train* windows (disjoint from the scored
validation windows).
  .venv/bin/python studies/classifier_quant.py large [--docs 128] [--calib 64]
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # this repo's tllm, not an installed one

from tllm import paths  # noqa: E402
from tllm.models import bitnet  # noqa: E402
from tllm.models.classifier import calib_docs, gptq_rows, hidden_states, int_rows, rows_absmax, rows_mse  # noqa: E402
from tllm.models.quant import quantize_act  # noqa: E402

BYTES = {"int8": 1.0, "int4": 0.5}


def chip_head(parts):
    """parts: list of (row0, q, s); the MXU computes each chunk as
    y = acc * row_scale * x_scale with an exact integer acc. float32 BLAS is
    exact while every partial sum stays below 2^24 (int4: 127 * 8 * K), else
    float64."""
    prepared = []
    for r0, q, s in parts:
        dt = np.float32 if 128 * np.max(np.abs(q)) * q.shape[1] < 2 ** 24 else np.float64
        prepared.append((r0, np.ascontiguousarray(q.astype(dt).T), s, dt))
    V = sum(q.shape[0] for _, q, _ in parts)

    def fn(Hs):
        qx, sx = quantize_act(Hs)
        y = np.empty((len(Hs), V), np.float32)
        for r0, qT, s, dt in prepared:
            acc = qx.astype(dt) @ qT
            y[:, r0:r0 + qT.shape[1]] = (acc.astype(np.float32) * s[None, :]) * sx
        return y
    return fn


def score(H, tgt, logits_fn, ref_top=None, chunk=512):
    nll, agree, top = 0.0, 0, []
    for i in range(0, len(H), chunk):
        lg = logits_fn(H[i:i + chunk]).astype(np.float64)
        m = lg.max(-1, keepdims=True)
        lp = lg - m - np.log(np.exp(lg - m).sum(-1, keepdims=True))
        nll -= lp[np.arange(len(lg)), tgt[i:i + chunk]].sum()
        t = lg.argmax(-1)
        top.append(t)
        if ref_top is not None:
            agree += int((t == ref_top[i:i + chunk]).sum())
    top = np.concatenate(top)
    return float(np.exp(nll / len(H))), (agree / len(H) if ref_top is not None else 1.0), top


def eval_docs(name, sp, n):
    if name == "tinystories":                 # validation windows, BOS first
        return bitnet.tinystories_windows(n, bos=True)
    return bitnet.pack_lines(bitnet.wikitext2_lines(), sp, 512, n)      # test split, [BOS, ...] <= 512


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default="large")
    ap.add_argument("--eval", nargs="+", default=["tinystories"], choices=["tinystories", "wikitext2"])
    ap.add_argument("--docs", type=int, default=128, help="documents per evaluation set")
    ap.add_argument("--calib", default="tinystories", choices=["tinystories", "c4"])
    ap.add_argument("--ncalib", type=int, default=64, help="calibration documents for GPTQ")
    a = ap.parse_args()
    sp = bitnet.sp_tokenizer()
    prompt = [bitnet.BOS] + sp.encode("The capital of France is")
    paris, the = sp.encode(" Paris")[-1], sp.encode(" the")[-1]
    t0 = time.time()
    model = bitnet.Bitnet(a.model)
    print(f"loaded {model.name} in {time.time() - t0:.0f} s", file=sys.stderr)
    W = model.embed
    build = paths.BUILD

    def cached(tag, docs_fn):
        path = os.path.join(build, f"head_eval_{a.model}_{tag}.npz")
        if os.path.exists(path):
            z = np.load(path)
            return z["H"], z["tgt"]
        H, tgt = hidden_states(model, docs_fn())
        np.savez(path, H=H, tgt=tgt)
        return H, tgt
    sets = {e: cached(f"{e}{a.docs}", lambda e=e: eval_docs(e, sp, a.docs)) for e in a.eval}
    Hc, _ = cached(f"calib_{a.calib}{a.ncalib}", lambda: calib_docs(a.calib, sp, a.ncalib))
    hp = hidden_states(model, [prompt + [0]])[0][-1:]
    Hess = (Hc.astype(np.float64).T @ Hc.astype(np.float64)) / len(Hc)
    V = W.shape[0]
    D3 = 3200                                            # the 3B's hidden size, for MB/pass

    s_mse = rows_mse(W, "int4")
    memo = {}

    def gq():                                            # GPTQ + mse-clip integers, computed once
        if "gq" not in memo:
            t1 = time.time()
            memo["gq"] = gptq_rows(W, Hess, s_mse, "int4")
            print(f"gptq: {time.time() - t1:.0f} s", file=sys.stderr)
        return memo["gq"]

    def one(kind, s_fn):
        def f():
            s = s_fn()
            return chip_head([(0, int_rows(W, s, kind), s)])
        return f

    def split(F, q4_fn):
        def f():
            s8 = rows_absmax(W[:F], "int8")
            return chip_head([(0, int_rows(W[:F], s8, "int8"), s8), (F, q4_fn()[F:], s_mse[F:])])
        return f

    variants = [
        ("fp32", lambda: (lambda X: X @ W.T), None),
        ("int8 absmax", one("int8", lambda: rows_absmax(W, "int8")), {"int8": V}),
        ("int4 absmax (chip now)", one("int4", lambda: rows_absmax(W, "int4")), {"int4": V}),
        ("int4 mse-clip", one("int4", lambda: s_mse), {"int4": V}),
        ("int4 gptq", lambda: chip_head([(0, gptq_rows(W, Hess, rows_absmax(W, "int4"), "int4"),
                                          rows_absmax(W, "int4"))]), {"int4": V}),
        ("int4 gptq + mse-clip", lambda: chip_head([(0, gq(), s_mse)]), {"int4": V}),
        ("int8 ids<4096 + int4 mse", split(4096, lambda: int_rows(W, s_mse, "int4")),
         {"int8": 4096, "int4": V - 4096}),
        ("int8 ids<4096 + int4 gptq", split(4096, gq), {"int8": 4096, "int4": V - 4096}),
    ]
    print(f"{model.name}; GPTQ calibration: {len(Hc)} {a.calib} tokens; scored: " +
          ", ".join(f"{e} {len(H)} tokens" for e, (H, _) in sets.items()))
    head = f"{'classifier':26s} {'3B MB/pass':>10s} {'Paris-the':>9s} {'first':>7s}"
    for e in sets:
        head += f" | {e[:11]:>11s} {'d ppl':>7s} {'top1=fp32':>9s}"
    print(head)
    ref = {}
    for name, factory, rows in variants:
        fn = factory()
        mb = "-" if rows is None else f"{sum(n * D3 * BYTES[k] for k, n in rows.items()) / 1e6:.1f}"
        lg = fn(hp)[0]
        line = f"{name:26s} {mb:>10s} {float(lg[paris] - lg[the]):+9.3f} {sp.decode([int(lg.argmax())])!r:>7s}"
        for e, (H, tgt) in sets.items():
            ppl, agree, top = score(H, tgt, fn, ref.get(e, (None, None))[1])
            if e not in ref:
                ref[e] = (ppl, top)
            line += f" | {ppl:11.4f} {100 * (ppl / ref[e][0] - 1):+6.2f}% {100 * agree:8.2f}%"
        print(line, flush=True)
        del fn


if __name__ == "__main__":
    main()
