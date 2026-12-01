#!/usr/bin/env python3
"""Which host draft model for speculative decoding of the BitNet 3B?

Teacher-forced on held-out text, a draft model's greedy next token is
compared with the target's at every position: alpha = P(same token). The
chip accepts drafts up to the first disagreement, so tokens per weight pass
with a chain of kmax-1 drafts is simulated from the per-position agreement
(prefix runs), not assumed geometric. Final hidden states are cached in
build/head_eval_<model>_<set><docs>.npz (the same files studies/classifier_quant.py
writes), and both models use their fp32 classifier.
  .venv/bin/python studies/draft_models.py [--target 3B] [--drafts large xl] [--docs 64]
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # this repo's tllm, not an installed one

from tllm import paths  # noqa: E402
from tllm.models import bitnet  # noqa: E402
from tllm.models.classifier import hidden_states  # noqa: E402

BUILD = paths.BUILD      # hidden-state caches (shared with studies/classifier_quant.py)


def docs_for(name, sp, n):
    if name == "tinystories":
        return bitnet.tinystories_windows(n, bos=True)
    return bitnet.pack_lines(bitnet.wikitext2_lines(), sp, 512, n)


def greedy(which, sets, sp, n):
    """{set: (argmax tokens, targets, doc lengths)} for model `which`."""
    out, model = {}, None
    t = bitnet._Tensors(os.path.join(bitnet.CACHE, bitnet.REPOS[which]))
    W = t("model.embed_tokens.weight").astype(np.float32)
    for s in sets:
        docs = docs_for(s, sp, n)
        lens = [len(d) - 1 for d in docs]
        path = os.path.join(BUILD, f"head_eval_{which}_{s}{n}.npz")
        if os.path.exists(path):
            z = np.load(path)
            H, tgt = z["H"], z["tgt"]
        else:
            if model is None:
                t0 = time.time()
                model = bitnet.Bitnet(which)
                print(f"loaded {which} in {time.time() - t0:.0f} s", file=sys.stderr)
            H, tgt = hidden_states(model, docs)
            np.savez(path, H=H, tgt=tgt)
        top = np.concatenate([(H[i:i + 1024] @ W.T).argmax(-1) for i in range(0, len(H), 1024)])
        out[s] = (top, tgt, lens)
    return out


def tokens_per_pass(agree, lens, kmax):
    """Mean of 1 + (agreeing prefix, at most kmax-1) over all start positions."""
    runs, o = [], 0
    for L in lens:
        a = agree[o:o + L]
        o += L
        # run[p] = number of consecutive agreements starting at p
        run = np.zeros(L + 1, dtype=np.int64)
        for p in range(L - 1, -1, -1):
            run[p] = run[p + 1] + 1 if a[p] else 0
        runs.append(1 + np.minimum(run[:L], kmax - 1))
    return float(np.concatenate(runs).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="3B")
    ap.add_argument("--drafts", nargs="+", default=["large", "xl"])
    ap.add_argument("--sets", nargs="+", default=["tinystories", "wikitext2"])
    ap.add_argument("--docs", type=int, default=64)
    a = ap.parse_args()
    sp = bitnet.sp_tokenizer()
    tgt_top = greedy(a.target, a.sets, sp, a.docs)
    print(f"target {a.target}: greedy = next text token " +
          ", ".join(f"{s} {np.mean(t == g):.3f}" for s, (t, g, _) in tgt_top.items()))
    print(f"{'draft':8s} {'set':12s} {'alpha':>6s}  tokens/pass: {'kmax 2':>7s} {'kmax 4':>7s} {'kmax 8':>7s}")
    for d in a.drafts:
        dr = greedy(d, a.sets, sp, a.docs)
        for s in a.sets:
            t3, g3, lens = tgt_top[s]
            td, gd, _ = dr[s]
            assert np.array_equal(g3, gd), "different documents"
            agree = t3 == td
            tp = [tokens_per_pass(agree, lens, k) for k in (2, 4, 8)]
            print(f"{d:8s} {s:12s} {agree.mean():6.3f}  {'':12s}{tp[0]:7.2f} {tp[1]:7.2f} {tp[2]:7.2f}",
                  flush=True)


if __name__ == "__main__":
    main()
