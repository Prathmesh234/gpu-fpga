#!/usr/bin/env python3
"""Ablation: could an entropy coder shrink the ternary weight stream?

The host streams every ternary weight of a BitNet model each weight pass,
base-3 packed: 5 trits per byte, 8/5 = 1.6 bits per weight. This measures how
far that is from the information content of the actual weights, tensor by
tensor (so memory stays at one tensor):

  H1          entropy of a single trit (zero / +1 / -1 frequencies)
  H5/5        entropy of the 5-trit groups the base-3 bytes hold, per trit
              (captures any dependence inside a group)
  H(next|prev) conditional entropy of a weight given its left neighbour in
              the row (order-1 context along the input dimension)

If all three sit near 1.6, base-3 packing is already near optimal and a
hardware entropy decoder would not pay for itself.
Result and discussion: docs/ablations/weight_entropy.md.

    .venv/bin/python studies/weight_entropy.py [large|xl|3B]       (default 3B)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # this repo's tllm, not an installed one

from tllm.models import bitnet  # noqa: E402


def entropy(p):
    """Shannon entropy in bits of a probability vector (zeros ignored)."""
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "3B"
    d = os.path.join(bitnet.CACHE, bitnet.REPOS[which])
    tensors = bitnet._Tensors(d)
    cfg = bitnet.BitnetConfig.from_json(os.path.join(d, "config.json"))
    total = dict(n=0, h1=0.0, h5=0.0, hc=0.0)
    per = {}
    for i in range(cfg.n_layers):
        for k, name in bitnet.PROJ.items():
            q = bitnet.ternary_absmean(tensors(f"model.layers.{i}.{name}.weight"), compact=True).q
            c = q.astype(np.int64) + 1                                  # trit codes 0, 1, 2
            n = c.size
            p1 = np.bincount(c.ravel(), minlength=3) / n
            rows = c.reshape(c.shape[0], -1)
            groups = rows[:, :rows.shape[1] // 5 * 5].reshape(-1, 5) @ np.array([81, 27, 9, 3, 1])
            p5 = np.bincount(groups, minlength=243) / len(groups)
            pairs = (rows[:, :-1] * 3 + rows[:, 1:]).ravel()
            pp = np.bincount(pairs, minlength=9).reshape(3, 3) / len(pairs)
            h_cond = entropy(pp.ravel()) - entropy(pp.sum(axis=1))      # H(next | prev)
            e = per.setdefault(k, dict(n=0, zero=0.0, h1=0.0, h5=0.0, hc=0.0))
            for acc in (e, total):
                acc["n"] += n
                acc["h1"] += entropy(p1) * n
                acc["h5"] += entropy(p5) / 5 * n
                acc["hc"] += h_cond * n
            e["zero"] += p1[1] * n
        print(f"layer {i + 1}/{cfg.n_layers}", file=sys.stderr, end="\r")
    print(file=sys.stderr)
    print(f"{which}: {total['n'] / 1e9:.2f} G ternary weights (base-3 packing spends 1.600 bit/weight)")
    print(f"{'proj':6s} {'zero %':>7s} {'H1':>7s} {'H5/5':>7s} {'H(next|prev)':>13s}")
    for k, e in per.items():
        n = e["n"]
        print(f"{k:6s} {100 * e['zero'] / n:7.2f} {e['h1'] / n:7.4f} {e['h5'] / n:7.4f} {e['hc'] / n:13.4f}")
    n = total["n"]
    print(f"{'all':6s} {'':7s} {total['h1'] / n:7.4f} {total['h5'] / n:7.4f} {total['hc'] / n:13.4f}")


if __name__ == "__main__":
    main()
