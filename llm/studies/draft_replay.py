#!/usr/bin/env python3
"""Replay speculative decoding against the 3B's real outputs: how many weight
passes would each (kmax, drafting policy) need?

The chip accepts drafts up to the first one that differs from its own greedy
token, then emits its own: a pass yields (accepted drafts + 1) tokens. Given
the tokens the 3B actually produced on the board (bit-exact with the
reference, so they are its greedy choices), this replays the host's drafting
exactly - same draft model, same prefixes - without the board. With kmax 8
and BitNet-xl it reproduces the board's pass counts (13 and 11).

  .venv/bin/python studies/draft_replay.py [--kmax 8 12 16]
"""
import argparse

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # this repo's tllm, not an installed one

from tllm.host.stream import DraftModel, lookup_drafts, with_lookup  # noqa: E402
from tllm.models import bitnet  # noqa: E402

# the 3B's tokens on the board (docs/results.md, docs/long_context.md)
CASES = {
    "factual, 60 tokens": ("The capital of France is", [
        3681, 29889, 739, 338, 278, 10150, 4272, 297, 3444, 322, 278, 1473, 10150, 4272, 297, 4092, 29889,
        739, 338, 278, 7483, 310, 278, 4234, 322, 278, 10150, 4272, 297, 278, 7824, 7761, 29889, 739, 338,
        278, 7483, 310, 278, 4234, 322, 278, 10150, 4272, 297, 278, 7824, 7761, 29889, 739, 338, 278, 7483,
        310, 278, 4234, 322, 278, 10150, 4272]),
    "story, 25 tokens": ("Once upon a time", [
        29892, 727, 471, 263, 2217, 7826, 1058, 10600, 297, 263, 2217, 3699, 297, 278, 25013, 29889, 2296,
        750, 263, 5697, 11203, 4257, 349, 335, 29889]),
}


def passes(prompt, ref, kmax, propose):
    """Weight passes to produce ref after prompt, and tokens per pass."""
    seq, got, per = list(prompt), 0, []
    while got < len(ref):
        first = len(prompt) if not per else 1          # the first run carries the whole prompt
        k = kmax - first
        drafts = list(propose(seq, k))[:k] if k > 0 else []
        acc = 0
        while acc < len(drafts) and got + acc < len(ref) and drafts[acc] == ref[got + acc]:
            acc += 1
        n = min(acc + 1, len(ref) - got)
        seq += ref[got:got + n]
        got += n
        per.append(n)
    return per


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--kmax", type=int, nargs="+", default=[8, 12, 16])
    a = ap.parse_args()
    sp = bitnet.sp_tokenizer()
    xl = DraftModel("xl", 300)
    policies = {
        "BitNet-xl": xl.propose,
        "prompt lookup, else xl": lambda s, k: lookup_drafts(s, k) or xl.propose(s, k),
        "xl, lookup where they agree": with_lookup(xl.propose),
    }
    for name, (text, ref) in CASES.items():
        prompt = [bitnet.BOS] + sp.encode(text)
        for kmax in a.kmax:
            for pol, propose in policies.items():
                per = passes(prompt, ref, kmax, propose)
                print(f"{name:18s} kmax {kmax:2d}  {pol:28s} {len(per):2d} passes "
                      f"({len(ref) / len(per):.1f} per pass)  {per}", flush=True)


if __name__ == "__main__":
    main()
