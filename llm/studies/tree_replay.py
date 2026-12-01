#!/usr/bin/env python3
"""Tree drafts: how many 3B weight passes if each pass verified a tree of
drafts instead of a chain? (docs/ablations/tree_drafts.md)

A pass verifies a batch of up to kmax positions. Today the batch is a chain:
the current token, then the draft model's greedy continuation. A tree spends
the same slots on alternatives where the draft model is unsure: its second
choice after the current token, a branch after that, ... The chip would keep
the longest path whose tokens are its own greedy choices, so a pass yields
(that path's length + 1) tokens.

Only the 3B's greedy tokens are needed (draft_replay.py's cases, produced on
the board): a path is accepted exactly when its tokens are a prefix of the
true continuation, so the replay is exact - nothing about the 3B off that path
matters.

The tree is grown best-first by the draft model's probability of the whole
path (as in EAGLE-2): each step adds the most probable candidate, runs the
draft model on it - with a tree attention mask (the past, its ancestors,
itself) and RoPE at its depth - and offers its top children as candidates.
branch=1 is the plain chain, the replay of today's drafting (it reproduces
draft_replay.py's BitNet-xl pass counts). --temp T < 1 sharpens the draft
model's probabilities before they rank the candidates: its first choice
agrees with the 3B more often than its probability says, so unsharpened
ranking spends slots on side branches the chain needed.

  .venv/bin/python studies/tree_replay.py [--kmax 12 15] [--branch 1 4] [--temp 1 0.5] [--siblings 3]
  .venv/bin/python studies/tree_replay.py --more ...   # also 8 more prompts (below)

--more adds PROMPTS, whose continuations the float 3B generates once (40
greedy tokens each, cached in cache/tree_replay_more.json): a stand-in for the
chip's own greedy tokens, which differ from the float model's only where two
logits nearly tie - fine for comparing drafting policies, not for predicting
exact pass counts on the board.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # this repo's tllm, not an installed one
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))                     # draft_replay's cases

import json  # noqa: E402

from draft_replay import CASES  # noqa: E402
from tllm import paths  # noqa: E402
from tllm.host.tree import TreeDrafter  # noqa: E402
from tllm.models import bitnet  # noqa: E402

PROMPTS = [
    "The theory of relativity states that",
    "My favorite food is",
    "In 1492, Columbus",
    "The best way to learn programming is",
    "def fibonacci(n):",
    "Q: What is the boiling point of water?\nA:",
    "The three primary colors are",
    "Once upon a time there was a dragon who",
]


def more_cases(n_tokens=40):
    """PROMPTS with the float 3B's greedy continuations (generated once, cached)."""
    import os
    path = os.path.join(paths.CACHE, "tree_replay_more.json")
    cases = json.load(open(path)) if os.path.exists(path) else {}
    todo = [p for p in PROMPTS if p not in cases]
    if todo:
        sp = bitnet.sp_tokenizer()
        m = bitnet.Bitnet("3B")
        for p in todo:
            toks = [bitnet.BOS] + sp.encode(p)
            cases[p] = m.generate(toks, n_tokens)[len(toks):]
            print(f"3B: {p!r} -> {sp.decode(cases[p])!r}", flush=True)
            json.dump(cases, open(path, "w"))
        del m
    return {p[:18]: (p, cases[p]) for p in PROMPTS}


def chain_siblings(d, seq, n_nodes, n_sib):
    """The chain, shortened by n_sib, plus the draft model's second choice at
    depths 1..n_sib as leaves: the same draft-model work as the chain (the
    chain's steps already give every second choice)."""
    P = len(seq) - 1
    n_sib = min(n_sib, n_nodes // 2)
    logits = d.sync(seq)
    nodes, second = [], []
    for i in range(n_nodes - n_sib):
        order = np.argsort(-logits)
        nodes.append((int(order[0]), i - 1, i + 1))
        second.append((int(order[1]), i - 1, i + 1))
        if i + 1 < n_nodes - n_sib:
            allowed = list(range(P + 1 + i + 1))                # a chain: everything before it
            logits = d.step(int(order[0]), P + 1 + i, P + 1 + i, allowed)
    return nodes + second[:n_sib]


def accepted(nodes, truth):
    """Length of the longest tree path that is a prefix of truth."""
    node, n = -1, 0
    while n < len(truth):
        nxt = next((i for i, (t, par, _) in enumerate(nodes) if par == node and t == truth[n]), None)
        if nxt is None:
            break
        node, n = nxt, n + 1
    return n


def passes(d, prompt, ref, kmax, branch, temp=1.0, siblings=0, lookup=0, align=None):
    """Weight passes to produce ref after prompt; tokens per pass."""
    seq, got, per = list(prompt), 0, []
    while got < len(ref):
        first = len(prompt) if not per else 1           # the first run carries the whole prompt
        n_nodes = kmax - first
        if n_nodes <= 0:
            nodes = []
        elif siblings:
            nodes = chain_siblings(d, seq, n_nodes, siblings)
        else:
            nodes = [(t, p, 0) for t, p in d.grow(seq, n_nodes, branch, temp, lookup=lookup, align=align)]
        n = min(accepted(nodes, ref[got:]) + 1, len(ref) - got)
        seq += ref[got:got + n]
        got += n
        per.append(n)
    return per


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--kmax", type=int, nargs="+", default=[12, 15])
    ap.add_argument("--branch", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--temp", type=float, nargs="+", default=[1.0])
    ap.add_argument("--siblings", type=int, nargs="*", default=[],
                    help="also: the chain with the second choices at depths 1..S as leaves")
    ap.add_argument("--lookup", type=int, default=0,
                    help="trees: up to this many nodes for the prompt-lookup continuation (tllm.host.tree)")
    ap.add_argument("--align", action="store_true",
                    help="trees laid out bit-exactly (slot = depth mod 8, tllm.host.tree.aligned_layout)")
    ap.add_argument("--more", action="store_true", help="also the 8 PROMPTS with the float 3B's continuations")
    ap.add_argument("--only-more", action="store_true", help="only those")
    a = ap.parse_args()
    cases = {} if a.only_more else dict(CASES)
    if a.more or a.only_more:
        cases.update(more_cases())                   # before the draft model: the 3B needs the memory
    sp = bitnet.sp_tokenizer()
    d = TreeDrafter("xl", 400)
    totals = {}
    for name, (text, ref) in cases.items():
        prompt = [bitnet.BOS] + sp.encode(text)
        for kmax in a.kmax:
            for branch in a.branch:
                for temp in (a.temp if branch > 1 else [1.0]):
                    per = passes(d, prompt, ref, kmax, branch, temp, lookup=a.lookup if branch > 1 else 0,
                                 align=8 if (a.align and branch > 1) else None)
                    kind = "chain" if branch == 1 else (f"tree, top-{branch}, temp {temp:g}"
                                                        + (f", lookup {a.lookup}" if a.lookup else "")
                                                        + (", aligned" if a.align else ""))
                    print(f"{name:18s} kmax {kmax:2d}  {kind:24s} {len(per):2d} passes "
                          f"({len(ref) / len(per):.1f} per pass)  {per}", flush=True)
                    t = totals.setdefault((kmax, kind), [0, 0])
                    t[0] += len(per)
                    t[1] += len(ref)
            for s in a.siblings:
                per = passes(d, prompt, ref, kmax, 1, siblings=s)
                print(f"{name:18s} kmax {kmax:2d}  {'chain + ' + str(s) + ' siblings':24s} {len(per):2d} passes "
                      f"({len(ref) / len(per):.1f} per pass)  {per}", flush=True)
    for (kmax, kind), (n, toks) in totals.items():
        print(f"all texts          kmax {kmax:2d}  {kind:24s} {n:3d} passes for {toks} tokens "
              f"({toks / n:.2f} per pass)", flush=True)


if __name__ == "__main__":
    main()
