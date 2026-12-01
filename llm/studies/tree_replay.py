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
"""
import argparse
import heapq

import numpy as np

from draft_replay import CASES
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # this repo's tllm, not an installed one

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # this repo's tllm, not an installed one

from tllm.models import bitnet  # noqa: E402
from tllm.models.llama2c import causal_attention, rmsnorm  # noqa: E402
from tllm.models.quant import linear  # noqa: E402


class TreeDrafter:
    """BitNet-xl with its KV cache for the accepted text, and tree steps on top."""

    def __init__(self, which="xl", max_len=400):
        self.m = bitnet.Bitnet(which)
        self.cache = self.m.new_cache(max_len)
        self.seq = []                      # tokens whose K/V the cache holds at 0..len-1

    def sync(self, seq):
        """Cache the K/V of seq[:-1] and run seq[-1] (the root); returns its logits."""
        p = 0
        while p < min(len(self.seq), len(seq) - 1) and self.seq[p] == seq[p]:
            p += 1
        logits = self.m.forward(np.array([seq[p:]]), self.cache, p)[0, -1]
        self.seq = list(seq)
        return logits

    def step(self, tok, store_at, depth_pos, allowed):
        """One tree node: token tok, K/V stored at cache index store_at, RoPE
        position depth_pos; it attends to the cache indices in `allowed`."""
        m, cfg = self.m, self.m.cfg
        H, hd, eps = cfg.n_heads, cfg.head_size, cfg.rms_eps
        x = m.embed[np.array([[tok]])]
        pos = np.array([depth_pos])
        S = store_at + 1
        mask = np.ones((1, S), bool)                     # True: not attended
        mask[0, list(allowed)] = False
        for i, L in enumerate(m.layers):
            h = rmsnorm(x, L["input"], eps)
            q = linear(h, L["q"], 8).reshape(1, 1, H, hd)
            k = linear(h, L["k"], 8).reshape(1, 1, cfg.n_kv_heads, hd)
            v = linear(h, L["v"], 8).reshape(1, 1, cfg.n_kv_heads, hd)
            q, k = m.rope(q, pos), m.rope(k, pos)
            self.cache.store(i, store_at, k, v)
            a = causal_attention(q, self.cache, i, S, mask, m.attn_int8)
            a = rmsnorm(a, L["inner"], eps)
            x = x + linear(a, L["o"], 8)
            h = rmsnorm(x, L["post"], eps)
            g = linear(h, L["gate"], 8)
            with np.errstate(over="ignore"):
                g = g * (np.float32(1.0) / (np.float32(1.0) + np.exp(-g))) * linear(h, L["up"], 8)
            g = rmsnorm(g, L["ffn"], eps)
            x = x + linear(g, L["down"], 8)
        return linear(rmsnorm(x, m.final_norm, eps), m.lm_head, m.act_bits_head)[0, 0]


def log_softmax(z):
    z = z.astype(np.float64)
    z = z - z.max()
    return z - np.log(np.exp(z).sum())


def grow_tree(d, seq, n_nodes, branch, temp=1.0):
    """Up to n_nodes draft nodes after seq[-1]: [(token, parent, depth)], parent
    -1 = the root (the current token)."""
    P = len(seq) - 1                                     # the root's position
    lp = log_softmax(d.sync(seq) / temp)
    cand = []                                            # (-path log-prob, order, parent, token)
    order = 0
    for t in np.argsort(-lp)[:branch]:
        heapq.heappush(cand, (-lp[t], order, -1, int(t)))
        order += 1
    nodes = []
    while cand and len(nodes) < n_nodes:
        nlp, _, parent, tok = heapq.heappop(cand)
        depth = 1 if parent < 0 else nodes[parent][2] + 1
        nodes.append((tok, parent, depth))
        if len(nodes) == n_nodes:
            break
        i = len(nodes) - 1
        anc, a = [], parent                              # cache indices of its ancestors
        while a >= 0:
            anc.append(P + 1 + a)
            a = nodes[a][1]
        allowed = list(range(P + 1)) + anc + [P + 1 + i]
        lpc = log_softmax(d.step(tok, P + 1 + i, P + depth, allowed) / temp)
        for t in np.argsort(-lpc)[:branch]:
            heapq.heappush(cand, (nlp - lpc[t], order, i, int(t)))
            order += 1
    return nodes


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


def passes(d, prompt, ref, kmax, branch, temp=1.0, siblings=0):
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
            nodes = grow_tree(d, seq, n_nodes, branch, temp)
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
    a = ap.parse_args()
    sp = bitnet.sp_tokenizer()
    d = TreeDrafter("xl")
    for name, (text, ref) in CASES.items():
        prompt = [bitnet.BOS] + sp.encode(text)
        for kmax in a.kmax:
            for branch in a.branch:
                for temp in (a.temp if branch > 1 else [1.0]):
                    per = passes(d, prompt, ref, kmax, branch, temp)
                    kind = "chain" if branch == 1 else f"tree, top-{branch}, temp {temp:g}"
                    print(f"{name:18s} kmax {kmax:2d}  {kind:24s} {len(per):2d} passes "
                          f"({len(ref) / len(per):.1f} per pass)  {per}", flush=True)
            for s in a.siblings:
                per = passes(d, prompt, ref, kmax, 1, siblings=s)
                print(f"{name:18s} kmax {kmax:2d}  {'chain + ' + str(s) + ' siblings':24s} {len(per):2d} passes "
                      f"({len(ref) / len(per):.1f} per pass)  {per}", flush=True)


if __name__ == "__main__":
    main()
