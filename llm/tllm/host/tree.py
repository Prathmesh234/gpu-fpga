"""Tree drafts (docs/ablations/tree_drafts.md): instead of a chain, each run
verifies a tree of guesses - the draft model's alternatives where it is
unsure - and the host keeps the longest path the chip confirms.

  TreeDrafter   a BitNet draft model that grows trees: best-first by the
                (sharpened) probability of the whole path, one draft-model
                step per node, each with a tree attention mask and RoPE at
                its depth
  walk          the accepted path, given the chip's prediction at every slot

A tree is a list of nodes [(token, parent)] in batch-slot order: parent -1
is the current token (the root), else an earlier node - so a node's parent
always sits in an earlier slot. Token -1 is a placeholder (see layout).

Bit-exactness and the slot layout. The VPU sums the softmax's exponentials
in NACC = 8 interleaved partial sums (element i into sum i mod 8). A masked
slot adds an exact 0, but a node computed in slot s instead of at its depth
d puts its ancestors' terms into other partial sums than plain decoding
would, and the rounding can differ in the last bit. So a tree is exactly
plain decoding only if every node's slot (counted from the root) is its
depth modulo 8. aligned_layout places a tree that way - depth d in slot d or
d + 8 - with placeholders where a slot must stay empty; grow(align=8) only
grows trees that fit.
"""
NACC = 8      # the VPU's interleaved partial sums (tllm/iss/vpu.py)
import heapq

import numpy as np


def log_softmax(z):
    z = np.asarray(z, np.float64)
    z = z - z.max()
    return z - np.log(np.exp(z).sum())


class TreeDrafter:
    """A host model (BitNet large / xl) with its KV cache kept for the accepted
    text and tree steps on top of it. It only guesses: the chip decides."""

    def __init__(self, which="xl", max_len=2048, branch=4, temp=0.5, fast=False):
        """fast: the ternary weights kept as float32 (no int8 conversion per
        matmul): the same trees 2-4x sooner, ~3.6 GB more RAM for BitNet-xl."""
        from tllm.models import bitnet
        self.m = bitnet.Bitnet(which, compact=not fast)
        self.cache = self.m.new_cache(max_len)
        self.seq = []                         # tokens whose K/V the cache holds at 0..len-1
        self.branch, self.temp = branch, temp

    def sync(self, seq):
        """Cache the K/V of seq[:-1] (recomputing from the first change) and
        run seq[-1], the root: its logits."""
        p = 0
        while p < min(len(self.seq), len(seq) - 1) and self.seq[p] == seq[p]:
            p += 1
        logits = self.m.forward(np.array([seq[p:]]), self.cache, p)[0, -1]
        self.seq = list(seq)
        return logits

    def step(self, tok, store_at, depth_pos, allowed):
        """One node: token tok, its K/V at cache index store_at, RoPE at
        position depth_pos; it attends to the cache indices in `allowed`."""
        from tllm.models.llama2c import causal_attention, rmsnorm
        from tllm.models.quant import linear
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

    def grow(self, seq, n_nodes, branch=None, temp=None, lookup=0, align=None):
        """Up to n_nodes nodes after seq[-1], best-first by path probability
        (log-probabilities divided by temp: < 1 sharpens, so the tree stays
        deep where the draft model is right). branch=1 is the chain.
        lookup > 0: the prompt-lookup continuation (the tokens that followed
        the last ones earlier in the text) joins the tree when it agrees with
        the draft model's first choice and is longer than one token (as
        stream.with_lookup does for chains): with align, it is grown first,
        as the main chain, and the draft model's alternatives around it;
        without, up to `lookup` nodes of it are merged into the tree.
        align=8 (NACC): only trees that aligned_layout can place, returned in
        that layout - bit-exact with plain decoding on the chip."""
        branch, temp = branch or self.branch, temp or self.temp
        if n_nodes <= 0:
            return []
        look = []
        if lookup:
            from tllm.host.stream import lookup_drafts
            look = lookup_drafts(seq, n_nodes)
        if len(look) > 1 and not align:
            nodes = self.grow(seq, n_nodes - min(lookup, len(look)), branch, temp)
            return merge_chain(nodes, look, n_nodes)
        P = len(seq) - 1                                 # the root's position
        lp = log_softmax(self.sync(seq) / temp)
        if len(look) < 2 or int(np.argmax(lp)) != look[0]:
            look = []                                    # lookup joins only where the model agrees
        FIRST = -1e6                                     # queue priority of the lookup chain: before all
        # candidates: (queue priority, order, parent, token, path log-prob, index in look or -1)
        cand, order = [], 0
        for t in np.argsort(-lp)[:branch]:
            if look and int(t) == look[0]:
                continue
            heapq.heappush(cand, (-lp[t], order, -1, int(t), -lp[t], -1))
            order += 1
        if look:
            heapq.heappush(cand, (FIRST, order, -1, look[0], -lp[look[0]], 0))
            order += 1
        nodes = []
        while cand and len(nodes) < n_nodes:
            _, _, parent, tok, nlp, li = heapq.heappop(cand)
            depth = 1 if parent < 0 else nodes[parent][2] + 1
            if align and aligned_layout([(t, p) for t, p, _ in nodes] + [(tok, parent)], n_nodes, align) is None:
                continue                                 # no slot for it: skip this candidate
            nodes.append((tok, parent, depth))
            if len(nodes) == n_nodes:
                break
            i, anc, a = len(nodes) - 1, [], parent      # cache indices of its ancestors
            while a >= 0:
                anc.append(P + 1 + a)
                a = nodes[a][1]
            allowed = list(range(P + 1)) + anc + [P + 1 + i]
            lpc = log_softmax(self.step(tok, P + 1 + i, P + depth, allowed) / temp)
            nxt_look = look[li + 1] if (li >= 0 and li + 1 < len(look)) else None
            for t in np.argsort(-lpc)[:branch]:
                if int(t) != nxt_look:
                    heapq.heappush(cand, (nlp - lpc[t], order, i, int(t), nlp - lpc[t], -1))
                    order += 1
            if nxt_look is not None:
                heapq.heappush(cand, (FIRST + li + 1, order, i, nxt_look, nlp - lpc[nxt_look], li + 1))
                order += 1
        nodes = [(t, p) for t, p, _ in nodes]
        return aligned_layout(nodes, n_nodes, align) if align else nodes


def aligned_layout(nodes, n_slots, nacc=NACC):
    """Place a tree so that each node's slot (1-based after the root) equals
    its depth modulo nacc: depth d goes to slot d (the main chain: its parent
    must sit in slot d - 1) or d + nacc (any depth-(d-1) parent), within
    n_slots slots. Empty slots below the last used one become placeholders
    (token -1, a child of the root that no node attends to and walk never
    follows). Returns the nodes in slot order, or None if the tree does not fit."""
    depth = []
    for t, p in nodes:
        depth.append(1 if p < 0 else depth[p] + 1)
    slot_of = {}                                         # node index -> slot (1-based)
    for d in range(1, max(depth, default=0) + 1):
        at_d = [i for i in range(len(nodes)) if depth[i] == d]
        main_parent = 0 if d == 1 else next((s for i, s in slot_of.items() if s == d - 1), None)
        main = [i for i in at_d if (nodes[i][1] < 0 and d == 1) or
                (nodes[i][1] >= 0 and slot_of.get(nodes[i][1]) == main_parent and main_parent)]
        free = [d] if (main and d <= n_slots) else []
        if d + nacc <= n_slots:
            free.append(d + nacc)
        if len(at_d) > len(free):
            return None
        if main and d <= n_slots:
            slot_of[main[0]] = d
            rest = [i for i in at_d if i != main[0]]
        else:
            rest = at_d
        for i in rest:
            if d + nacc > n_slots or (d + nacc) in slot_of.values():
                return None
            slot_of[i] = d + nacc
    if not slot_of:
        return []
    out = [(-1, -1)] * max(slot_of.values())             # placeholders: children of the root
    for i, s in slot_of.items():
        p = nodes[i][1]
        out[s - 1] = (nodes[i][0], -1 if p < 0 else slot_of[p] - 1)
    return out


def merge_chain(nodes, chain, n_nodes):
    """Add a chain of tokens after the root to a tree: follow its nodes while
    they agree, then append new ones, up to n_nodes in all."""
    nodes = list(nodes)
    at = -1
    for t in chain:
        nxt = next((i for i, (tok, p) in enumerate(nodes) if p == at and tok == t), None)
        if nxt is None:
            if len(nodes) >= n_nodes:
                break
            nodes.append((t, at))
            nxt = len(nodes) - 1
        at = nxt
    return nodes


def walk(nodes, preds):
    """The accepted path through a tree: preds[0] is the chip's prediction
    after the root, preds[1 + i] after node i. Returns (node indices of the
    path, the chip's token after it)."""
    path, at = [], -1
    while True:
        want = preds[at + 1]
        nxt = next((i for i, (t, p) in enumerate(nodes) if p == at and t == want), None)
        if nxt is None:
            return path, want
        path.append(nxt)
        at = nxt
