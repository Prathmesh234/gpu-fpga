"""Tree verification in the simulator (docs/speculative.md): each run verifies
a tree of drafts - siblings, branches, wrong and right nodes - and the host
keeps the longest path the chip's predictions confirm.

With the stand-in VPU (VpuNp) these check the mechanics: every tree shape
gives plain decoding's tokens and K/V. Bit-exactness is the reference VPU's
question (VpuRef, the RTL's model): it sums in 8 interleaved partial sums, so
only trees laid out with slot = depth (mod 8) reproduce plain decoding bit
for bit (tllm.host.tree.aligned_layout) - the last test checks that, the
board's long-context test checks it on the chip."""
import numpy as np
import pytest

from tllm import testing as g
from tllm.compiler.bitnet import BitnetProgram, machine
from tllm.compiler.common import pack_rows, quant_rows
from tllm.host.kvstore import SimHost
from tllm.iss.vpu_fast import VpuNp

S, KMAX = 64, 6
PROMPT = [1, 7, 20, 5, 9, 33, 2, 41, 17, 8, 3]          # 11 tokens: one prefill run, then the prompt's end
KW = dict(max_seq=S, chunk=64, kmax=KMAX, o_chunk=32, lm_chunk=20)


@pytest.fixture(scope="module")
def model():
    return g.tiny_model()


def build(model, **kw):
    prog = BitnetProgram(model, **KW, **kw)
    w = np.random.default_rng(99).normal(0, 1, size=(model.cfg.vocab_size, model.cfg.hidden)).astype(np.float32)
    q, sc = quant_rows(w, prog.cls_fmt)
    prog.cls_words, _ = pack_rows(q, prog.cls_fmt, sc)
    return prog


@pytest.fixture(scope="module")
def truth(model):
    """Plain decoding (on-board KV cache) and the host-KV chain run's K/V."""
    ngen = S - len(PROMPT) - 1
    out = machine(build(model), VpuNp()).run(PROMPT, ngen)
    prog = build(model, host_kv=True)
    host = SimHost(prog)
    assert machine(prog, VpuNp()).run(PROMPT, ngen, host=host) == out
    return PROMPT + out, host.kv


def tree_of(truth, rng, shape):
    """A tree builder: (seq, k) -> nodes [(token, parent)] mixing the true
    continuation with wrong tokens, in the given shape."""
    def build_tree(seq, k):
        nxt = truth[len(seq):]
        wrong = lambda t: (t + 1 + int(rng.integers(0, 60))) % 64      # noqa: E731
        nodes = []
        if shape == "chain-right" and nxt:
            nodes = [(t, i - 1) for i, t in enumerate(nxt[:k])]
        elif shape == "siblings":
            # a wrong first guess, then the right one with its continuation
            nodes = [(wrong(nxt[0]), -1)] if nxt else []
            if len(nxt) > 0:
                nodes.append((nxt[0], -1))
            for t in nxt[1:k - 1]:
                nodes.append((t, len(nodes) - 1))
        elif shape == "bushy":
            # right path of depth 2 under a wrong sibling, plus wrong leaves
            if len(nxt) >= 2:
                nodes = [(wrong(nxt[0]), -1), (nxt[0], -1), (wrong(nxt[1]), 1), (nxt[1], 1),
                         (wrong(nxt[0]), 0), (wrong(nxt[2]) if len(nxt) > 2 else 5, 3)]
        elif shape == "random":
            # random parents, the true path planted somewhere
            path_len = int(rng.integers(0, min(4, len(nxt)) + 1))
            nodes = [(nxt[0], -1)] if path_len else []
            for i in range(1, path_len):
                nodes.append((nxt[i], len(nodes) - 1))
            while len(nodes) < k:
                p = int(rng.integers(-1, len(nodes)))
                nodes.append((wrong(nodes[p][0] if p >= 0 else seq[-1]), p))
        return nodes[:k]
    return build_tree


@pytest.mark.parametrize("shape", ["chain-right", "siblings", "bushy", "random"])
def test_tree_runs_are_plain_decoding(model, truth, shape):
    seq_truth, kv_truth = truth
    ngen = len(seq_truth) - len(PROMPT)
    prog = build(model, host_kv=True, tree=True)
    m = machine(prog, VpuNp())
    host = SimHost(prog)
    out = m.run(PROMPT, ngen, host=host, tree=tree_of(seq_truth, np.random.default_rng(7), shape))
    assert out == seq_truth[len(PROMPT):]
    n = min(host.kv.n, kv_truth.n)                         # the positions both runs hold
    assert n >= len(seq_truth) - 2 * KMAX
    assert np.array_equal(host.kv.k[:n], kv_truth.k[:n]) and np.array_equal(host.kv.v[:n], kv_truth.v[:n])
    if shape != "chain-right":
        assert m.runs < ngen                 # the trees saved runs
    # the chip reports every slot's prediction from the current token on
    assert all(len(e) >= 1 for e in m.tree_emits)


def test_tree_rows(model):
    prog = build(model, host_kv=True, tree=True)
    base, words = prog.tree_rows(10, [-1, 0, 0, 1, 2])
    rows = words.view(np.float32).reshape(5, prog.TW)
    hd = prog.hd
    assert np.array_equal(rows[3, :2 * hd], prog.rope_rows[12])     # slot 3: depth 2
    assert np.array_equal(rows[4, :2 * hd], prog.rope_rows[12])     # slot 4: depth 2 (another branch)
    m4 = rows[4, 2 * hd:]
    assert list(m4[:5] == 0) == [True, False, True, False, True]   # itself, slot 2, the root
    assert base == prog.tt_base and base >= S * prog.TW


# ---- the host side: growing a tree and walking it (tllm.host.tree)

class ScriptedDrafter:
    """TreeDrafter's growth logic over a scripted 'model': the logits after a
    path are looked up from a table, so the tree it grows is predictable."""
    from tllm.host.tree import TreeDrafter as _T
    grow = _T.grow

    def __init__(self, table, branch=2, temp=1.0):
        self.table, self.branch, self.temp = table, branch, temp
        self.path_of = {}                                  # cache index -> the path to it

    def logits(self, path):
        z = np.full(16, -10.0)
        for t, l in self.table.get(tuple(path), {}).items():
            z[t] = l
        return z

    def sync(self, seq):
        self.P = len(seq) - 1
        self.path_of = {self.P: ()}
        return self.logits(())

    def step(self, tok, store_at, depth_pos, allowed):
        parent = max(a for a in allowed if a != store_at)  # the nearest ancestor
        path = self.path_of[parent] + (tok,)
        self.path_of[store_at] = path
        assert depth_pos == self.P + len(path)              # RoPE at the node's depth
        return self.logits(path)


def test_grow_is_best_first_and_sharpening_deepens():
    # after the root: token 1 (p ~0.6) or 2 (~0.4); after 1: token 3 (~0.9); after 2: token 4
    table = {(): {1: 0.0, 2: -0.4}, (1,): {3: 0.0, 5: -2.2}, (2,): {4: 0.0}, (1, 3): {6: 0.0, 7: -0.1}}
    flat = ScriptedDrafter(table, branch=2, temp=1.0).grow([9, 9], 4)
    sharp = ScriptedDrafter(table, branch=2, temp=0.1).grow([9, 9], 4)
    for nodes in (flat, sharp):
        assert all(p < i for i, (_, p) in enumerate(nodes))  # parents come first
    assert flat[:3] == [(1, -1), (3, 0), (2, -1)]            # the second choice before depth 3
    assert sharp[:3] == [(1, -1), (3, 0), (6, 1)]             # sharpened: deeper on the likely path


def test_walk():
    from tllm.host.tree import walk
    nodes = [(5, -1), (6, -1), (7, 1), (8, 1), (9, 3)]       # root -> {5, 6 -> {7, 8 -> 9}}
    assert walk(nodes, [6, 0, 8, 0, 9, 2]) == ([1, 3, 4], 2)  # 6, 8, 9 confirmed, then the chip's 2
    assert walk(nodes, [4, 0, 0, 0, 0, 0]) == ([], 4)          # the first guesses both wrong
    assert walk([], [3]) == ([], 3)


def test_merge_chain():
    from tllm.host.tree import merge_chain
    nodes = [(5, -1), (6, -1), (7, 0)]                         # root -> {5 -> 7, 6}
    assert merge_chain(nodes, [5, 7, 9, 4], 5) == nodes + [(9, 2), (4, 3)]   # shares 5, 7
    assert merge_chain(nodes, [8, 1], 4) == nodes + [(8, -1)]                  # the budget stops it
    assert all(p < i for i, (_, p) in enumerate(merge_chain(nodes, [6, 2, 3], 6)))


def test_aligned_layout():
    from tllm.host.tree import aligned_layout
    # main chain 5 -> 6 -> 7, an alternative 9 at depth 1 with its child 8
    nodes = [(5, -1), (6, 0), (7, 1), (9, -1), (8, 3)]
    out = aligned_layout(nodes, 12)
    assert out[:3] == [(5, -1), (6, 0), (7, 1)]
    assert out[8] == (9, -1) and out[9] == (8, 8)              # slots 9, 10 = depths 1, 2
    assert all(t == -1 for t, _ in out[3:8])                    # placeholders
    assert aligned_layout(nodes, 9) is None                     # no slot 10 for depth 2
    assert aligned_layout([(1, -1), (2, -1), (3, -1)], 14) is None   # three nodes at depth 1


def test_aligned_trees_are_bit_exact_with_the_reference_vpu(model):
    """The reference VPU sums in 8 interleaved partial sums: only trees whose
    nodes sit at slot = depth (mod 8) give plain decoding's exact K/V. The
    accepted path here runs through the alternative slots 9.. (a wrong main
    chain beside it)."""
    from tllm.host.tree import aligned_layout
    from tllm.iss.vpu import VpuRef
    kmax, ngen = 12, 24
    kw = dict(KW, kmax=kmax)
    plain_prog = BitnetProgram(model, **kw, host_kv=True)
    tree_prog = BitnetProgram(model, **kw, host_kv=True, tree=True)
    w = np.random.default_rng(99).normal(0, 1, size=(model.cfg.vocab_size, model.cfg.hidden)).astype(np.float32)
    for p in (plain_prog, tree_prog):
        q, sc = quant_rows(w, p.cls_fmt)
        p.cls_words, _ = pack_rows(q, p.cls_fmt, sc)
    plain = SimHost(plain_prog)
    truth = PROMPT + machine(plain_prog, VpuRef()).run(PROMPT, ngen, host=plain)

    def tree(seq, k):
        nxt = truth[len(seq):] + [0, 0, 0]
        wrong = [(t + 13) % 64 for t in nxt]
        nodes = [(wrong[0], -1), (wrong[1], 0), (wrong[2], 1), (nxt[0], -1), (nxt[1], 3), (nxt[2], 4)]
        out = aligned_layout(nodes, k)
        return out if out is not None else [(nxt[0], -1)][:k]

    host = SimHost(tree_prog)
    m = machine(tree_prog, VpuRef())
    out = m.run(PROMPT, ngen, host=host, tree=tree)
    assert out == truth[len(PROMPT):]
    n = min(host.kv.n, plain.kv.n)
    assert n >= len(truth) - 2 * kmax
    bad = [q for q in range(n) if not (np.array_equal(host.kv.k[q], plain.kv.k[q])
                                       and np.array_equal(host.kv.v[q], plain.kv.v[q]))]
    assert bad == []
    assert m.runs < ngen // 2                                   # paths of 4 tokens a run


def test_lookup_goes_first_in_aligned_trees():
    # the text so far repeats "9 1": prompt lookup proposes 3 6 2 ...; the model's
    # first choice after the root is 3 too, so the lookup chain is the main chain
    seq = [9, 1, 3, 6, 2, 5, 9, 1]
    table = {(): {3: 0.0, 2: -0.5}, (3,): {7: 0.0}, (2,): {4: 0.0}}
    nodes = ScriptedDrafter(table, branch=2, temp=1.0).grow(seq, 10, lookup=4, align=8)
    assert nodes[:4] == [(3, -1), (6, 0), (2, 1), (5, 2)]        # 3 6 2 5 from the text
    assert (2, -1) in nodes                                     # the model's second choice beside it
    # no lookup when the model disagrees on the first token
    nodes = ScriptedDrafter({(): {2: 0.0, 3: -3.0}}, branch=1, temp=1.0).grow(seq, 3, lookup=4, align=8)
    assert nodes[0] == (2, -1)


def test_aligned_layout_three_lanes():
    from tllm.host.tree import aligned_layout
    # three nodes at depth 1 need slots 1, 9, 17; a child of the lane-2 node goes to 18
    nodes = [(5, -1), (6, -1), (7, -1), (8, 2)]
    out = aligned_layout(nodes, 24)
    assert out[0] == (5, -1) and out[8] == (6, -1) and out[16] == (7, -1) and out[17] == (8, 16)
    assert aligned_layout(nodes, 17) is None                    # no slot 18
    # the same tree in any order the growth may add it lays out the same way
    assert all(p < i for i, (_, p) in enumerate(out))
