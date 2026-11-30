"""Long-context mode (host-held KV, docs/long_context.md) in the simulator.

The tiny model's whole KV cache fits on the board at any length, so the
normal program is the reference: with the K/V kept on the host and streamed
back every run, the chip must produce exactly the same tokens - past the
32 positions the 3B's on-board cache allows, with and without drafts."""
import numpy as np
import pytest

from tllm import testing as g
from tllm.compiler.bitnet import BitnetProgram, machine
from tllm.compiler.common import pack_rows, quant_rows
from tllm.host.kvstore import KVStore, SimHost
from tllm.iss.vpu_fast import VpuNp

S, KMAX = 64, 4
PROMPT = [1, 7, 20, 5, 9, 33, 2, 41, 17, 8, 3]          # 11 tokens: two prefill runs, then the prompt's end
KW = dict(max_seq=S, chunk=64, kmax=KMAX, o_chunk=32, lm_chunk=20)


@pytest.fixture(scope="module")
def model():
    return g.tiny_model()


def build(model, **kw):
    """The tiny model with its own random classifier (the tied one makes this
    random model repeat a single token, which would not exercise attention)."""
    prog = BitnetProgram(model, **KW, **kw)
    w = np.random.default_rng(99).normal(0, 1, size=(model.cfg.vocab_size, model.cfg.hidden)).astype(np.float32)
    q, sc = quant_rows(w, prog.cls_fmt)
    prog.cls_words, _ = pack_rows(q, prog.cls_fmt, sc)
    return prog


@pytest.fixture(scope="module")
def truth(model):
    """Plain decoding with the on-board KV cache."""
    out = machine(build(model), VpuNp()).run(PROMPT, S - len(PROMPT))
    assert len(set(out)) >= 5, out          # varied enough to depend on attention
    return out


def run_hostkv(model, ngen, drafts=None):
    prog = build(model, host_kv=True)
    m = machine(prog, VpuNp())
    host = SimHost(prog)
    return m.run(PROMPT, ngen, drafts=drafts, host=host), host, m


def test_same_tokens_without_drafts(model, truth):
    ngen = S - len(PROMPT)
    out, host, m = run_hostkv(model, ngen)
    assert out == truth[:ngen]
    assert host.kv.n == S - 1                # every position but the last emitted token's


def test_same_tokens_with_drafts(model, truth):
    """Two right drafts and a wrong one per run: partial acceptance, and the
    run that ends the prompt carries drafts too."""
    seqlen = len(PROMPT)

    def drafts(seq):
        i = len(seq) - seqlen
        d = truth[i:i + 2] + [(truth[i + 2] + 1) % 64 if i + 2 < len(truth) else 0]
        return d[:max(0, S - len(seq) - 1)]
    ngen = S - len(PROMPT) - 4
    out, host, m = run_hostkv(model, ngen, drafts=drafts)
    assert out == truth[:ngen]
    assert m.runs < ngen                     # the drafts were used


def test_corrupt_block_changes_tokens(model, truth, monkeypatch):
    """The streamed past is really what the chip attends over: dropping the
    newest past position's K row and V scale from every block changes the output."""
    orig = KVStore.block

    def bad(self, L, H, pos):
        b = orig(self, L, H, pos)
        vs = self.prog.wb_layout(self.prog.wb_n(pos))[2]
        b[(pos - 1) * self.prog.k_row:pos * self.prog.k_row] = 0
        b[vs + pos - 1] = 0
        return b
    monkeypatch.setattr(KVStore, "block", bad)
    out, _, _ = run_hostkv(model, 20)
    assert out != truth[:20]


def test_block_layout(model):
    """A block holds exactly what the chip's own cache would: K rows, V
    transposed (byte j of row d = V_j[d]), V scales; the batch's part is zero."""
    prog = build(model, host_kv=True)
    kv = KVStore(prog)
    rng = np.random.default_rng(0)
    for p in range(10):
        kv.put(p, rng.integers(0, 2**32, size=prog.kv_store_words, dtype=np.uint64).astype(np.uint32))
    pos = 10
    Rv, vt, vs, words = prog.wb_layout(prog.wb_n(pos))
    b = kv.block(1, 2, pos)
    assert len(b) == words
    kr = prog.k_row
    assert np.array_equal(b[:pos * kr].reshape(pos, kr), kv.k[:pos, 1, 2])
    assert not b[pos * kr:vt].any()
    vbytes = b[vt:vs].view(np.uint8).reshape(prog.hd, 4 * Rv)
    for j in range(pos):
        assert np.array_equal(vbytes[:, j], kv.v[j, 1, 2, 1:].view(np.uint8))
    assert not vbytes[:, pos:].any()
    assert np.array_equal(b[vs:vs + pos], kv.v[:pos, 1, 2, 0])
