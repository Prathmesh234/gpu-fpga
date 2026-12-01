"""Tree verification, full chip (docs/speculative.md): long-context mode with
'V 7', the tiny BitNet-shaped model, and a tree of drafts per run - a wrong
first guess beside the right one, a right branch under it, wrong leaves.
Before each run the host
  1. waits for the previous run's 0xFFFE marker,
  2. reads back the K/V of the positions that run made final, each from its
     batch slot ('R'; the slots of the accepted path, checked byte for byte),
  3. writes the run's tree table ('W': per slot its RoPE row and attention mask),
  4. sends the run's position ('P'), its program ('I'), the nodes' tokens
     ('D') and the stream.
The chip reports every slot's prediction from the current token on; the
expected list is the simulator's (Machine.tree_emits), and the simulator's
host walks the trees exactly as tllm.host.stream does. 'P' 0xFFFF ends it.
Writes the conversation for hw/sim/tb/tb_ring.sv (record types: see there).
  .venv/bin/python hw/sim/vectors/gen_tree_test.py [ngen]"""
import os
import struct
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))

import numpy as np  # noqa: E402

from tllm import isa, paths  # noqa: E402
from tllm import testing as g  # noqa: E402
from tllm.compiler.bitnet import BitnetProgram, machine  # noqa: E402
from tllm.compiler.common import image_to_array, pack_rows, quant_rows  # noqa: E402
from tllm.host.kvstore import SimHost  # noqa: E402
from tllm.iss.vpu import VpuRef  # noqa: E402

ngen = int(sys.argv[1]) if len(sys.argv) > 1 else 12
S, kmax, ring_lg = 32, 6, 13
model = g.tiny_model()
prompt = [1, 7, 20, 5, 9, 33, 2, 41, 17, 8, 3]        # one prefill run, then the run that ends the prompt


def build(**kw):
    prog = BitnetProgram(model, max_seq=S, chunk=64, kmax=kmax, o_chunk=32, lm_chunk=20, **kw)
    w = np.random.default_rng(99).normal(0, 1, size=(model.cfg.vocab_size, model.cfg.hidden)).astype(np.float32)
    q, sc = quant_rows(w, prog.cls_fmt)
    prog.cls_words, _ = pack_rows(q, prog.cls_fmt, sc)
    prog.ring_size = 1 << ring_lg
    return prog


class LogHost(SimHost):
    """SimHost recording, per run, the tree table, the program and the K/V read back."""
    def __init__(self, prog):
        super().__init__(prog)
        self.runs = []

    def program(self, pos):
        p = super().program(pos)
        self.runs.append({"pos": pos, "prog": p, "rows": None, "reads": []})
        return p

    def before_run(self, m, pos, parents):
        super().before_run(m, pos, parents)
        self.runs[-1]["rows"] = self.prog.tree_rows(pos, parents)
        self.runs[-1]["parents"] = list(parents)

    def after_run(self, m, pos, new_pos, slots=None):
        for i, q in enumerate(range(pos, new_pos)):
            a = self.kv.slot_addr(slots[i] if slots is not None else q - pos)
            self.runs[-1]["reads"].append((a, m.sdram[a:a + self.prog.kv_store_words].copy()))
        super().after_run(m, pos, new_pos, slots)


truth = prompt + machine(build(), VpuRef()).run(prompt, ngen + kmax)
log = []


def tree(seq, k):
    """A wrong first guess, then the right token with a right continuation of
    two and a wrong leaf on it - the accepted path skips slots."""
    nxt = truth[len(seq):]
    wrong = lambda t: (t + 17) % model.cfg.vocab_size     # noqa: E731
    nodes = [(wrong(nxt[0]), -1), (nxt[0], -1), (wrong(nxt[1]), 1), (nxt[1], 1), (nxt[2], 3)]
    log.append((len(seq), nodes[:k]))
    return nodes[:k]


prog = build(host_kv=True, tree=True)
host = LogHost(prog)
m = machine(prog, VpuRef())
toks = m.run(prompt, ngen, tree=tree, host=host)
assert toks == truth[len(prompt):len(prompt) + ngen], (toks, truth)
emits = [t for e in m.tree_emits for t in e]

out = os.path.join(paths.BUILD, "ring_t")
os.makedirs(out, exist_ok=True)
top = max(max(b + len(w) for b, w in prog.img.items()), prog.tt_base + 16 * prog.TW)
open(f"{out}/sdram.hex", "w").write("\n".join(f"{v:08x}" for v in image_to_array(prog.img, top)) + "\n")
for lane in range(4):
    open(f"{out}/imem{lane}.hex", "w").write(
        "\n".join(f"{(p >> (32 * lane)) & 0xFFFFFFFF:08x}" for p in host.runs[0]["prog"]) + "\n")

recs = [("raw", b"Q" + struct.pack("<I", prog.ring_base)[:3] + bytes([ring_lg])),
        ("raw", b"V\x07"),
        ("raw", b"G" + struct.pack("<HH", len(prompt), 0xFFFF) + struct.pack(f"<{len(prompt)}H", *prompt))]
li = 0
for r, run in enumerate(host.runs):
    pos = run["pos"]
    if r > 0:
        recs.append(("marks", r))
        for a, words in host.runs[r - 1]["reads"]:
            recs.append(("read", b"R" + struct.pack("<I", a)[:3] + struct.pack("<I", len(words))[:3],
                         words.tobytes()))
    base, words = run["rows"]
    recs.append(("raw", b"W" + struct.pack("<I", base)[:3] + struct.pack("<I", len(words))[:3] + words.tobytes()))
    recs.append(("raw", b"P" + struct.pack("<H", pos)))
    if r > 0:
        recs.append(("raw", b"I" + struct.pack("<H", len(run["prog"])) + b"".join(isa.to_bytes(p) for p in run["prog"])))
    par = run["parents"]
    plen = len(prompt)
    if pos < plen and plen - pos > kmax:                  # prefill run: no drafts
        d, rt = [], prompt[pos:pos + kmax]
    else:
        nlen, nodes = log[li]
        li += 1
        root = (plen - 1 - pos) if pos < plen else 0
        nn = len(par) - root - 1
        d = [t for t, _ in nodes[:nn]]
        seq = truth[:nlen]
        rt = seq[pos:pos + root + 1] + d
    recs.append(("raw", b"D" + bytes([len(d)]) + struct.pack(f"<{len(d)}H", *d)))
    for cmd in g.stream_commands(prog, prog.segments(pos, rt, plen, kv=host.kv)):
        recs.append(("raw", cmd))
recs.append(("marks", len(host.runs)))
recs.append(("raw", b"P\xff\xff"))
recs.append(("raw", b"D\x00"))

with open(f"{out}/stream.hex", "w") as f:
    for kind, *r in recs:
        if kind == "marks":
            f.write(f"fffffe {r[0]:06x}\n\n")
        elif kind == "read":
            cmd, exp = r
            f.write(f"fffffd {len(exp):06x}\n{len(cmd):06x}\n" + " ".join(f"{x:02x}" for x in cmd) + "\n"
                    + " ".join(f"{x:02x}" for x in exp) + "\n")
        else:
            c = r[0]
            nwords = (int.from_bytes(c[2:5], "little") * (5 if c[1] == 1 else 1)) if c[:1] == b"T" else 0
            f.write(f"{nwords:06x} {len(c):06x}\n" + " ".join(f"{x:02x}" for x in c) + "\n")
open(f"{out}/expect.hex", "w").write(f"{len(emits):04x}\n" + "".join(f"{t:04x}\n" for t in emits))
nread = sum(len(run["reads"]) for run in host.runs[:-1])
print(f"prompt {prompt} -> {toks}; {m.runs} runs (plain decoding: {ngen + 1}), {len(emits)} predictions "
      f"emitted, {nread} positions read back from their slots; {len(recs)} records")
