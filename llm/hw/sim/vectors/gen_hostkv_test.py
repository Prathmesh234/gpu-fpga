"""Long-context system test (host-held KV, docs/long_context.md): the tiny
BitNet-shaped model with 'V 3', so every run - prefill runs included - waits
for the host. Before each run after the first the host
  1. waits for the previous run's 0xFFFE marker,
  2. reads the K/V of the positions that run finished from their SDRAM slots
     ('R'; the testbench checks every byte against the simulator),
  3. loads the run's own program ('I'),
  4. sends the drafts ('D'; none for prefill runs) and the run's stream, with
     each (layer, head)'s past K/V block before that head's QKV rows.
Drafts are 2 right + 1 wrong token, so runs accept partially. The prompt is 11
tokens: two prefill runs and the run that ends the prompt.
Writes the conversation for hw/sim/tb/tb_ring.sv (record types: see there).
  .venv/bin/python hw/sim/vectors/gen_hostkv_test.py [ngen]"""
import os
import struct
import sys

import numpy as np

from tllm import isa, paths
from tllm import testing as g
from tllm.compiler.bitnet import BitnetProgram, machine
from tllm.compiler.common import image_to_array, pack_rows, quant_rows
from tllm.host.kvstore import SimHost
from tllm.iss.vpu import VpuRef

ngen = int(sys.argv[1]) if len(sys.argv) > 1 else 10
S, kmax, ring_lg = 32, 4, 13
model = g.tiny_model()
prompt = [1, 7, 20, 5, 9, 33, 2, 41, 17, 8, 3]


def build(**kw):
    prog = BitnetProgram(model, max_seq=S, chunk=64, kmax=kmax, o_chunk=32, lm_chunk=20, **kw)
    w = np.random.default_rng(99).normal(0, 1, size=(model.cfg.vocab_size, model.cfg.hidden)).astype(np.float32)
    q, sc = quant_rows(w, prog.cls_fmt)
    prog.cls_words, _ = pack_rows(q, prog.cls_fmt, sc)
    prog.ring_size = 1 << ring_lg
    return prog


class LogHost(SimHost):
    """SimHost recording, per run, the program loaded and the K/V read back."""
    def __init__(self, prog):
        super().__init__(prog)
        self.runs = []

    def program(self, pos):
        p = super().program(pos)
        self.runs.append({"pos": pos, "prog": p, "reads": []})
        return p

    def after_run(self, m, pos, new_pos):
        for q in range(pos, new_pos):
            a = self.kv.slot_addr(q - pos)
            self.runs[-1]["reads"].append((a, m.sdram[a:a + self.prog.kv_store_words].copy()))
        super().after_run(m, pos, new_pos)


# the reference tokens (on-board KV) decide which drafts are right
truth = prompt + machine(build(), VpuRef()).run(prompt, ngen + 4)
draft_log = []


def drafts(seq):
    d = (truth[len(seq):len(seq) + 2] + [0])[:max(0, S - len(seq) - 1)]
    draft_log.append((len(seq), d))
    return d


prog = build(host_kv=True)
host = LogHost(prog)
m = machine(prog, VpuRef())
toks = m.run(prompt, ngen, drafts=drafts, host=host)
assert toks == truth[len(prompt):len(prompt) + ngen], (toks, truth)
assert host.runs[0]["prog"] == prog.prog

out = os.path.join(paths.BUILD, "ring_t")
os.makedirs(out, exist_ok=True)
top = max(b + len(w) for b, w in prog.img.items())
open(f"{out}/sdram.hex", "w").write("\n".join(f"{v:08x}" for v in image_to_array(prog.img, top)) + "\n")
for lane in range(4):
    open(f"{out}/imem{lane}.hex", "w").write(
        "\n".join(f"{(p >> (32 * lane)) & 0xFFFFFFFF:08x}" for p in prog.prog) + "\n")

recs = [("raw", b"Q" + struct.pack("<I", prog.ring_base)[:3] + bytes([ring_lg])),
        ("raw", b"V\x03"),
        ("raw", b"G" + struct.pack("<HH", len(prompt), ngen) + struct.pack(f"<{len(prompt)}H", *prompt))]
pos, plen, seq, li = 0, len(prompt), list(prompt), 0
for r, run in enumerate(host.runs):
    assert run["pos"] == pos, (r, run["pos"], pos)
    if r > 0:
        recs.append(("marks", r))
        for a, words in host.runs[r - 1]["reads"]:
            recs.append(("read", b"R" + struct.pack("<I", a)[:3] + struct.pack("<I", len(words))[:3],
                         words.tobytes()))
        recs.append(("raw", b"I" + struct.pack("<H", len(run["prog"])) + b"".join(isa.to_bytes(p) for p in run["prog"])))
    if pos < plen and plen - pos > kmax:                 # prefill run: no drafts
        d = []
        rt = seq[pos:pos + kmax]
    else:
        nlen, d = draft_log[li]
        li += 1
        assert nlen == len(seq), (nlen, len(seq))
        if pos < plen:                                   # the run that ends the prompt
            d = d[:kmax - (plen - pos)]
            rt = seq[pos:plen] + d
        else:
            d = d[:kmax - 1]
            rt = [seq[pos]] + d
    recs.append(("raw", b"D" + bytes([len(d)]) + struct.pack(f"<{len(d)}H", *d)))
    for cmd in g.stream_commands(prog, prog.segments(pos, rt, plen, kv=host.kv)):
        recs.append(("raw", cmd))
    if pos + len(rt) < plen and not d:
        pos += len(rt)
        continue
    cur = plen - 1 if pos < plen else pos                # the run's current token
    acc = 0
    while acc < len(d) and d[acc] == truth[len(seq) + acc]:
        acc += 1
    seq += truth[len(seq):len(seq) + acc + 1]
    pos = cur + acc + 1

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
open(f"{out}/expect.hex", "w").write(f"{ngen:04x}\n" + "".join(f"{t:04x}\n" for t in toks))
nread = sum(len(run["reads"]) for run in host.runs[:-1])
print(f"prompt {prompt} -> {toks}; {m.runs} runs, {nread} positions read back "
      f"({prog.kv_store_words} words each), programs of {[len(run['prog']) for run in host.runs]} instructions; "
      f"{len(recs)} records")
