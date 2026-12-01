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

--overlap: step 2 happens during the next run instead, as the host does it
(tllm.host.stream.run_hostkv): background reads ('Y') are interleaved with the
run's stream, one at a time, and each (layer, head 0) past K/V block is sent
only after every read covering that layer has arrived - the reads finish before
the run overwrites the slots. Odd runs read whole slots (multi-chunk reads),
even runs one layer of a slot at a time.
Writes the conversation for hw/sim/tb/tb_ring.sv (record types: see there).
  .venv/bin/python hw/sim/vectors/gen_hostkv_test.py [ngen] [--overlap]"""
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

overlap = "--overlap" in sys.argv
args = [a for a in sys.argv[1:] if not a.startswith("--")]
ngen = int(args[0]) if args else 10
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


class Reads:
    """--overlap: the background reads of the last run's final positions, sent
    one at a time between the stream's commands."""
    LW = prog.nh * 2 * prog.k_row               # one layer of a slot's KV store

    def __init__(self):
        self.pending, self.inflight, self.nbytes, self.since = [], None, 0, 0

    def plan(self, reads, per_layer):
        """reads: [(slot address, words)] -> 'Y' commands, layer-major if per_layer."""
        if per_layer:
            items = [(L, a + L * self.LW, words[L * self.LW:(L + 1) * self.LW])
                     for L in range(prog.nl) for a, words in reads]
        else:
            items = [(0, a, words) for a, words in reads]
        self.pending = [(L, b"Y" + struct.pack("<I", a)[:3] + struct.pack("<I", len(w))[:3], w.tobytes())
                        for L, a, w in items]

    def wait(self):
        if self.inflight is not None:
            recs.append(("ywait", self.inflight[1]))
            self.inflight = None

    def issue(self):
        if self.pending:
            self.wait()
            L, cmd, exp = self.pending.pop(0)
            recs.append(("y", cmd, exp))
            self.nbytes += len(exp)
            self.inflight, self.since = (L, self.nbytes), 0

    def need(self, L):
        """Every read covering layer L has arrived (then the next read goes out)."""
        while (self.inflight is not None and self.inflight[0] <= L) or (self.pending and self.pending[0][0] <= L):
            if self.inflight is not None and self.inflight[0] <= L:
                self.wait()
            else:
                self.issue()
        if self.inflight is None:
            self.issue()

    def step(self):
        """After a stream command: every second one, finish the read in flight and send the next."""
        self.since += 1
        if self.inflight is not None and self.since >= 2:
            self.issue() if self.pending else self.wait()


reads = Reads()
pos, plen, seq, li = 0, len(prompt), list(prompt), 0
for r, run in enumerate(host.runs):
    assert run["pos"] == pos, (r, run["pos"], pos)
    if r > 0:
        reads.need(prog.nl)                              # nothing of the run before is still in flight
        recs.append(("marks", r))
        if overlap:
            reads.plan(host.runs[r - 1]["reads"], per_layer=(r % 2 == 0))
            reads.issue()
        else:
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
    # the run's stream, segment by segment: (L, 0)'s past block only once layer L is read back
    segs = [(prog.embed[t].view(np.uint32), "raw", None) for t in rt]
    for w, kind in prog.stream_body():
        if kind != "kv":
            segs.append((w, kind, None))
        elif pos > 0:
            segs.append((host.kv.block(*w, pos), "raw", w))
    if pos + len(rt) >= plen:
        segs += [(w, kind, None) for w, kind in prog.stream_tail()]
    for w, kind, lh in segs:
        if overlap and lh is not None and lh[1] == 0:
            reads.need(lh[0])
        for cmd in g.stream_commands(prog, [(w, kind)]):
            recs.append(("raw", cmd))
            if overlap:
                reads.step()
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
        elif kind == "ywait":
            f.write(f"fffff9 {r[0]:06x}\n\n")
        elif kind == "y":
            cmd, exp = r
            f.write(f"fffffa {len(exp):06x}\n{len(cmd):06x}\n" + " ".join(f"{x:02x}" for x in cmd) + "\n"
                    + " ".join(f"{x:02x}" for x in exp) + "\n")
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
ny = sum(1 for kind, *_ in recs if kind == "y")
print(f"prompt {prompt} -> {toks}; {m.runs} runs, {nread} positions read back "
      f"({prog.kv_store_words} words each{f', in {ny} background reads' if overlap else ''}), "
      f"programs of {[len(run['prog']) for run in host.runs]} instructions; {len(recs)} records")
