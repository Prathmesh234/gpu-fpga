"""Speculative-verification system test: the tiny BitNet-shaped model with a
spec-capable program (kmax 4, chunked lm_head); drafts = 2 correct tokens + 1
wrong one, so runs accept partially - including the run that ends the
prompt, which carries drafts after the prompt's last token. Writes the host
conversation for hw/sim/tb/tb_ring.sv: Q, V 1, G, then per token-emitting run
(W n = wait until n tokens arrived) D drafts + T commands.
  .venv/bin/python hw/sim/vectors/gen_spec_test.py [ngen] [--split N] [--kmax K --right R]
--kmax K --right R: batches of up to K positions, drafts = R right + 1 wrong
(the wide-batch test: 16-entry per-position state, K up to 15)."""
import os, struct, sys
import numpy as np
from tllm import paths
from tllm import testing as g
from tllm.compiler.bitnet import BitnetProgram, machine
from tllm.compiler.common import image_to_array, quant_rows, pack_rows
from tllm import isa
from tllm.iss.vpu import VpuRef

ngen = int(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else 8
SPLIT = int(sys.argv[sys.argv.index("--split") + 1]) if "--split" in sys.argv else 0   # int8 classifier rows
opt = lambda k, d: int(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d   # noqa: E731
kmax, RIGHT = opt("--kmax", 4), opt("--right", 2)
S, ring_lg = (24 if kmax <= 4 else 40), 13
model = g.tiny_model()
def build():
    prog = BitnetProgram(model, max_seq=S, chunk=64, kmax=kmax, o_chunk=32, lm_chunk=20, cls_split=SPLIT)
    rng = np.random.default_rng(99)
    w = rng.normal(0, 1, size=(model.cfg.vocab_size, model.cfg.hidden)).astype(np.float32)
    q, sc = quant_rows(w, prog.cls_fmt)
    if SPLIT:       # the first SPLIT rows as full-range int8
        q8, s8 = quant_rows(w, isa.FMT_I8)
        prog.set_cls_rows(q, sc, q8, s8)
    else:
        prog.cls_words, _ = pack_rows(q, prog.cls_fmt, sc)
    prog.ring_size = 1 << ring_lg
    return prog
prompt = [1, 7, 20, 5, 9]
truth = prompt + machine(build(), VpuRef()).run(prompt, ngen + kmax + 1)
log = []
def drafts(seq):
    d = (truth[len(seq):len(seq) + RIGHT] + [0])[:max(0, S - len(seq))]
    log.append((len(seq), d))
    return d
prog = build()
m = machine(prog, VpuRef())
toks = m.run(prompt, ngen, drafts=drafts)
assert toks == truth[len(prompt):len(prompt) + ngen], (toks, truth)
out = os.path.join(paths.BUILD, "ring_t")
os.makedirs(out, exist_ok=True)
top = max(b + len(w) for b, w in prog.img.items())
open(f"{out}/sdram.hex", "w").write("\n".join(f"{v:08x}" for v in image_to_array(prog.img, top)) + "\n")
for lane in range(4):
    open(f"{out}/imem{lane}.hex", "w").write("\n".join(f"{(p >> (32 * lane)) & 0xFFFFFFFF:08x}" for p in prog.prog) + "\n")
recs = [("raw", b"Q" + struct.pack("<I", prog.ring_base)[:3] + bytes([ring_lg])),
        ("raw", b"V\x01"),
        ("raw", b"G" + struct.pack("<HH", len(prompt), ngen) + struct.pack(f"<{len(prompt)}H", *prompt))]
# replay the protocol: prompt batches, then generation runs with the logged drafts
pos, plen, seq, li = 0, len(prompt), list(prompt), 0
while True:
    if pos < plen:
        left = plen - pos
        if left > kmax:                          # prefill batch
            b = kmax; rt = seq[pos:pos + b]; d = []
        else:                                    # the run that ends the prompt carries drafts
            nlen, d = log[li]; li += 1
            assert nlen == len(seq), (nlen, len(seq))
            d = d[:kmax - left]
            recs.append(("raw", b"D" + bytes([len(d)]) + struct.pack(f"<{len(d)}H", *d)))
            rt = seq[pos:plen] + d; b = len(rt)
    else:
        if len(seq) - plen >= ngen: break
        nlen, d = log[li]; li += 1
        assert nlen == len(seq), (nlen, len(seq))
        d = d[:kmax - 1]
        recs.append(("wait", len(seq) - plen))
        recs.append(("raw", b"D" + bytes([len(d)]) + struct.pack(f"<{len(d)}H", *d)))
        b = 1 + len(d); rt = [seq[pos]] + d
    for cmd in g.stream_commands(prog, prog.segments(pos, rt, plen)):
        recs.append(("raw", cmd))
    if pos + b < plen:
        pos += b; continue
    cur = plen - 1 if pos < plen else pos        # the run's current token
    acc = 0
    while acc < len(d) and d[acc] == truth[len(seq) + acc]: acc += 1
    seq += truth[len(seq):len(seq) + acc + 1]; pos = cur + acc + 1
with open(f"{out}/stream.hex", "w") as f:
    for kind, r in recs:
        if kind == "wait":
            f.write(f"ffffff {r:06x}\n\n")
            continue
        nwords = (int.from_bytes(r[2:5], "little") * (5 if r[1] == 1 else 1)) if r[:1] == b"T" else 0
        f.write(f"{nwords:06x} {len(r):06x}\n")
        f.write(" ".join(f"{x:02x}" for x in r) + "\n")
# the chip may emit a few tokens past ngen in its last run; expect the first ngen
open(f"{out}/expect.hex", "w").write(f"{ngen:04x}\n" + "".join(f"{t:04x}\n" for t in toks))
print(f"classifier sections {prog.cls_parts}; prompt {prompt} -> {toks}; {m.runs} runs (plain decoding would need {1 + ngen - 1 + 1}); "
      f"{len(prog.prog)} instructions; {sum(1 for k, _ in recs if k == 'raw')} records")
