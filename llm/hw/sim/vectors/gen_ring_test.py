"""Streamed-weights system test: a tiny random BitNet-shaped model compiled
with tllm/compiler/bitnet.py, run in the system reference, and the exact host
byte stream ('Q', 'G', then 'T' commands per position) for hw/sim/tb/tb_ring.sv.

Ternary matrices go over the wire base-3 packed ('T' mode 1), everything
else raw ('T' mode 0), exactly as scripts/run_streamed.py does.
  .venv/bin/python hw/sim/vectors/gen_ring_test.py [ngen] [ring_lg]
"""
import os
import struct
import sys

import numpy as np

from tllm import paths
from tllm.compiler.bitnet import BitnetProgram, machine
from tllm.compiler.common import image_to_array
from tllm.iss.vpu import VpuRef   # bit-exact model of hw/rtl/vpu/vpu.sv
from tllm.testing import stream_commands, tiny_model


def main():
    ngen = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    ring_lg = int(sys.argv[2]) if len(sys.argv) > 2 else 13
    kmax = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    model = tiny_model()
    prog = BitnetProgram(model, max_seq=16, chunk=64, kmax=kmax)
    # untie the classifier for the test (a tied random model just repeats its input)
    from tllm.compiler.common import quant_rows, pack_rows
    rng = np.random.default_rng(99)
    q, sc = quant_rows(rng.normal(0, 1, size=(model.cfg.vocab_size, model.cfg.hidden)).astype(np.float32), prog.cls_fmt)
    prog.cls_words, _ = pack_rows(q, prog.cls_fmt, sc)
    # shrink the ring for the test so flow control is exercised
    prog.ring_size = 1 << ring_lg
    m = machine(prog, VpuRef())
    prompt = [1, 7, 20, 5, 9]
    toks = m.run(prompt, ngen)
    seq_tokens = prompt + toks
    out = os.path.join(paths.BUILD, "ring_t")
    os.makedirs(out, exist_ok=True)
    top = max(b + len(w) for b, w in prog.img.items())
    img = image_to_array(prog.img, top)
    open(f"{out}/sdram.hex", "w").write("\n".join(f"{v:08x}" for v in img) + "\n")
    for lane in range(4):
        open(f"{out}/imem{lane}.hex", "w").write("\n".join(f"{(p >> (32 * lane)) & 0xFFFFFFFF:08x}" for p in prog.prog) + "\n")
    # host byte stream: Q, G, then T commands per position; each T is a record
    # [nwords][len bytes] so the TB can apply flow control per command
    recs = [b"Q" + struct.pack("<I", prog.ring_base)[:3] + bytes([ring_lg])]
    recs.append(b"G" + struct.pack("<HH", len(prompt), ngen) + struct.pack(f"<{len(prompt)}H", *prompt))
    # one segment list per run: the prompt in batches of kmax, then 1 per token
    p, plen = 0, len(prompt)
    while p < plen + ngen - 1:
        batch = min(kmax, plen - p) if p < plen else 1
        recs += stream_commands(prog, prog.segments(p, seq_tokens[p:p + batch], plen))
        p += batch
    with open(f"{out}/stream.hex", "w") as f:
        for r in recs:
            nwords = (int.from_bytes(r[2:5], "little") * (5 if r[1] == 1 else 1)) if r[:1] == b"T" else 0
            f.write(f"{nwords:06x} {len(r):06x}\n")
            f.write(" ".join(f"{x:02x}" for x in r) + "\n")
    open(f"{out}/expect.hex", "w").write(f"{ngen:04x}\n" + "".join(f"{t:04x}\n" for t in toks))
    total = sum(len(r) for r in recs)
    print(f"prompt {prompt} -> {toks}; {len(prog.prog)} instructions; ring {1 << ring_lg} words at "
          f"{prog.ring_base}; {len(recs)} records, {total} bytes "
          f"({prog.words_per_token()} words/token)")


if __name__ == "__main__":
    main()
