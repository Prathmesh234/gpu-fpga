"""System test vectors: compile a model, dump SDRAM/IMEM images and the
reference token stream for sim/tb_tllm.sv.
  python3 llm/sim/gen_sys_test.py <model.bin> <ngen> [--fmt i4] [--cls i4] [--seq N] [--vpu np|ref] [--prompt 1,2,3]"""
import os, sys
import numpy as np
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "ref"))
import isa
from run_ref import build_machine
a = sys.argv[1:]
model, ngen = a[0], int(a[1])
fmt = isa.FMT_I4 if "--fmt" in a and a[a.index("--fmt")+1] == "i4" else isa.FMT_I8
cls_fmt = isa.FMT_I4 if "--cls" in a and a[a.index("--cls")+1] == "i4" else isa.FMT_I8
seq = int(a[a.index("--seq")+1]) if "--seq" in a else None
vpu = a[a.index("--vpu")+1] if "--vpu" in a else "np"
prompt = [int(x) for x in a[a.index("--prompt")+1].split(",")] if "--prompt" in a else [1, 403, 407, 261, 378]
m, cfg, w, meta = build_machine(model, fmt, cls_fmt, seq, vpu)
image = m.sdram[:meta["top"]].copy()
out = os.path.join(here, "..", "build", "sys_t"); os.makedirs(out, exist_ok=True)
with open(f"{out}/sdram.hex", "w") as f:
    f.write("\n".join(f"{v:08x}" for v in image) + "\n")
for lane in range(4):
    with open(f"{out}/imem{lane}.hex", "w") as f:
        f.write("\n".join(f"{(p >> (32 * lane)) & 0xFFFFFFFF:08x}" for p in m.imem) + "\n")
toks = m.run(prompt, ngen)
with open(f"{out}/test.hex", "w") as f:
    f.write(f"{len(prompt):04x}\n{ngen:04x}\n" + "".join(f"{t:04x}\n" for t in prompt) + "".join(f"{t:04x}\n" for t in toks))
print(f"prompt {prompt} -> {toks}; image {len(image)} words, {len(m.imem)} instructions")
