"""BitNet in the TLLM system reference vs the numpy float/quant model.
  python3 llm/ref/run_bitnet_ref.py [large|xl|3B] "<prompt>" [ngen] [--seq N] [--cls i4|i8]"""
import os, sys, time
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here); sys.path.insert(0, os.path.join(here, "..", "models"))
import numpy as np
import isa
from compile_bitnet import BitnetProgram, machine
from vpu_np import VpuNp
import bitnet
from quant import WeightQuant

a = sys.argv[1:]
which = a[0] if a else "large"
prompt = a[1] if len(a) > 1 else "The capital of France is"
ngen = int(a[2]) if len(a) > 2 and not a[2].startswith("--") else 8
seq = int(a[a.index("--seq") + 1]) if "--seq" in a else 64
cls = isa.FMT_I8 if "--cls" in a and a[a.index("--cls") + 1] == "i8" else isa.FMT_I4
t0 = time.time()
model = bitnet.Bitnet(which)
sp = bitnet.sp_tokenizer()
ptoks = [bitnet.BOS] + sp.encode(prompt)
print(f"loaded {which} in {time.time()-t0:.0f}s; prompt {len(ptoks)} tokens")
t0 = time.time()
prog = BitnetProgram(model, max_seq=seq, cls_fmt=cls)
print(f"compiled: {len(prog.prog)} instructions, scratch {prog.scratch_top}, xbuf {prog.xbuf_top}, "
      f"ring {prog.ring_size*4/1e6:.2f} MB @ {prog.ring_base}, kv {prog.kv_base}; "
      f"{prog.words_per_token()*4/1e6:.1f} MB/token as T2 words ({time.time()-t0:.0f}s)")
m = machine(prog, VpuNp())
t0 = time.time()
out = m.run(ptoks, ngen)
dt = time.time() - t0
print("TLLM :", repr(sp.decode(ptoks[1:] + out)), f"({dt:.0f}s)")
qm = bitnet.Bitnet(which, lm_head=WeightQuant(kind="int4" if cls == isa.FMT_I4 else "int8", group=None))
ref = qm.generate(ptoks, ngen)[len(ptoks):]
print("ref  :", repr(sp.decode(ptoks[1:] + ref)))
agree = next((i for i, (x, y) in enumerate(zip(out, ref)) if x != y), len(out))
print(f"agreement {agree}/{len(out)}; ring words consumed {m.stats['ring_words']}")
