"""BitNet in the TLLM system reference vs the numpy float/quant model.
  .venv/bin/python scripts/reference/run_bitnet.py [large|xl|3B] "<prompt>" [ngen] [--seq N] [--cls i4|i8]
      [--kmax K] [--chunk C] [--ochunk O] [--lmchunk L] [--cls-quant absmax|mse|gptq-mse]
      [--cls-split N] [--vpu ref] [--hostkv] [--no-float]
With the options scripts/run_streamed.py was given (and --vpu ref, the bit-exact
VPU model) the TLLM tokens are exactly what the board must produce.
--hostkv: long-context mode, the KV cache on the host (docs/long_context.md)."""
import sys, time
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # this repo's tllm, not an installed one

from tllm import isa  # noqa: E402
from tllm.compiler.bitnet import BitnetProgram, machine  # noqa: E402
from tllm.host.kvstore import SimHost  # noqa: E402
from tllm.iss.vpu_fast import VpuNp  # noqa: E402
from tllm.models import bitnet  # noqa: E402
from tllm.models.quant import WeightQuant  # noqa: E402

a = sys.argv[1:]
which = a[0] if a else "large"
prompt = a[1] if len(a) > 1 else "The capital of France is"
ngen = int(a[2]) if len(a) > 2 and not a[2].startswith("--") else 8
seq = int(a[a.index("--seq") + 1]) if "--seq" in a else 64
cls = isa.FMT_I8 if "--cls" in a and a[a.index("--cls") + 1] == "i8" else isa.FMT_I4
opt = lambda k, d: int(a[a.index(k) + 1]) if k in a else d
kmax, chunk, ochunk, lmchunk = opt("--kmax", 1), opt("--chunk", 512), opt("--ochunk", None), opt("--lmchunk", None)
cls_quant = a[a.index("--cls-quant") + 1] if "--cls-quant" in a else "absmax"
cls_split = opt("--cls-split", 0)
vpu_ref = "--vpu" in a and a[a.index("--vpu") + 1] == "ref"
hostkv = "--hostkv" in a
t0 = time.time()
model = bitnet.Bitnet(which)
sp = bitnet.sp_tokenizer()
ptoks = [bitnet.BOS] + sp.encode(prompt)
print(f"loaded {which} in {time.time()-t0:.0f}s; prompt {len(ptoks)} tokens")
t0 = time.time()
prog = BitnetProgram(model, max_seq=seq, cls_fmt=cls, kmax=kmax, chunk=chunk, o_chunk=ochunk,
                     lm_chunk=lmchunk, cls_quant=cls_quant, cls_split=cls_split, host_kv=hostkv)
print(f"compiled: {len(prog.prog)} instructions, scratch {prog.scratch_top}, xbuf {prog.xbuf_top}, "
      f"ring {prog.ring_size*4/1e6:.2f} MB @ {prog.ring_base}, kv {prog.kv_base}; "
      f"{prog.words_per_token()*4/1e6:.1f} MB/token as T2 words ({time.time()-t0:.0f}s)")
if vpu_ref:
    from tllm.iss.vpu import VpuRef
m = machine(prog, VpuRef() if vpu_ref else VpuNp())
t0 = time.time()
out = m.run(ptoks, ngen, host=SimHost(prog) if hostkv else None)
dt = time.time() - t0
print("TLLM :", repr(sp.decode(ptoks[1:] + out)), out, f"({dt:.0f}s)", flush=True)
if "--no-float" in a:             # only the chip's tokens (saves a second model in RAM)
    sys.exit(0)
qm = bitnet.Bitnet(which, lm_head=WeightQuant(kind="int4" if cls == isa.FMT_I4 else "int8", group=None))
ref = qm.generate(ptoks, ngen)[len(ptoks):]
print("ref  :", repr(sp.decode(ptoks[1:] + ref)))
agree = next((i for i, (x, y) in enumerate(zip(out, ref)) if x != y), len(out))
print(f"agreement {agree}/{len(out)}; ring words consumed {m.stats['ring_words']}")
