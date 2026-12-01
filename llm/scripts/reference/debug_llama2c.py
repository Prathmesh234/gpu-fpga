"""Step a llama2.c model through the reference simulator and print per-layer
checksums (bring-up aid for comparing with the float model).
    .venv/bin/python scripts/reference/debug_llama2c.py <model.bin>"""
import sys

import numpy as np

import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # this repo's tllm, not an installed one

from tllm import isa  # noqa: E402
from tllm.compiler.llama2c import build_machine  # noqa: E402
from tllm.arith.fp32ops import to_f  # noqa: E402
model = sys.argv[1]
m, cfg, w, meta = build_machine(model, isa.FMT_I8, isa.FMT_I8, None)
dim, hs, nh, nkv, hid = cfg["dim"], cfg["head_size"], cfg["n_heads"], cfg["n_kv_heads"], cfg["hidden"]
# scratch layout (same order as compile_model)
X, XB, Q, K, V, OUT = [i*dim for i in range(6)]
snap = {}
prog = [isa.decode(x) for x in m.imem]
def tr(mm, pc, d, pos, H):
    snap[pc] = mm.sp.copy()
m.run([1], 1, trace=tr)
pcs = sorted(snap)
def vec_at(pc, base, n): return to_f(snap[pc][base:base+n]).astype(np.float64)
# find pc of first MXU (wq) and others by scanning
ops = [(i, d) for i, d in enumerate(prog)]
mxu_pcs = [i for i, d in ops if d["op"] == isa.OP_MXU]
print("first MXU pcs:", mxu_pcs[:8])
tok = 1
x = w["emb"][tok].astype(np.float64)
print("embed err", np.max(np.abs(vec_at(mxu_pcs[0], X, dim) - x)) , "max", np.max(np.abs(x)))
def rms(v, g): return g * v / np.sqrt(np.mean(v*v) + 1e-5)
xb = rms(x, w["rms_att"][0])
print("rmsnorm err", np.max(np.abs(vec_at(mxu_pcs[0], XB, dim) - xb)), "max", np.max(np.abs(xb)))
q = w["wq"][0] @ xb; k = w["wk"][0] @ xb; v = w["wv"][0] @ xb
after = mxu_pcs[3]
print("q err", np.max(np.abs(vec_at(after, Q, dim) - q)), "max", np.max(np.abs(q)))
print("k err", np.max(np.abs(vec_at(after, K, nkv*hs) - k)), "max", np.max(np.abs(k)))
print("v err", np.max(np.abs(vec_at(after, V, nkv*hs) - v)), "max", np.max(np.abs(v)))
# at pos 0, rope is identity; attention output = v of the kv head
kvm = nh // nkv
out = np.concatenate([v[(h//kvm)*hs:(h//kvm+1)*hs] for h in range(nh)])
# pc after attention loop = the quant(OUT) ABSMAX; find the wo MXU (5th MXU in layer 0 is K-scores, 6th V^T)
wo_pc = mxu_pcs[5]   # wq wk wv kscore vt wo
print("mxu kinds:", [(i, prog[i]["rows"], prog[i]["accum"]) for i in mxu_pcs[:8]])
print("attn out err", np.max(np.abs(vec_at(wo_pc, OUT, dim) - out)), "max", np.max(np.abs(out)))
print("got", vec_at(wo_pc, OUT, 8)); print("exp", out[:8])
