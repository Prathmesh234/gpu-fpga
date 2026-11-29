import os, sys
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here); sys.path.insert(0, os.path.join(here, "..", "ref"))
import numpy as np
import gen_ring_test as g
from compile_bitnet import BitnetProgram, machine
from compile_llama import quant_rows, pack_rows
from vpu_np import VpuNp
import importlib.util
# use the compile_bitnet that generated the RTL vectors (git HEAD) if given
model = g.tiny_model()
prog = BitnetProgram(model, max_seq=16, chunk=64)
rng = np.random.default_rng(99)
q, sc = quant_rows(rng.normal(0, 1, size=(model.cfg.vocab_size, model.cfg.hidden)).astype(np.float32), prog.cls_fmt)
prog.cls_words, _ = pack_rows(q, prog.cls_fmt, sc)
prog.ring_size = 1 << 13
m = machine(prog, VpuNp())
f = open(os.path.join(here, "..", "build", "ring_t", "ref_trace.txt"), "w")
snaps = {}
def tr(mm, pc, d, pos, H):
    if pos < 3:
        sx = int(np.sum(mm.sp[0:64], dtype=np.uint64) & 0xFFFFFFFF)
        so = int(np.sum(mm.sp[64:128], dtype=np.uint64) & 0xFFFFFFFF)
        f.write(f"{pos} {mm.cur_L} {H} {pc} {mm.stats['ring_words']} {sx:08x} {so:08x}\n")
m.run([1, 7, 20], 1, trace=tr)
f.close()
print("ok")
