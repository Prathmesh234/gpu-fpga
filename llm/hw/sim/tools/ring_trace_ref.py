"""Write the instruction-set simulator's per-instruction trace of the tiny
streamed test model (scratch checksums after every issued instruction) to
build/ring_t/ref_trace.txt, to diff against the RTL trace that hw/sim/tb/tb_ring.sv
writes (build/ring_t/rtl_trace.txt) when a full-chip test fails."""
import os
import numpy as np
from tllm import paths
from tllm import testing as g
from tllm.compiler.bitnet import BitnetProgram, machine
from tllm.compiler.common import quant_rows, pack_rows
from tllm.iss.vpu_fast import VpuNp
# use the compile_bitnet that generated the RTL vectors (git HEAD) if given
model = g.tiny_model()
prog = BitnetProgram(model, max_seq=16, chunk=64)
rng = np.random.default_rng(99)
q, sc = quant_rows(rng.normal(0, 1, size=(model.cfg.vocab_size, model.cfg.hidden)).astype(np.float32), prog.cls_fmt)
prog.cls_words, _ = pack_rows(q, prog.cls_fmt, sc)
prog.ring_size = 1 << 13
m = machine(prog, VpuNp())
f = open(os.path.join(paths.BUILD, "ring_t", "ref_trace.txt"), "w")
snaps = {}
def tr(mm, pc, d, pos, H):
    if pos < 3:
        sx = int(np.sum(mm.sp[0:64], dtype=np.uint64) & 0xFFFFFFFF)
        so = int(np.sum(mm.sp[64:128], dtype=np.uint64) & 0xFFFFFFFF)
        f.write(f"{pos} {mm.cur_L} {H} {pc} {mm.stats['ring_words']} {sx:08x} {so:08x}\n")
m.run([1, 7, 20], 1, trace=tr)
f.close()
print("ok")
