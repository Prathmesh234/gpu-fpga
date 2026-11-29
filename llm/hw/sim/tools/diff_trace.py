"""Pretty-print the program of the tiny streamed test model, instruction by
instruction (used with ring_trace_ref.py to read RTL-vs-reference trace diffs)."""
from tllm import isa
from tllm import testing as g
from tllm.compiler.bitnet import BitnetProgram
prog = BitnetProgram(g.tiny_model(), max_seq=16, chunk=64)
dec = [isa.decode(w) for w in prog.prog]
names = {v:k for k,v in isa.VOPS.items()}
def nm(pc):
    d = dec[pc]; op = d['op']
    if op == isa.OP_VOP: return "VOP " + names[d['vop']]
    return {isa.OP_MXU:"MXU", isa.OP_DMA:"DMA m%d" % d.get('mode',0), isa.OP_SETS:"SETS", isa.OP_SETH:"SETH",
            isa.OP_LOOP:"LOOP", isa.OP_LOOPL:"LOOPL", isa.OP_END:"END"}.get(op, str(op))
a = [l.split() for l in open('build/ring_t/rtl_trace.txt')]
b = [l.split() for l in open('build/ring_t/ref_trace.txt')]
n = min(len(a), len(b))
def same(x, y): return all(p == q or 'x' in p for p, q in zip(x, y))
for i in range(n):
    if not same(a[i], b[i]):
        print("first divergence at line", i)
        for j in range(max(0, i-5), min(n, i+3)):
            print(f"  {j}: pc {a[j][3]:>3} {nm(int(a[j][3])):12s} rtl {' '.join(a[j])}  |  ref {' '.join(b[j])}")
        break
else:
    print("identical for", n, "lines")
