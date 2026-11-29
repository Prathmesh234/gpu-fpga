"""Run a compiled model in the system reference and compare with the float model.
  python3 llm/ref/run_ref.py <model.bin> <tok.bin> "<prompt>" [ngen] [--fmt i4] [--cls i4] [--seq N] [--vpu np|ref]"""
import os, sys, time, json
import numpy as np
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here); sys.path.insert(0, os.path.join(here, "..", "models"))
import isa
from compile_llama import load_llama2c, compile_model, image_to_array
from tllm_ref import Machine

def get_vpu(kind):
    if kind == "ref":
        from vpu_ref import VpuRef          # bit-exact model of rtl/vpu.sv
        return VpuRef()
    from vpu_np import VpuNp
    return VpuNp()

def build_machine(model, fmt, cls_fmt, seq, vpu="np"):
    cfg, w = load_llama2c(model)
    img, P, meta = compile_model(cfg, w, fmt, cls_fmt, seq)
    m = Machine(get_vpu(vpu))
    arr = image_to_array(img, meta["top"])
    m.sdram[:len(arr)] = arr
    m.imem = P
    return m, cfg, w, meta

if __name__ == "__main__":
    a = sys.argv[1:]
    model, tokp, prompt = a[0], a[1], a[2]
    ngen = int(a[3]) if len(a) > 3 and not a[3].startswith("--") else 32
    fmt = isa.FMT_I4 if "--fmt" in a and a[a.index("--fmt")+1] == "i4" else isa.FMT_I8
    cls_fmt = isa.FMT_I4 if "--cls" in a and a[a.index("--cls")+1] == "i4" else isa.FMT_I8
    seq = int(a[a.index("--seq")+1]) if "--seq" in a else None
    vpu = a[a.index("--vpu")+1] if "--vpu" in a else "np"
    import llama2c
    m, cfg, w, meta = build_machine(model, fmt, cls_fmt, seq, vpu)
    tok = llama2c.Tokenizer(tokp, cfg["vocab"])
    ptoks = tok.encode(prompt, bos=True)
    t0 = time.time()
    out = m.run(ptoks, ngen)
    dt = time.time() - t0
    print("TLLM :", repr(tok.decode(ptoks + out)))
    ref = llama2c.Transformer.load(model)
    gen = llama2c.generate(ref, ptoks, ngen, stop_at_bos=False)
    gen = list(gen) if not isinstance(gen, list) else gen
    rtoks = gen[len(ptoks):] if len(gen) > ngen else gen
    print("float:", repr(tok.decode(ptoks + rtoks)))
    agree = 0
    for x, y in zip(out, rtoks):
        if x != y: break
        agree += 1
    print(f"prompt {len(ptoks)} tokens, generated {len(out)}, prefix agreement with float: {agree}/{len(out)}; sim {dt:.1f}s; stats {m.stats}")
