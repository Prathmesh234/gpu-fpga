"""Run a llama2.c model in the instruction-set simulator and compare its tokens
with the float model's (no board needed).
    .venv/bin/python scripts/reference/run_llama2c.py <model.bin> <tok.bin> "<prompt>" [ngen]
        [--fmt i4] [--cls i4] [--seq N] [--vpu np|ref]
--vpu ref uses the bit-exact VPU model: its tokens are what the board must produce."""
import sys
import time


import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # this repo's tllm, not an installed one

from tllm import isa  # noqa: E402
from tllm.compiler.llama2c import build_machine  # noqa: E402

if __name__ == "__main__":
    a = sys.argv[1:]
    model, tokp, prompt = a[0], a[1], a[2]
    ngen = int(a[3]) if len(a) > 3 and not a[3].startswith("--") else 32
    fmt = isa.FMT_I4 if "--fmt" in a and a[a.index("--fmt")+1] == "i4" else isa.FMT_I8
    cls_fmt = isa.FMT_I4 if "--cls" in a and a[a.index("--cls")+1] == "i4" else isa.FMT_I8
    seq = int(a[a.index("--seq")+1]) if "--seq" in a else None
    vpu = a[a.index("--vpu")+1] if "--vpu" in a else "np"
    from tllm.models import llama2c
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
