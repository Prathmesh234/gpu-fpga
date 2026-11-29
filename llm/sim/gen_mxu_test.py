"""Random MXU test cases -> build/mxu_t/{mem,xbuf,cases,exp}.hex (raw int32 mode)."""
import os, sys, random
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ref"))
from mxu_ref import pack_matrix, row_words, mxu_acc, WPW

rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
FP = len(sys.argv) > 3 and sys.argv[3] == "fp"
out = os.path.join(os.path.dirname(__file__), "..", "build", "mxu_t")
os.makedirs(out, exist_ok=True)
mem = {}
xbuf = rng.integers(-127, 128, size=16 * 64).astype(np.int64)   # 64 XBUF words
cases, exp = [], []
addr = 1000
for c in range(int(sys.argv[2]) if len(sys.argv) > 2 else 24):
    fmt = int(rng.integers(0, 3))
    hdr = int(rng.integers(0, 2))
    ncols = int(rng.integers(1, 300))
    rows = int(rng.integers(1, 40))
    rw = row_words(ncols, fmt)
    lo, hi = {0: (-127, 128), 1: (-8, 8), 2: (-1, 2)}[fmt]
    W = rng.integers(lo, hi, size=(rows, ncols))
    rs = [float(rng.normal()) for _ in range(rows)] if hdr else None
    words = pack_matrix(W, fmt, rs)
    strided = rng.random() < 0.4 and rows > 1
    rstride = (rw + hdr + int(rng.integers(1, 50))) if strided else 0
    xbase = int(rng.integers(0, 16))
    mask = ncols if rng.random() < 0.5 else 0
    base = addr + int(rng.integers(0, 300))
    rowlen = rw + hdr
    for r in range(rows):
        a0 = base + r * (rstride if rstride else rowlen)
        for k in range(rowlen):
            mem[a0 + k] = words[r * rowlen + k]
    end = base + rows * (rstride if rstride else rowlen)
    addr = end + 17
    accs, _ = mxu_acc(mem, base, rows, rw, rstride, fmt, hdr, xbuf, xbase, mask)
    if not mask:
        # without a mask the padded weight columns are zero -> same as masked at ncols
        pass
    o = int(rng.integers(0, 2000))
    xs = np.float32(rng.normal() * 0.01)
    rsc = np.float32(rng.normal()) if not hdr else np.float32(1.0)
    am = int(rng.random() < 0.25)
    if FP:
        ys = []
        for r, acc in enumerate(accs):
            row_s = np.float32(rs[r]) if hdr else rsc
            ys.append(np.float32(np.float32(np.float32(acc) * row_s) * xs))
        if am:
            best = max(range(rows), key=lambda r: (float(ys[r]), -r))
            exp_vals = [best]
        else:
            exp_vals = [int(np.float32(y).view(np.uint32)) for y in ys]
    else:
        am = 0
        exp_vals = accs
    cases.append([base, rows, rw, rstride, fmt, hdr, xbase, o, mask, len(exp),
                  int(np.float32(xs).view(np.uint32)), int(np.float32(rsc).view(np.uint32)), am, 0, 0, 0])
    exp += exp_vals
top = max(mem) + 1
with open(f"{out}/mem.hex", "w") as f:
    for a in range(top):
        f.write(f"{mem.get(a, 0):08x}\n")
with open(f"{out}/xbuf.hex", "w") as f:
    for w in range(64):
        v = 0
        for k in range(16):
            v |= (int(xbuf[w * 16 + k]) & 0xFF) << (8 * k)
        f.write(f"{v:032x}\n")
with open(f"{out}/cases.hex", "w") as f:
    for c in cases:
        f.write(" ".join(f"{v:08x}" for v in c) + "\n")
with open(f"{out}/exp.hex", "w") as f:
    for e in exp:
        f.write(f"{e & 0xFFFFFFFF:08x}\n")
print(f"{len(cases)} cases, {len(exp)} rows, mem {top} words")
