"""Compile a llama2.c checkpoint into a TLLM SDRAM image + per-token program.

    python3 llm/ref/compile_llama.py <model.bin> <out_dir> [--fmt i8|i4] [--cls i8|i4] [--seq N]

Output: out_dir/sdram.npy (uint32 image, only [0, top) is meaningful),
out_dir/prog.npy (list of 128-bit instructions as 2 uint64), out_dir/meta.json.

Layout and program: see docs/arch.md and docs/compiler.md. Per-row
symmetric weight quantization (scale = absmax / qmax), activations quantized
per vector on chip (QUANT8), KV cache int8 with per-position scales.
"""
import json
import math
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import isa  # noqa: E402
from fp32ops import f2u  # noqa: E402


# --------------------------------------------------------------------- model
def load_llama2c(path):
    with open(path, "rb") as f:
        hdr = struct.unpack("7i", f.read(28))
        data = np.frombuffer(f.read(), dtype=np.float32)
    dim, hidden, nl, nh, nkv, vocab, seq = hdr
    shared = vocab > 0
    vocab = abs(vocab)
    hs = dim // nh
    kvd = nkv * hs
    o = 0

    def take(*shape):
        nonlocal o
        n = int(np.prod(shape))
        a = data[o:o + n].reshape(shape)
        o += n
        return a

    w = {}
    w["emb"] = take(vocab, dim)
    w["rms_att"] = take(nl, dim)
    w["wq"] = take(nl, nh * hs, dim)
    w["wk"] = take(nl, kvd, dim)
    w["wv"] = take(nl, kvd, dim)
    w["wo"] = take(nl, dim, nh * hs)
    w["rms_ffn"] = take(nl, dim)
    w["w1"] = take(nl, hidden, dim)
    w["w2"] = take(nl, dim, hidden)
    w["w3"] = take(nl, hidden, dim)
    w["rms_final"] = take(dim)
    take(seq, hs // 2)
    take(seq, hs // 2)
    w["cls"] = w["emb"] if shared else take(vocab, dim)
    cfg = dict(dim=dim, hidden=hidden, n_layers=nl, n_heads=nh, n_kv_heads=nkv,
               vocab=vocab, seq_len=seq, head_size=hs, kv_dim=kvd, shared=shared)
    return cfg, w


QMAX = {isa.FMT_I8: 127, isa.FMT_I4: 7}


def quant_rows(W, fmt):
    W = np.asarray(W, dtype=np.float32)
    qmax = QMAX[fmt]
    amax = np.max(np.abs(W), axis=1)
    scale = (amax / qmax).astype(np.float32)
    scale[scale == 0] = np.float32(1.0)
    q = np.clip(np.rint(W / scale[:, None]), -qmax - (1 if fmt == isa.FMT_I4 else 0), qmax).astype(np.int64)
    return q, scale


def pack_rows(q, fmt, scales):
    """rows -> uint32 words with an fp32 header per row."""
    wpw = isa.WEIGHTS_PER_WORD[fmt]
    rows, cols = q.shape
    nw = (cols + wpw - 1) // wpw
    pad = np.zeros((rows, nw * wpw), dtype=np.int64)
    pad[:, :cols] = q
    if fmt == isa.FMT_I8:
        b = (pad & 0xFF).astype(np.uint8).reshape(rows, nw, 4)
        words = b.view(np.uint32).reshape(rows, nw)
    elif fmt == isa.FMT_I4:
        nib = (pad & 0xF).astype(np.uint32).reshape(rows, nw, 8)
        words = np.zeros((rows, nw), dtype=np.uint32)
        for k in range(8):
            words |= nib[:, :, k] << np.uint32(4 * k)
    else:
        code = np.where(pad == 1, 1, np.where(pad == -1, 3, 0)).astype(np.uint32).reshape(rows, nw, 16)
        words = np.zeros((rows, nw), dtype=np.uint32)
        for k in range(16):
            words |= code[:, :, k] << np.uint32(2 * k)
    out = np.zeros((rows, nw + 1), dtype=np.uint32)
    out[:, 0] = np.asarray(scales, dtype=np.float32).view(np.uint32)
    out[:, 1:] = words
    return out.reshape(-1), nw


class Alloc:
    def __init__(self, limit, align=1):
        self.top, self.limit, self.align = 0, limit, align

    def take(self, n, align=None):
        a = align or self.align
        self.top = (self.top + a - 1) // a * a
        base = self.top
        self.top += n
        if self.top > self.limit:
            raise MemoryError(f"out of memory: need {self.top}, have {self.limit}")
        return base


# ------------------------------------------------------------------ compiler
def compile_model(cfg, w, fmt=isa.FMT_I8, cls_fmt=isa.FMT_I8, max_seq=None, keep=None):
    """keep: optional list of token ids; the chip then works with a pruned
    vocabulary whose token i is keep[i] (tied embedding + classifier rows)."""
    if keep is not None:
        keep = list(keep)
        w = dict(w)
        w["cls"] = np.asarray(w["cls"])[keep]
        w["emb"] = np.asarray(w["emb"])[keep] if not cfg["shared"] else w["cls"]
        cfg = dict(cfg, vocab=len(keep))
    dim, hidden, nl = cfg["dim"], cfg["hidden"], cfg["n_layers"]
    nh, nkv, hs, kvd, vocab = cfg["n_heads"], cfg["n_kv_heads"], cfg["head_size"], cfg["kv_dim"], cfg["vocab"]
    S = max_seq or cfg["seq_len"]
    assert hs % 4 == 0 and S % 4 == 0 and nh % nkv == 0
    kv_mul = nh // nkv
    kvshift = int(math.log2(kv_mul))
    assert (1 << kvshift) == kv_mul

    sd = Alloc(1 << 21)
    img = {}

    def put(words):
        base = sd.take(len(words))
        img[base] = np.asarray(words, dtype=np.uint32)
        return base

    def put_matrix(W, f):
        q, sc = quant_rows(W, f)
        words, nw = pack_rows(q, f, sc)
        return put(words), nw

    L = []
    for l in range(nl):
        e = {}
        e["rms_att"] = put(np.asarray(w["rms_att"][l], np.float32).view(np.uint32))
        e["rms_ffn"] = put(np.asarray(w["rms_ffn"][l], np.float32).view(np.uint32))
        for k in ("wq", "wk", "wv", "wo", "w1", "w2", "w3"):
            e[k], e[k + "_nw"] = put_matrix(w[k][l], fmt)
        L.append(e)
    rms_final = put(np.asarray(w["rms_final"], np.float32).view(np.uint32))
    cls, cls_nw = put_matrix(w["cls"], cls_fmt)
    if cfg["shared"]:
        emb, emb_nw, emb_fmt = cls, cls_nw, cls_fmt
    else:
        emb, emb_nw = put_matrix(w["emb"], cls_fmt)
        emb_fmt = cls_fmt
    # RoPE: per position, C[hs] then S'[hs] (S' = -sin on even, +sin on odd lanes)
    rope = np.zeros((S, 2 * hs), dtype=np.float32)
    for p in range(S):
        for i in range(0, hs, 2):
            freq = 1.0 / (10000.0 ** (i / hs))
            v = p * freq
            c, s = math.cos(v), math.sin(v)
            rope[p, i] = rope[p, i + 1] = c
            rope[p, hs + i] = -s
            rope[p, hs + i + 1] = s
    rope_base = put(rope.reshape(-1).view(np.uint32))
    # KV blocks: per (layer, kv head): K rows | V^T | V scales
    k_row = hs // 4 + 1
    k_off, vt_off, vs_off = 0, S * k_row, S * k_row + hs * (S // 4)
    blk = vs_off + S
    kv_base = sd.take(nl * nkv * blk)
    top = sd.top

    # ---- scratch / XBUF allocation ----
    sp = Alloc(8192)
    X, XB, Q, K, V, OUT = (sp.take(dim) for _ in range(6))
    H1, H3 = sp.take(hidden), sp.take(hidden)
    Wn = sp.take(dim)
    ATT, VSB = sp.take(S), sp.take(S)
    RC = sp.take(2 * hs)            # RC[hs] then RS[hs]
    RS = RC + hs
    T1, T2 = sp.take(hs), sp.take(hs)
    xa = Alloc(8192, align=16)
    X0 = xa.take(max(dim, hidden))
    XQ, XK, XV, XP = xa.take(hs), xa.take(hs), xa.take(hs), xa.take(S)

    P = []
    E = lambda op, **kw: P.append(isa.encode(op, **kw))  # noqa: E731
    V_ = isa.VOPS

    def vop(name, **kw):
        E(isa.OP_VOP, vop=V_[name], **kw)

    def vec(name, dst, a, n, b=0, s=0, t=0, r=0, nfp=0, ds=1, as_=1, bs=1, **kw):
        E(isa.OP_VOP, vop=V_[name], dst=dst, a=a, b=b, n=n, s=s, t=t, r=r, nfp=nfp,
          ds=ds, **{"as": as_}, bs=bs, **kw)

    def scal(name, s, t=0, r=0, **kw):
        E(isa.OP_VOP, vop=V_[name], s=s, t=t, r=r, n=1, **kw)

    def rmsnorm(src, dst, wbase, n, skip=0):
        vec("SUMSQ", 0, src, n, r=1, skip=skip)
        scal("SMUL", 1, 10, r=1, skip=skip)           # * 1/dim
        scal("SADD", 1, 11, r=1, skip=skip)           # + eps
        scal("SRSQRT", 1, r=1, skip=skip)
        E(isa.OP_DMA, mode=isa.DMA_LOAD, base=wbase, local=Wn, n=n, skip=skip)
        vec("MULS", dst, src, n, s=1, skip=skip)
        vec("MUL", dst, dst, n, b=Wn, skip=skip)

    def quant(src, n, xdst, qscale=13, nfp=0, a_h=0, skip=0):
        """XBUF[xdst] = int8(src * 127/amax); s4 = amax * s[qscale]."""
        vec("ABSMAX", 0, src, n, r=2, nfp=nfp, a_h=a_h, skip=skip)
        scal("SRECIP", 2, r=3, skip=skip)
        scal("SMUL", 3, 12, r=3, skip=skip)           # * 127
        scal("SMUL", 2, qscale, r=4, skip=skip)       # amax * (1/127 [ / sqrt(hs)])
        vec("QUANT8", xdst, src, n, s=3, nfp=nfp, a_h=a_h, skip=skip)

    def matvec(base, rows, nw, f, out, accum=0, argmax=0, skip=0):
        E(isa.OP_MXU, base=base, rows=rows, rwords=nw, fmt=f, hdr=1, scale=4, xbase=X0 // 16,
          out=out, accum=accum, argmax=argmax, skip=skip)

    # ---- prologue ----
    for r, v in ((10, 1.0 / dim), (11, 1e-5), (12, 127.0), (13, 1.0 / 127),
                 (14, 1.0 / (127 * math.sqrt(hs))), (15, 1.0 / hidden)):
        E(isa.OP_SETS, r=r, imm=f2u(v))
    E(isa.OP_SETH, hs_scr=hs, hs_xb=0, hs_sd=blk, kvshift=kvshift)
    E(isa.OP_DMA, mode=isa.DMA_DEQ, base=emb, tstride=emb_nw + 1, local=X, n=dim, fmt=emb_fmt)
    E(isa.OP_DMA, mode=isa.DMA_LOAD, base=rope_base, pstride=2 * hs, local=RC, n=2 * hs)

    for l, e in enumerate(L):
        kvb = kv_base + l * nkv * blk
        rmsnorm(X, XB, e["rms_att"], dim)
        quant(XB, dim, X0)
        matvec(e["wq"], nh * hs, e["wq_nw"], fmt, Q)
        matvec(e["wk"], kvd, e["wk_nw"], fmt, K)
        matvec(e["wv"], kvd, e["wv_nw"], fmt, V)
        # RoPE on q (all heads) and k (kv heads)
        for vecbase, cnt in ((Q, nh), (K, nkv)):
            E(isa.OP_LOOP, count=cnt, len=3)
            vec("MUL", T1, vecbase, hs, b=RC, a_h=1)
            vec("MUL", T2, RS, hs, b=vecbase, b_h=1, bswap=1)
            vec("ADD", vecbase, T1, hs, b=T2, dst_h=1)
        # store k, v for this position (H = kv head here: no kv shift)
        E(isa.OP_SETH, hs_scr=hs, hs_xb=0, hs_sd=blk, kvshift=0)
        E(isa.OP_LOOP, count=nkv, len=13)
        quant(K, hs, XK, a_h=1)
        E(isa.OP_DMA, mode=isa.DMA_XROW, base=kvb + k_off, pstride=k_row, base_kv=1, sreg=4, local=XK, n=hs)
        quant(V, hs, XV, a_h=1)
        E(isa.OP_DMA, mode=isa.DMA_SCATTER, base=kvb + vt_off, base_kv=1, stride=S // 4, local=XV, n=hs)
        E(isa.OP_DMA, mode=isa.DMA_SREG, base=kvb + vs_off, pstride=1, base_kv=1, sreg=4)
        # attention, one head per loop iteration (kv head = H >> kvshift)
        E(isa.OP_SETH, hs_scr=hs, hs_xb=0, hs_sd=blk, kvshift=kvshift)
        E(isa.OP_LOOP, count=nh, len=19)
        quant(Q, hs, XQ, qscale=14, a_h=1)
        E(isa.OP_MXU, base=kvb + k_off, base_kv=1, rows=1, rfp=1, rwords=hs // 4, fmt=isa.FMT_I8,
          hdr=1, scale=4, xbase=XQ // 16, out=ATT)
        vec("MAX", 0, ATT, 1, nfp=1, r=5)
        vec("EXPS", ATT, ATT, 1, nfp=1, s=5)
        vec("SUM", 0, ATT, 1, nfp=1, r=6)
        scal("SRECIP", 6, r=6)
        E(isa.OP_DMA, mode=isa.DMA_LOAD, base=kvb + vs_off, base_kv=1, local=VSB, n=1, nfp=1)
        vec("MUL", ATT, ATT, 1, b=VSB, nfp=1)
        vec("ABSMAX", 0, ATT, 1, nfp=1, r=2)
        scal("SRECIP", 2, r=3)
        scal("SMUL", 3, 12, r=3)
        scal("SMUL", 2, 13, r=4)
        scal("SMUL", 4, 6, r=4)
        vec("QUANT8", XP, ATT, 1, nfp=1, s=3)
        E(isa.OP_MXU, base=kvb + vt_off, base_kv=1, rows=hs, rwfp=1, rstride=S // 4, fmt=isa.FMT_I8,
          hdr=0, scale=4, xbase=XP // 16, out=OUT, head_h=1)
        # output projection, accumulated into the residual
        quant(OUT, dim, X0)
        matvec(e["wo"], dim, e["wo_nw"], fmt, XB)                  # XB is free once OUT is quantized
        vec("ADD", X, X, dim, b=XB)                                  # residual (VPU, not MXU accumulate)
        # FFN
        rmsnorm(X, XB, e["rms_ffn"], dim)
        quant(XB, dim, X0)
        matvec(e["w1"], hidden, e["w1_nw"], fmt, H1)
        matvec(e["w3"], hidden, e["w3_nw"], fmt, H3)
        vec("SILUMUL", H1, H1, hidden, b=H3)
        quant(H1, hidden, X0)
        matvec(e["w2"], dim, e["w2_nw"], fmt, XB)
        vec("ADD", X, X, dim, b=XB)
    rmsnorm(X, XB, rms_final, dim, skip=1)
    quant(XB, dim, X0, skip=1)
    matvec(cls, vocab, cls_nw, cls_fmt, 0, argmax=1, skip=1)
    E(isa.OP_END)
    assert len(P) <= 1024, f"program too long: {len(P)}"

    meta = dict(cfg=cfg, fmt=fmt, cls_fmt=cls_fmt, max_seq=S, top=top, n_instr=len(P),
                kv_base=kv_base, kv_block=blk, scratch_top=sp.top, xbuf_top=xa.top,
                weight_words=int(kv_base), bytes_per_token_weights=int(
                    4 * sum(nl * (L[0][k + "_nw"] + 1) * rows for k, rows in
                            (("wq", nh * hs), ("wk", kvd), ("wv", kvd), ("wo", dim), ("w1", hidden),
                             ("w2", dim), ("w3", hidden))) + 4 * vocab * (cls_nw + 1)))
    return img, P, meta


def image_to_array(img, top):
    a = np.zeros(top, dtype=np.uint32)
    for base, words in img.items():
        a[base:base + len(words)] = words
    return a


def main():
    args = sys.argv[1:]
    path, out = args[0], args[1]
    fmt = isa.FMT_I4 if "--fmt" in args and args[args.index("--fmt") + 1] == "i4" else isa.FMT_I8
    cls_fmt = isa.FMT_I4 if "--cls" in args and args[args.index("--cls") + 1] == "i4" else isa.FMT_I8
    seq = int(args[args.index("--seq") + 1]) if "--seq" in args else None
    cfg, w = load_llama2c(path)
    img, P, meta = compile_model(cfg, w, fmt, cls_fmt, seq)
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "sdram.npy"), image_to_array(img, meta["top"]))
    np.save(os.path.join(out, "prog.npy"), np.array([[p & (2**64 - 1), p >> 64] for p in P], dtype=np.uint64))
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k != "cfg"}, indent=1))


if __name__ == "__main__":
    main()
