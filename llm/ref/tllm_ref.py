"""TLLM system reference: executes a program exactly as the RTL does.

State: SDRAM (2M uint32 words), SCRATCH (8192 uint32), XBUF (8192 bytes),
scalar registers, POS/TOK/PLEN/NGEN/SAMP, head loop. The VPU is pluggable
(`vpu` object with .execute(op, sp, xb, dst, a, b, n, ds, as_, bs, bswap, s, t)
-> r bits); fp32 helpers come from fp32ops (numpy, RNE + FTZ).
"""
import numpy as np

import isa
from fp32ops import fmul, fadd, itof

SDRAM_WORDS = 1 << 21
SCRATCH_WORDS = 8192
XBUF_BYTES = 8192
ONE = 0x3F800000


def _key(y):
    y = int(y)
    return (~y & 0xFFFFFFFF) if (y >> 31) else (y | 0x80000000)


def unpack(words, fmt):
    """uint32 array -> int64 array of weights, little-endian lanes."""
    words = np.asarray(words, dtype=np.uint32)
    if fmt == isa.FMT_I8:
        b = words.view(np.uint8).astype(np.int64)
        return np.where(b >= 128, b - 256, b)
    if fmt == isa.FMT_I4:
        w = words.astype(np.int64)
        nib = np.stack([(w >> (4 * k)) & 0xF for k in range(8)], axis=1).reshape(-1)
        return np.where(nib >= 8, nib - 16, nib)
    w = words.astype(np.int64)
    c = np.stack([(w >> (2 * k)) & 3 for k in range(16)], axis=1).reshape(-1)
    return np.where(c == 1, 1, np.where(c == 3, -1, 0))


class Machine:
    def __init__(self, vpu):
        self.vpu = vpu
        self.sdram = np.zeros(SDRAM_WORDS, dtype=np.uint32)
        self.sp = np.zeros(SCRATCH_WORDS, dtype=np.uint32)
        self.xb = np.zeros(XBUF_BYTES, dtype=np.uint8)
        self.sreg = [0] * 16
        self.imem = []
        self.stats = {"mxu_words": 0, "mxu_rows": 0, "vop": 0, "dma": 0}

    # ------------------------------------------------------------------ MXU
    def mxu(self, d, pos, h_sd, h_scr, h_xb):
        rows = (pos + d["rows"]) if d["rfp"] else d["rows"]
        rwords = ((pos + 4) >> 2) if d["rwfp"] else d["rwords"]
        ncols = (pos + 1) if d["rwfp"] else 0
        base = (d["base"] + pos * d["pstride"] + (h_sd if d["base_kv"] else 0)) & 0x1FFFFF
        hdr, fmt = d["hdr"], d["fmt"]
        rowlen = rwords + hdr
        rs_ = d["rstride"]
        stride = rs_ if (rs_ != 0 and rs_ != rowlen and rows > 1) else rowlen
        xs = self.sreg[d["scale"]]
        rsc = ONE if d["rscale"] == 0 else self.sreg[d["rscale"]]
        xbase = (d["xbase"] + ((h_xb >> 4) if d["head_h"] else 0)) & 0x3FF
        out = (d["out"] + (h_scr if d["head_h"] else 0)) & 0x1FFF
        wpw = isa.WEIGHTS_PER_WORD[fmt]
        ncol_all = rwords * wpw
        x = self.xb.astype(np.int64)
        x = np.where(x >= 128, x - 256, x)
        xv = np.zeros(ncol_all, dtype=np.int64)
        lo = xbase * 16
        seg = x[lo:lo + ncol_all]
        xv[:len(seg)] = seg
        if ncols:
            xv[ncols:] = 0
        idx = base + np.arange(rows, dtype=np.int64)[:, None] * stride + hdr + np.arange(rwords)[None, :]
        W = unpack(self.sdram[idx.reshape(-1) & 0x1FFFFF], fmt).reshape(rows, ncol_all)
        acc = (W @ xv).astype(np.int64)
        acc = ((acc + 2**31) % 2**32 - 2**31).astype(np.int32)
        if hdr:
            rsv = self.sdram[(base + np.arange(rows) * stride) & 0x1FFFFF]
        else:
            rsv = np.full(rows, rsc, dtype=np.uint32)
        y = fmul(fmul(itof(acc), rsv), np.full(rows, xs, dtype=np.uint32))
        self.stats["mxu_words"] += rows * rowlen
        self.stats["mxu_rows"] += rows
        if d["argmax"]:
            keys = [_key(v) for v in y]
            best = 0
            for r in range(1, rows):
                if keys[r] > keys[best]:
                    best = r
            self.samp = best
        else:
            addr = (out + np.arange(rows)) & 0x1FFF
            if d["accum"]:
                y = fadd(y, self.sp[addr])
            self.sp[addr] = y

    # ------------------------------------------------------------------ DMA
    def dma(self, d, pos, tok, h_sd, h_scr, h_xb):
        mode = d["mode"]
        addr = (d["base"] + pos * d["pstride"] + tok * d["tstride"] + (h_sd if d["base_kv"] else 0)) & 0x1FFFFF
        xb_mode = mode in (isa.DMA_XROW, isa.DMA_SCATTER)
        local = d["local"] + ((h_xb if xb_mode else h_scr) if d["local_h"] else 0)
        n = (pos + d["n"]) if d["nfp"] else d["n"]
        sval = self.sreg[d["sreg"]]
        self.stats["dma"] += 1
        if mode == isa.DMA_LOAD:
            self.sp[(local + np.arange(n)) & 0x1FFF] = self.sdram[(addr + np.arange(n)) & 0x1FFFFF]
        elif mode == isa.DMA_STORE:
            self.sdram[(addr + np.arange(n)) & 0x1FFFFF] = self.sp[(local + np.arange(n)) & 0x1FFF]
        elif mode == isa.DMA_DEQ:
            fmt = d["fmt"]
            wpw = isa.WEIGHTS_PER_WORD[fmt]
            scale = self.sdram[addr]
            nw = (n + wpw - 1) // wpw
            q = unpack(self.sdram[addr + 1:addr + 1 + nw], fmt)[:n].astype(np.int32)
            self.sp[(local + np.arange(n)) & 0x1FFF] = fmul(itof(q), np.full(n, scale, dtype=np.uint32))
        elif mode == isa.DMA_XROW:
            self.sdram[addr] = sval
            nw = (n + 3) // 4
            loc = local & 0x1FFF
            b = self.xb[loc:loc + 4 * nw]
            if len(b) < 4 * nw:
                b = np.concatenate([b, np.zeros(4 * nw - len(b), dtype=np.uint8)])
            self.sdram[addr + 1:addr + 1 + nw] = b.view(np.uint32)
        elif mode == isa.DMA_SCATTER:
            lane = pos & 3
            a0 = addr + (pos >> 2)
            for i in range(n):
                wa = (a0 + i * d["stride"]) & 0x1FFFFF
                w = int(self.sdram[wa])
                w = (w & ~(0xFF << (8 * lane))) | (int(self.xb[(local + i) & 0x1FFF]) << (8 * lane))
                self.sdram[wa] = w & 0xFFFFFFFF
        elif mode == isa.DMA_SREG:
            self.sdram[addr] = sval
        else:
            raise ValueError(f"DMA mode {mode}")

    # ------------------------------------------------------------------ run
    def run(self, prompt, ngen, max_steps=10**8, trace=None):
        prog = [isa.decode(w) for w in self.imem]
        plen = len(prompt)
        pos, tok, emitted = 0, prompt[0], 0
        self.samp = 0
        out = []
        hs_scr = hs_xb = hs_sd = kvshift = 0
        while True:
            pc, H = 0, 0
            in_loop, lp_start, lp_end, lp_count = False, 0, 0, 0
            while True:
                d = prog[pc]
                op = d["op"]
                h_scr = (H * hs_scr) & 0x1FFF
                h_xb = (H * hs_xb) & 0x1FFF
                h_sd = (((H >> kvshift) & 0x1FFF) * hs_sd) & 0x1FFFFF
                skip = d["skip"] and (pos + 1) < plen
                if trace:
                    trace(self, pc, d, pos, H)
                if op == isa.OP_END and not skip:
                    break
                if not skip:
                    if op == isa.OP_SETS:
                        if d["r"]:
                            self.sreg[d["r"]] = d["imm"]
                    elif op == isa.OP_SETH:
                        hs_scr, hs_xb, hs_sd, kvshift = d["hs_scr"], d["hs_xb"], d["hs_sd"], d["kvshift"]
                    elif op == isa.OP_LOOP:
                        in_loop = d["count"] != 0 and d["len"] != 0
                        H, lp_count, lp_start, lp_end = 0, d["count"], pc + 1, pc + d["len"]
                        pc += 1
                        continue
                    elif op == isa.OP_VOP:
                        self.stats["vop"] += 1
                        vop = d["vop"]
                        dst = (d["dst"] + ((h_xb if vop == isa.VOPS["QUANT8"] else h_scr) if d["dst_h"] else 0)) & 0x1FFF
                        a = (d["a"] + (h_scr if d["a_h"] else 0)) & 0x1FFF
                        b = (d["b"] + (h_scr if d["b_h"] else 0)) & 0x1FFF
                        n = ((pos + d["n"]) if d["nfp"] else d["n"]) & 0x3FFF
                        r = self.vpu.execute(vop, self.sp, self.xb, dst, a, b, n, d["ds"], d["as"],
                                             d["bs"], d["bswap"], self.sreg[d["s"]], self.sreg[d["t"]])
                        if vop == isa.VOPS["QUANT8"]:
                            # top-level byte assembler zero-pads the last partial word
                            end = dst + n
                            pad = (-end) % 4
                            if pad:
                                self.xb[end:end + pad] = 0
                        if d["r"]:
                            self.sreg[d["r"]] = int(r) & 0xFFFFFFFF
                    elif op == isa.OP_MXU:
                        self.mxu(d, pos, h_sd, h_scr, h_xb)
                    elif op == isa.OP_DMA:
                        self.dma(d, pos, tok, h_sd, h_scr, h_xb)
                # advance
                if in_loop and pc == lp_end:
                    if H + 1 < lp_count:
                        H += 1
                        pc = lp_start
                    else:
                        in_loop, H = False, 0
                        pc += 1
                else:
                    pc += 1
                max_steps -= 1
                if max_steps <= 0:
                    raise RuntimeError("step limit")
            # END
            if pos + 1 < plen:
                tok = prompt[pos + 1]
                pos += 1
            else:
                tok = self.samp
                out.append(tok)
                emitted += 1
                if emitted >= ngen:
                    return out
                pos += 1
