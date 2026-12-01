"""TLLM system reference: executes a program exactly as the RTL does.

State: SDRAM (2M uint32 words), SCRATCH (8192 uint32), XBUF (8192 bytes),
scalar registers, POS/TOK/PLEN/NGEN/SAMP, head loop. The VPU is pluggable
(`vpu` object with .execute(op, sp, xb, dst, a, b, n, ds, as_, bs, bswap, s, t)
-> r bits); fp32 helpers come from fp32ops (numpy, RNE + FTZ).
"""

import numpy as np

from tllm import isa
from tllm.arith.fp32ops import fmul, fadd, itof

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
        self.stats = {"mxu_words": 0, "mxu_rows": 0, "vop": 0, "dma": 0, "ring_words": 0}
        self.ring = np.zeros(0, dtype=np.uint32)   # this run's host weight stream
        self.ring_rd = 0                     # words consumed (rewound by LOOPK rw=1)
        self.feed = None                     # feed(pos, toks, plen) -> list of uint32 arrays

    def ring_take(self, n):
        if self.ring_rd + n > len(self.ring):
            raise RuntimeError(f"ring underrun: need {n} at {self.ring_rd} of {len(self.ring)}")
        out = self.ring[self.ring_rd:self.ring_rd + n]
        self.ring_rd += n
        self.stats["ring_words"] += n
        return out

    # ------------------------------------------------------------------ MXU
    def mxu(self, d, pos, h_sd, h_scr, h_xb, h_arg=None):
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
        if d["base"] == isa.RING:
            words = self.ring_take(rows * rowlen).reshape(rows, rowlen)
            W = unpack(words[:, hdr:].reshape(-1), fmt).reshape(rows, ncol_all)
            ring_hdr = words[:, 0] if hdr else None
        else:
            idx = base + np.arange(rows, dtype=np.int64)[:, None] * stride + hdr + np.arange(rwords)[None, :]
            W = unpack(self.sdram[idx.reshape(-1) & 0x1FFFFF], fmt).reshape(rows, ncol_all)
            ring_hdr = None
        acc = np.rint(W.astype(np.float64) @ xv.astype(np.float64)).astype(np.int64)   # exact: |acc| < 2^53
        acc = ((acc + 2**31) % 2**32 - 2**31).astype(np.int32)
        if hdr and ring_hdr is not None:
            rsv = ring_hdr
        elif hdr:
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
            # the row-index offset is H*hs_scr in 16 bits (ctrl.sv h_arg), not the
            # 13-bit scratch offset: chunked lm_heads reach rows far above 8191
            harg = h_scr if h_arg is None else h_arg
            gidx = best + (harg if d["head_h"] else 0) + (d["rstride"] if d["base"] == isa.RING else 0)
            k = self.cur_K
            if self.best[k] is None or keys[best] > self.best[k][0]:
                self.best[k] = (keys[best], gidx)
            self.samp = self.best[k][1]
        else:
            addr = (out + np.arange(rows)) & 0x1FFF
            if d["accum"]:
                y = fadd(y, self.sp[addr])
            self.sp[addr] = y

    # ------------------------------------------------------------------ DMA
    def dma(self, d, pos, tok, h_sd, h_scr, h_xb, k_sd=0, H=0):
        mode = d["mode"]
        tmul = H if d["t_is_h"] else tok
        addr = (d["base"] + pos * d["pstride"] + tmul * d["tstride"] + (h_sd if d["base_kv"] else 0)
                + (k_sd if d["base_k"] else 0)) & 0x1FFFFF
        xb_mode = mode in (isa.DMA_XROW, isa.DMA_SCATTER)
        local = d["local"] + ((h_xb if xb_mode else h_scr) if d["local_h"] else 0)
        n = (pos + d["n"]) if d["nfp"] else d["n"]
        sval = self.sreg[d["sreg"]]
        self.stats["dma"] += 1
        ring = d["base"] == isa.RING
        if mode == isa.DMA_LOAD and ring:
            self.sp[(local + np.arange(n)) & 0x1FFF] = self.ring_take(n)
        elif mode == isa.DMA_DEQ and ring:
            fmt = d["fmt"]
            wpw = isa.WEIGHTS_PER_WORD[fmt]
            nw = (n + wpw - 1) // wpw
            w = self.ring_take(1 + nw)
            q = unpack(w[1:], fmt)[:n].astype(np.int32)
            self.sp[(local + np.arange(n)) & 0x1FFF] = fmul(itof(q), np.full(n, w[0], dtype=np.uint32))
        elif mode == isa.DMA_LOAD:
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
    def run(self, prompt, ngen, max_steps=10**8, trace=None, drafts=None, host=None, tree=None):
        """Generate ngen tokens after `prompt`. A run of the program covers
        BATCH positions: prefill batches inside the prompt; in generation the
        current token plus up to KMAX-1 drafts from drafts(seq) (speculative
        verification, see isa.py). With drafts, the run that ends the prompt
        also carries up to KMAX - (prompt tokens left) drafts after them.

        host (long-context mode, tllm.host.kvstore.SimHost): supplies each
        run's program (host.program(pos)) and stream (host.feed) and is told
        after each run which positions became final (host.after_run).

        tree (tree verification, docs/speculative.md; with a host): tree(seq,
        k) -> up to k draft nodes [(token, parent)], parent -1 = the current
        token, else an earlier node. Before the run host.before_run(m, pos,
        parents) writes the tree table; after it the chip reports every
        slot's prediction (self.tree_emits) and the host keeps the longest
        path the predictions confirm."""
        prog = [isa.decode(w) for w in self.imem]
        feed = host.feed if host is not None else self.feed
        plen = len(prompt)
        pos, emitted = 0, 0
        seq = list(prompt)                   # accepted tokens
        out = []
        hs_scr = hs_xb = hs_sd = kvshift = ls_sd = ks_sd = 0
        kmax = 1
        self.runs = 0
        self.tree_emits = []                 # tree mode: per token-emitting run, the slots' predictions
        while True:
            if host is not None:               # this run's own program (loaded while the chip waits)
                self.imem = host.program(pos)
                prog = [isa.decode(w) for w in self.imem]
            run_drafts = []        # asked at most once per run, when a token-emitting run is planned
            parents = []           # tree mode: the batch slots' parents (for the tree table)

            def get_drafts(k):
                if not run_drafts:
                    if tree:
                        nodes = list(tree(seq, k))[:k]
                        # placeholder nodes (token -1, tllm.host.tree.aligned_layout) run as token 0
                        run_drafts.append(([max(t, 0) for t, _ in nodes], [p for _, p in nodes],
                                           [t for t, _ in nodes]))
                    elif drafts:
                        run_drafts.append((list(drafts(seq)), None, None))
                return run_drafts[0][:2] if run_drafts else ([], None)

            def plan(kmax):
                if pos < plen:
                    left = plen - pos
                    if left > kmax:                  # prefill batch inside the prompt
                        return kmax, seq[pos:pos + kmax], []
                    d, par = get_drafts(kmax - left)  # the run that ends the prompt
                    d = d[:kmax - left]
                    root = left - 1
                else:
                    d, par = get_drafts(kmax - 1)
                    d = d[:kmax - 1]
                    root = 0
                if par is not None:                  # node i is batch slot root+1+i
                    parents[:] = list(range(-1, root)) + [root if p < 0 else root + 1 + p for p in par[:len(d)]]
                return root + 1 + len(d), seq[pos:pos + root + 1] + d, d
            batch, run_toks, dr = plan(kmax)
            self.best = [None] * max(batch, 1)
            if tree and host is not None:        # the tree table (a chain inside the prompt)
                host.before_run(self, pos, parents if parents else list(range(-1, batch - 1)))

            def refeed():
                if feed is not None:
                    parts = [np.asarray(a, dtype=np.uint32) for a in feed(pos, run_toks, plen)]
                    self.ring = np.concatenate(parts) if parts else np.zeros(0, dtype=np.uint32)
                    self.ring_rd = 0
            refeed()
            pc, H, L = 0, 0, 0
            in_loop, lp_start, lp_end, lp_count = False, 0, 0, 0
            in_loopl, ll_start, ll_end, ll_count = False, 0, 0, 0
            in_loopk, lk_start, lk_end, lk_rw, lk_mark, lk_k0 = False, 0, 0, 0, 0, 0
            K = batch - 1                    # outside a LOOPK: the batch's last position
            while True:
                d = prog[pc]
                op = d["op"]
                pe = pos + K                 # effective position
                tk = run_toks[K] if K < len(run_toks) else seq[-1]
                self.cur_K = K
                h_scr = (H * hs_scr) & 0x1FFF
                h_arg = (H * hs_scr) & 0xFFFF
                h_xb = (H * hs_xb) & 0x1FFF
                h_sd = ((((H >> kvshift) & 0x1FFF) * hs_sd) + (L & 0x1FFF) * ls_sd) & 0x1FFFFF
                k_sd = ((K & 0x1FFF) * ks_sd) & 0x1FFFFF
                skip = d["skip"] and (pos + batch) < plen
                if trace:
                    self.cur_L = L
                    trace(self, pc, d, pos, H)
                if op == isa.OP_END and not skip:
                    break
                if not skip:
                    if op == isa.OP_SETS:
                        if d["r"]:
                            self.sreg[d["r"]] = d["imm"]
                    elif op == isa.OP_SETK:
                        kmax = max(1, d["kmax"])
                        if pc == 0:
                            nb, nt, ndr = plan(kmax)
                            if nb != batch:
                                batch, run_toks, dr = nb, nt, ndr
                                self.best = [None] * batch
                                if tree and host is not None:
                                    host.before_run(self, pos, parents if parents else list(range(-1, batch - 1)))
                                refeed()
                            K = batch - 1
                    elif op == isa.OP_SETH:
                        hs_scr, hs_xb, hs_sd, kvshift = d["hs_scr"], d["hs_xb"], d["hs_sd"], d["kvshift"]
                        ls_sd, ks_sd = d["ls_sd"], d["ks_sd"]
                    elif op == isa.OP_LOOP:
                        in_loop = d["count"] != 0 and d["len"] != 0
                        H, lp_count, lp_start, lp_end = 0, d["count"], pc + 1, pc + d["len"]
                        pc += 1
                        continue
                    elif op == isa.OP_LOOPL:
                        in_loopl = d["count"] != 0 and d["len"] != 0
                        L, ll_count, ll_start, ll_end = 0, d["count"], pc + 1, pc + d["len"]
                        pc += 1
                        continue
                    elif op == isa.OP_LOOPK:
                        in_loopk = d["len"] != 0
                        lk_k0 = max(0, plen - 1 - pos) if d["pred"] else 0
                        K, lk_start, lk_end, lk_rw, lk_mark = lk_k0, pc + 1, pc + d["len"], d["rw"], self.ring_rd
                        pc += 1
                        continue
                    elif op == isa.OP_VOP:
                        self.stats["vop"] += 1
                        vop = d["vop"]
                        dst = (d["dst"] + ((h_xb if vop == isa.VOPS["QUANT8"] else h_scr) if d["dst_h"] else 0)) & 0x1FFF
                        a = (d["a"] + (h_scr if d["a_h"] else 0)) & 0x1FFF
                        b = (d["b"] + (h_scr if d["b_h"] else 0)) & 0x1FFF
                        n = ((pe + d["n"]) if d["nfp"] else d["n"]) & 0x3FFF
                        r = self.vpu.execute(vop, self.sp, self.xb, dst, a, b, n, d["ds"], d["as"],
                                             d["bs"], d["bswap"], self.sreg[d["s"]], self.sreg[d["t"]])
                        if vop == isa.VOPS["QUANT8"]:
                            end = dst + n
                            pad = (-end) % 4
                            if pad:
                                self.xb[end:end + pad] = 0
                        if d["r"]:
                            self.sreg[d["r"]] = int(r) & 0xFFFFFFFF
                    elif op == isa.OP_MXU:
                        self.mxu(d, pe, h_sd, h_scr, h_xb, h_arg)
                    elif op == isa.OP_DMA:
                        self.dma(d, pe, tk, h_sd, h_scr, h_xb, k_sd, H)
                # advance: inner-most loop first (K, then H, then L). The compiler
                # never lets an H loop nested inside a K loop end on the K loop's last
                # instruction (that would need H to close first).
                if in_loopk and in_loop and pc == lk_end == lp_end and lp_start > lk_start:
                    raise RuntimeError(f"pc {pc}: H loop inside K loop ends on the same instruction")
                if in_loopk and pc == lk_end:
                    if K + 1 < batch:
                        K += 1
                        if lk_rw:
                            self.ring_rd = lk_mark
                        pc = lk_start
                        continue
                    in_loopk, K = False, batch - 1
                if in_loop and pc == lp_end:
                    if H + 1 < lp_count:
                        H += 1
                        pc = lp_start
                        continue
                    in_loop, H = False, 0
                if in_loopl and pc == ll_end:
                    if L + 1 < ll_count:
                        L += 1
                        pc = ll_start
                        continue
                    in_loopl, L = False, 0
                pc += 1
                max_steps -= 1
                if max_steps <= 0:
                    raise RuntimeError("step limit")
            # END
            self.runs += 1
            if feed is not None and self.ring_rd != len(self.ring):
                raise RuntimeError(f"stream not fully consumed: {self.ring_rd} of {len(self.ring)}")
            if pos + batch < plen:
                if host is not None:
                    host.after_run(self, pos, pos + batch)
                pos += batch                 # still inside the prompt
                continue
            preds = [b[1] if b is not None else 0 for b in self.best]
            # verify the drafts after the current token (the prompt's last token in
            # the run that ends the prompt, at batch index aoff; else index 0)
            cur = plen - 1 if pos < plen else pos
            aoff = cur - pos
            if tree:
                # the chip reports every slot's prediction; the host keeps the
                # longest path of nodes whose tokens the predictions confirm
                self.tree_emits.append(preds[aoff:batch])
                raw = [None] * (aoff + 1) + list(run_drafts[0][2])    # placeholders keep token -1
                path, node = [], aoff
                while True:
                    nxt = next((s for s in range(node + 1, batch)
                                if parents[s] == node and raw[s] == preds[node]), None)
                    if nxt is None:
                        break
                    path.append(nxt)
                    node = nxt
                acc = len(path)
                new = [run_toks[s] for s in path] + [preds[node]]
                if host is not None:
                    host.after_run(self, pos, cur + acc + 1, slots=list(range(aoff + 1)) + path)
            else:
                acc = 0
                while acc < len(dr) and aoff + acc + 1 < batch and preds[aoff + acc] == dr[acc]:
                    acc += 1
                new = dr[:acc] + [preds[aoff + acc]]
                if host is not None:         # final: the prompt's rest, the current token, accepted drafts
                    host.after_run(self, pos, cur + acc + 1)
            pos = cur + acc + 1
            for t in new:
                out.append(t)
                seq.append(t)
                emitted += 1
            if emitted >= ngen:
                return out[:ngen]
