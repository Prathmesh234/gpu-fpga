"""Compile BitNet b1.58 (1bitLLM large / xl / 3B) for TLLM in *streamed* mode.

Weights never live on the board: the host streams them into the SDRAM ring
in program order every token (ring-mode MXU/DMA reads, base == isa.RING).
What stays on the board: RoPE tables, constants, the KV cache, the FFN spill.

Per token the host stream carries (see `Streamer.words`):
    fp32 embedding row (D)
    per layer: 8 fp32 constants (per-tensor weight scales),
               input_layernorm (D),
               per head h: q_h rows, k_h rows, v_h rows   (T2, Q/K rows permuted
                          so HF rotate_half becomes adjacent-pair RoPE)
               inner_attn_ln (D), o_proj rows (T2),
               post_attention_layernorm (D),
               per FFN chunk c: gate_c rows, up_c rows (T2), ffn_layernorm[c] (C)
               down_proj rows (T2)
    if a token is sampled at this position: final norm (D), lm_head rows
    (I4 or I8 with per-row fp32 headers)

Program: see `compile_bitnet`; docs/streaming.md explains the numerics
(per-head QKV, two-pass FFN normalisation: the RMSNorm factor cancels in the
absmax quantisation, so only the dequant scale carries it).
"""
import math

import numpy as np

from tllm import isa
from tllm.arith.fp32ops import f2u
from tllm.compiler.common import Alloc, quant_rows, pack_rows
from tllm.compiler.ternary import t2_words

RING = isa.RING


def rope_perm(hd):
    """Row order turning HF rotate_half pairs (j, j+hd/2) into (2j, 2j+1)."""
    half = hd // 2
    p = np.empty(hd, dtype=np.int64)
    p[0::2] = np.arange(half)
    p[1::2] = np.arange(half) + half
    return p


def t2_matrix(q):
    """ternary int matrix (rows, cols) -> uint32 T2 words, rows padded to 16."""
    rows, cols = q.shape
    nw = (cols + 15) // 16
    pad = np.zeros((rows, nw * 16), dtype=np.int64)
    pad[:, :cols] = q
    return t2_words(pad.reshape(-1)).reshape(rows, nw)


class BitnetProgram:
    def __init__(self, model, max_seq=64, chunk=512, cls_fmt=isa.FMT_I4, kmax=1, o_chunk=None, lm_chunk=None,
                 cls_quant="absmax", cls_split=0, host_kv=False, tree=False):
        """host_kv: long-context mode (docs/long_context.md) - the KV cache lives
        in the host's RAM; max_seq is then only the RoPE table's length.
        tree (host_kv only): each run verifies a tree of drafts
        (docs/speculative.md) - every batch slot takes its RoPE row and an
        attention mask over the batch from a per-run tree table the host
        writes before the run (tree_rows)."""
        cfg = model.cfg
        assert 1 <= kmax <= 15, "the chip keeps per-position state for at most 15 positions (4-bit K)"
        self.model, self.cfg = model, cfg
        D, I, nl, nh, hd = cfg.hidden, cfg.intermediate, cfg.n_layers, cfg.n_heads, cfg.head_size
        V = cfg.vocab_size
        assert cfg.n_kv_heads == nh, "MHA only"
        assert D % 16 == 0 and I % chunk == 0 and chunk % 16 == 0 and hd % 4 == 0
        S = max_seq
        nch = I // chunk
        self.D, self.I, self.nl, self.nh, self.hd, self.V, self.S, self.C, self.nch = D, I, nl, nh, hd, V, S, chunk, nch
        self.cls_fmt = cls_fmt
        self.kmax = kmax
        # prefill re-reads each weight chunk once per batch position, so every
        # chunk inside a LOOPK must fit in the ring: o_proj goes in row chunks
        self.OC = o_chunk or cfg.hidden
        assert cfg.hidden % self.OC == 0
        self.LC = lm_chunk                            # lm_head rows per chunk (None: one pass, last position only)

        # ---------------- resident SDRAM image ----------------
        sd = Alloc(1 << 21)
        self.img = {}

        def put(words):
            base = sd.take(len(words))
            self.img[base] = np.asarray(words, dtype=np.uint32)
            return base
        const = np.zeros(16, dtype=np.float32)
        const[0] = 1.0
        self.const_base = put(const.view(np.uint32))
        # RoPE tables exactly as the reference: float32 pos * stored inv_freq
        inv = model.inv_freq.astype(np.float32)
        pos = np.arange(S).astype(np.float32)
        fr = pos[:, None] * inv[None, :]
        c, s_ = np.cos(fr).astype(np.float32), np.sin(fr).astype(np.float32)
        rope = np.zeros((S, 2 * hd), dtype=np.float32)
        rope[:, 0:hd:2] = c
        rope[:, 1:hd:2] = c
        rope[:, hd + 0::2] = -s_
        rope[:, hd + 1::2] = s_
        self.rope_base = put(rope.reshape(-1).view(np.uint32))
        self.rope_rows = rope
        k_row = hd // 4 + 1
        self.k_row = k_row
        self.host_kv = host_kv
        self.tree = tree
        if tree:
            assert host_kv, "tree verification needs long-context mode (a program per run)"
            # 16 rows of [RoPE row][16-entry attention mask], one per batch slot;
            # a run at P reads row K at TT - P*TW + (P+K)*TW (pos-stride
            # addressing), so TT must not be below S*TW
            self.TW = 2 * hd + 16
            if sd.top < S * self.TW:
                sd.take(S * self.TW - sd.top)
            self.tt_base = sd.take(16 * self.TW)
        if host_kv:
            # no KV cache on the board: one working block, refilled for each
            # (layer, head) from the stream (sized here for the longest run)
            assert kmax > 1, "host-held KV needs the batched program (kmax > 1)"
            self.kv_base = None
            self.wb_base = sd.take(self.wb_layout(S)[3])
        else:
            self.k_off, self.vt_off, self.vs_off = 0, S * k_row, S * k_row + hd * (S // 4)
            self.blk = self.vs_off + S
            self.kv_base = sd.take(nl * nh * self.blk)
        self.spill = sd.take(I)
        # prefill: one SDRAM slot per batch position (X, h, attention out, h2,
        # FFN spill, per-chunk stats); kmax = 1 uses the single-position program
        nchunk = I // chunk
        self.slot = 4 * D + I + 2 * nchunk
        if host_kv:
            # + the position's K and V rows for every (layer, head), which the
            # host reads back after the run: [K row][V row] per (L, H), each
            # [fp32 scale][hd int8] like a cached K row
            self.SKV = self.slot
            self.kv_store_words = nl * nh * 2 * k_row
            self.slot += self.kv_store_words
        self.slots = sd.take(self.slot * kmax) if kmax > 1 else 0
        sd.take(0, align=256)
        self.ring_base = sd.top
        ring_words = (1 << 21) - self.ring_base
        self.ring_log2 = int(math.floor(math.log2(ring_words)))
        self.ring_size = 1 << self.ring_log2
        assert self.ring_base % 256 == 0 and self.ring_base + self.ring_size <= (1 << 21)

        # ---------------- streamed weights, prepared once ----------------
        perm = rope_perm(hd)
        self.layers = []
        for L in model.layers:
            e = {}
            sc = np.zeros(8, dtype=np.float32)
            for i, k in enumerate(("q", "k", "v", "o", "gate", "up", "down")):
                sc[i] = L[k].scale[0, 0]
            e["const"] = sc.view(np.uint32)
            q = L["q"].q.astype(np.int64)
            k = L["k"].q.astype(np.int64)
            v = L["v"].q.astype(np.int64)
            heads = []
            for h in range(nh):
                rows = slice(h * hd, (h + 1) * hd)
                heads.append(np.concatenate([
                    t2_matrix(q[rows][perm]).reshape(-1),
                    t2_matrix(k[rows][perm]).reshape(-1),
                    t2_matrix(v[rows]).reshape(-1)]))
            e["qkv"] = np.concatenate(heads)
            e["o"] = t2_matrix(L["o"].q.astype(np.int64)).reshape(-1)
            g = L["gate"].q.astype(np.int64)
            u = L["up"].q.astype(np.int64)
            fw = np.asarray(L["ffn"], dtype=np.float32)
            ch = []
            for cc in range(nch):
                rows = slice(cc * chunk, (cc + 1) * chunk)
                ch.append(np.concatenate([t2_matrix(g[rows]).reshape(-1), t2_matrix(u[rows]).reshape(-1),
                                          fw[rows].view(np.uint32)]))
            e["ffn"] = np.concatenate(ch)
            # down_proj streamed as column chunks: chunk c = W_down[:, cC:(c+1)C], row major
            dq = L["down"].q.astype(np.int64)
            e["down"] = np.concatenate([t2_matrix(dq[:, cc * chunk:(cc + 1) * chunk]).reshape(-1)
                                        for cc in range(nch)])
            for nm in ("input", "inner", "post"):
                e[nm] = np.asarray(L[nm], dtype=np.float32).view(np.uint32)
            self.layers.append(e)
        self.final_norm = np.asarray(model.final_norm, dtype=np.float32).view(np.uint32)
        if cls_quant == "absmax":                 # round to nearest, s = absmax / qmax
            qcls, scls = quant_rows(model.embed, cls_fmt)
        else:                                     # tllm/models/classifier.py: "mse" or "gptq-mse"
            from tllm.models.classifier import classifier_rows
            qcls, scls = classifier_rows(model, "int4" if cls_fmt == isa.FMT_I4 else "int8", cls_quant)
        self.cls_quant = cls_quant
        # classifier sections streamed in order, each (fmt, first row, rows): with
        # cls_split = F the F lowest token ids (the most frequent BPE pieces) are
        # int8 rows and the rest cls_fmt - most of int8's fidelity for ~13% of its
        # extra bytes (studies/classifier_quant.py); argmax merges across the sections.
        F = cls_split if 0 < cls_split < cfg.vocab_size else 0
        self.cls_parts = ([(isa.FMT_I8, 0, F), (cls_fmt, F, cfg.vocab_size - F)] if F
                          else [(cls_fmt, 0, cfg.vocab_size)])
        q8, s8 = quant_rows(model.embed[:F], isa.FMT_I8) if F else (None, None)
        self.set_cls_rows(qcls, scls, q8, s8)
        self.embed = model.embed.astype(np.float32)
        if kmax > 1:
            self.prog = self._program_prefill(0)
        else:
            self._program()

    # ------------------------------------------------------------------ host-held KV
    def wb_n(self, pos):
        """Positions the working block holds in a run starting at pos."""
        return min(pos + self.kmax, self.S)

    def wb_layout(self, n):
        """Working block for n positions (host-KV mode): n K rows of k_row words,
        V transposed (hd rows, Rv words apart, byte j = position j), n V scales.
        Returns (Rv, vt_off, vs_off, words)."""
        Rv = (n + 3) // 4
        vt = n * self.k_row
        vs = vt + self.hd * Rv
        return Rv, vt, vs, vs + n

    def tree_rows(self, pos, parents):
        """The tree table for a run whose batch starts at pos: (SDRAM word
        address, words) the host writes before the run. parents[k] = the batch
        slot that slot k extends (-1 for slot 0; slot k - 1 throughout a chain):
        slot k gets the RoPE row of position pos + depth(k) and a mask that
        lets it attend to itself and its ancestors only (-1e9 elsewhere, which
        the VPU's exp turns into exactly 0)."""
        n = len(parents)
        assert self.tree and 1 <= n <= 16
        depth = [0] * n
        out = np.zeros((16, self.TW), np.float32)
        for k in range(n):
            p = parents[k]
            assert (k == 0 and p == -1) or 0 <= p < k, f"slot {k}: parent {p}"
            depth[k] = 0 if p < 0 else depth[p] + 1
            assert pos + depth[k] < self.S, "the tree reaches past the RoPE table"
            out[k, :2 * self.hd] = self.rope_rows[pos + depth[k]]
            mask = np.full(16, -1e9, np.float32)
            a = k
            while a >= 0:
                mask[a] = 0.0
                a = parents[a]
            mask[n:] = 0.0
            out[k, 2 * self.hd:] = mask
        return self.tt_base, out[:n].reshape(-1).view(np.uint32)

    def program_for(self, pos):
        """The program for a run whose batch starts at pos: in host-KV mode the
        working block's layout (and the copy of the past into it) depends on
        the run, so the host loads a new program before each run."""
        return self._program_prefill(pos) if self.host_kv else self.prog

    # ------------------------------------------------------------------ stream
    def set_cls_rows(self, q, s, q8=None, s8=None):
        """(Re)pack the classifier into the sections' formats: q, s for every row
        (the int4/cls_fmt values); q8, s8 for the int8 section's rows, if any."""
        words, self.cls_nws = [], []
        for fmt, r0, n in self.cls_parts:
            if fmt == isa.FMT_I8 and q8 is not None and len(self.cls_parts) > 1:
                w, nw = pack_rows(q8[r0:r0 + n], fmt, s8[r0:r0 + n])
            else:
                w, nw = pack_rows(q[r0:r0 + n], fmt, s[r0:r0 + n])
            words.append(w)
            self.cls_nws.append(nw)
        self.cls_words = np.concatenate(words) if len(words) > 1 else words[0]
        self.cls_nw = self.cls_nws[0]

    def stream_body(self):
        """The part of every run's stream between the embedding rows and the
        classifier, in program order: (uint32 words, kind) with kind 't2'
        (ternary, sent base-3) or 'raw'; in host-KV mode also ((L, H), 'kv')
        where (layer L, head H)'s past K/V block goes (runs with pos > 0)."""
        C, D = self.C, self.D
        nw = C * (D // 16)
        out = []
        for li, e in enumerate(self.layers):
            out += [(e["const"], "raw"), (e["input"], "raw")]
            if self.host_kv:
                qn = len(e["qkv"]) // self.nh
                for h in range(self.nh):
                    out += [((li, h), "kv"), (e["qkv"][h * qn:(h + 1) * qn], "t2")]
            else:
                out.append((e["qkv"], "t2"))
            out += [(e["inner"], "raw"), (e["o"], "t2"), (e["post"], "raw")]
            for c in range(self.nch):
                b = c * (2 * nw + C)
                out += [(e["ffn"][b:b + 2 * nw], "t2"), (e["ffn"][b + 2 * nw:b + 2 * nw + C], "raw")]
            out += [(e["down"], "t2")]
        return out

    def stream_tail(self):
        """Final norm and classifier: streamed when the batch reaches the end of the prompt."""
        return [(self.final_norm, "raw"), (self.cls_words, "raw")]

    def segments(self, pos, toks, plen, kv=None):
        """The host weight stream for one run (a batch of positions pos..), in
        program order, as (uint32 words, kind), kind 't2' (ternary, sent
        base-3) or 'raw'. toks: the batch's tokens (or a single token).
        Host-KV mode: kv (tllm.host.kvstore.KVStore) supplies each (layer,
        head)'s past K/V block, streamed just before that head's QKV rows."""
        toks = [toks] if np.isscalar(toks) else list(toks)
        out = [(self.embed[t].view(np.uint32), "raw") for t in toks]
        for w, kind in self.stream_body():
            if kind != "kv":
                out.append((w, kind))
            elif pos > 0:
                out.append((kv.block(*w, pos), "raw"))
        if pos + len(toks) >= plen:
            out += self.stream_tail()
        return out

    def words(self, pos, toks, plen, kv=None):
        return [w for w, _ in self.segments(pos, toks, plen, kv)]

    def words_per_token(self, sampled=True):
        n = self.D
        for e in self.layers:
            n += sum(len(e[k]) for k in ("const", "input", "qkv", "inner", "o", "post", "ffn", "down"))
        if sampled:
            n += self.D + len(self.cls_words)
        return n

    # ------------------------------------------------------------------ program
    def _program(self):
        """Low-memory program: two full-width fp32 buffers (X residual, OUT),
        norm weights applied in streamed chunks, FFN buffers inside OUT,
        down_proj as column chunks accumulated into X (fits the 3B)."""
        D, I, nl, nh, hd, S, C, nch = self.D, self.I, self.nl, self.nh, self.hd, self.S, self.C, self.nch
        NC = max(c for c in range(16, 513, 16) if D % c == 0)       # norm chunk
        self.NC = NC
        sp = Alloc(8192)
        X, OUT = sp.take(D), sp.take(D)
        H1, H3, WC = OUT, OUT + C, OUT + 2 * C                     # FFN, while OUT is dead
        if 3 * C > D:
            H1, H3, WC = sp.take(C), sp.take(C), sp.take(C)
        QH, KH, VH, T1, T2 = (sp.take(hd) for _ in range(5))
        RC = sp.take(2 * hd)
        RS = RC + hd
        ATT, VSB = sp.take(S), sp.take(S)
        WN = sp.take(NC)
        CONST, ONE = sp.take(8), sp.take(1)
        AMARR, SSARR = sp.take(nch), sp.take(nch)
        xa = Alloc(8192, align=16)
        X0 = xa.take(D)
        XQ, XK, XV, XP = xa.take(hd), xa.take(hd), xa.take(hd), xa.take(S)
        assert C <= D
        self.scratch_top, self.xbuf_top = sp.top, xa.top
        k_row = hd // 4 + 1
        blk = self.blk

        P = []
        E = lambda op, **kw: P.append(isa.encode(op, **kw))  # noqa: E731
        Vv = isa.VOPS

        def vec(name, dst, a, n, b=0, s=0, t=0, r=0, nfp=0, ds=1, as_=1, bs=1, **kw):
            E(isa.OP_VOP, vop=Vv[name], dst=dst, a=a, b=b, n=n, s=s, t=t, r=r, nfp=nfp,
              ds=ds, **{"as": as_}, bs=bs, **kw)

        def scal(name, s, t=0, r=0, **kw):
            E(isa.OP_VOP, vop=Vv[name], s=s, t=t, r=r, n=1, **kw)

        def quant(src, n, xdst, qscale=13, nfp=0, skip=0, **kw):
            vec("ABSMAX", 0, src, n, r=2, nfp=nfp, skip=skip, **kw)
            scal("SRECIP", 2, r=3, skip=skip)
            scal("SMUL", 3, 12, r=3, skip=skip)
            scal("SMUL", 2, qscale, r=4, skip=skip)
            vec("QUANT8", xdst, src, n, s=3, nfp=nfp, skip=skip, **kw)

        def ring_load(local, n, skip=0, **kw):
            E(isa.OP_DMA, mode=isa.DMA_LOAD, base=RING, local=local, n=n, skip=skip, **kw)

        def ring_mxu(rows, rwords, out, scale, rscale=7, fmt=isa.FMT_T2, hdr=0, xbase=X0 // 16, **kw):
            E(isa.OP_MXU, base=RING, rows=rows, rwords=rwords, fmt=fmt, hdr=hdr, scale=scale,
              rscale=rscale, xbase=xbase, out=out, **kw)

        def loop(kind, count, body, skip=0):
            start = len(P)
            E(kind, count=count, len=0, skip=skip)
            body()
            n = len(P) - start - 1
            P[start] = isa.encode(kind, count=count, len=n, skip=skip)

        def rmsnorm(src, dst, skip=0):
            """dst = src * rsqrt(mean(src^2)+eps) * w, w streamed in NC-word chunks."""
            vec("SUMSQ", 0, src, D, r=1, skip=skip)
            scal("SMUL", 1, 10, r=1, skip=skip)
            scal("SADD", 1, 11, r=1, skip=skip)
            scal("SRSQRT", 1, r=1, skip=skip)
            vec("MULS", dst, src, D, s=1, skip=skip)
            E(isa.OP_SETH, hs_scr=NC, hs_xb=0, hs_sd=0, kvshift=0, ls_sd=0, skip=skip)

            def body():
                ring_load(WN, NC, skip=skip)
                vec("MUL", dst, dst, NC, b=WN, dst_h=1, a_h=1, skip=skip)
            loop(isa.OP_LOOP, D // NC, body, skip=skip)

        for r, v in ((10, 1.0 / D), (11, 1e-5), (12, 127.0), (13, 1.0 / 127),
                     (14, 1.0 / (127 * math.sqrt(hd))), (15, 1.0 / I)):
            E(isa.OP_SETS, r=r, imm=f2u(v))
        E(isa.OP_DMA, mode=isa.DMA_LOAD, base=self.const_base, local=ONE, n=1)
        ring_load(X, D)                                               # embedding row (fp32)
        E(isa.OP_DMA, mode=isa.DMA_LOAD, base=self.rope_base, pstride=2 * hd, local=RC, n=2 * hd)

        def layer():
            ring_load(CONST, 8)
            rmsnorm(X, OUT)                                           # input_layernorm
            quant(OUT, D, X0)
            scal("SADD", 4, 0, r=8)                                   # s8 = activation scale of h
            E(isa.OP_SETH, hs_scr=hd, hs_xb=0, hs_sd=blk, kvshift=0, ls_sd=nh * blk)

            def head():
                kvb = self.kv_base
                for i, dst in ((0, QH), (1, KH), (2, VH)):
                    vec("SUM", 0, CONST + i, 1, r=7)
                    ring_mxu(hd, D // 16, dst, scale=8)
                for vb in (QH, KH):
                    vec("MUL", T1, vb, hd, b=RC)
                    vec("MUL", T2, RS, hd, b=vb, bswap=1)
                    vec("ADD", vb, T1, hd, b=T2)
                quant(KH, hd, XK)
                E(isa.OP_DMA, mode=isa.DMA_XROW, base=kvb + self.k_off, pstride=k_row, base_kv=1, sreg=4,
                  local=XK, n=hd)
                quant(VH, hd, XV)
                E(isa.OP_DMA, mode=isa.DMA_SCATTER, base=kvb + self.vt_off, base_kv=1, stride=S // 4,
                  local=XV, n=hd)
                E(isa.OP_DMA, mode=isa.DMA_SREG, base=kvb + self.vs_off, pstride=1, base_kv=1, sreg=4)
                quant(QH, hd, XQ, qscale=14)
                E(isa.OP_MXU, base=kvb + self.k_off, base_kv=1, rows=1, rfp=1, rwords=hd // 4,
                  fmt=isa.FMT_I8, hdr=1, scale=4, xbase=XQ // 16, out=ATT)
                vec("MAX", 0, ATT, 1, nfp=1, r=5)
                vec("EXPS", ATT, ATT, 1, nfp=1, s=5)
                vec("SUM", 0, ATT, 1, nfp=1, r=6)
                scal("SRECIP", 6, r=6)
                E(isa.OP_DMA, mode=isa.DMA_LOAD, base=kvb + self.vs_off, base_kv=1, local=VSB, n=1, nfp=1)
                vec("MUL", ATT, ATT, 1, b=VSB, nfp=1)
                vec("ABSMAX", 0, ATT, 1, nfp=1, r=2)
                scal("SRECIP", 2, r=3)
                scal("SMUL", 3, 12, r=3)
                scal("SMUL", 2, 13, r=4)
                scal("SMUL", 4, 6, r=4)
                vec("QUANT8", XP, ATT, 1, nfp=1, s=3)
                E(isa.OP_MXU, base=kvb + self.vt_off, base_kv=1, rows=hd, rwfp=1, rstride=S // 4,
                  fmt=isa.FMT_I8, hdr=0, scale=4, xbase=XP // 16, out=OUT, head_h=1)
            loop(isa.OP_LOOP, nh, head)
            rmsnorm(OUT, OUT)                                         # inner_attn_ln, in place
            quant(OUT, D, X0)
            vec("SUM", 0, CONST + 3, 1, r=7)
            ring_mxu(D, D // 16, OUT, scale=4)                        # o_proj (OUT is free once quantized)
            vec("ADD", X, X, D, b=OUT)                                # residual
            rmsnorm(X, OUT)                                           # post_attention_layernorm
            quant(OUT, D, X0)
            scal("SADD", 4, 0, r=8)
            # FFN pass 1 (OUT is free now: H1/H3/WC live inside it)
            E(isa.OP_SETH, hs_scr=1, hs_xb=0, hs_sd=C, kvshift=0, ls_sd=0)

            def chunk1():
                vec("SUM", 0, CONST + 4, 1, r=7)
                ring_mxu(C, D // 16, H1, scale=8)
                vec("SUM", 0, CONST + 5, 1, r=7)
                ring_mxu(C, D // 16, H3, scale=8)
                vec("SILUMUL", H1, H1, C, b=H3)
                vec("SUMSQ", 0, H1, C, r=5)
                ring_load(WC, C)
                vec("MUL", H1, H1, C, b=WC)
                vec("ABSMAX", 0, H1, C, r=6)
                vec("MULS", AMARR, ONE, 1, s=6, dst_h=1)
                vec("MULS", SSARR, ONE, 1, s=5, dst_h=1)
                E(isa.OP_DMA, mode=isa.DMA_STORE, base=self.spill, base_kv=1, local=H1, n=C)
            loop(isa.OP_LOOP, nch, chunk1)
            vec("MAX", 0, AMARR, nch, r=6)
            vec("SUM", 0, SSARR, nch, r=5)
            scal("SMUL", 5, 15, r=5)
            scal("SADD", 5, 11, r=5)
            scal("SRSQRT", 5, r=5)                                    # r = rsqrt(mean g^2 + eps)
            scal("SRECIP", 6, r=3)
            scal("SMUL", 3, 12, r=3)                                  # 127 / max|w*g|
            scal("SMUL", 6, 13, r=4)
            scal("SMUL", 4, 5, r=4)                                   # dequant: max|w*g| * r / 127
            vec("SUM", 0, CONST + 6, 1, r=7)

            # FFN pass 2: per chunk, quantize with the global scale, down_proj column chunk
            def chunk2():
                E(isa.OP_DMA, mode=isa.DMA_LOAD, base=self.spill, base_kv=1, local=H1, n=C)
                vec("QUANT8", X0, H1, C, s=3)
                ring_mxu(D, C // 16, OUT, scale=4)                    # down_proj column chunk
                vec("ADD", X, X, D, b=OUT)
            loop(isa.OP_LOOP, nch, chunk2)
        loop(isa.OP_LOOPL, nl, layer)
        # final norm + lm_head (only where a token is sampled); one argmax MXU per
        # classifier section, its first row id as the argmax offset (rstride)
        rmsnorm(X, OUT, skip=1)
        quant(OUT, D, X0, skip=1)
        for (fmt, r0, n), nw in zip(self.cls_parts, self.cls_nws):
            ring_mxu(n, nw, 0, scale=4, rscale=0, fmt=fmt, hdr=1, argmax=1, rstride=r0, skip=1)
        E(isa.OP_END)
        assert len(P) <= 1024, len(P)
        self.prog = P


    def _program_prefill(self, run_pos=0):
        """Prefill program: each run covers a batch of up to `kmax` positions.
        Every streamed weight chunk is applied to each position of the batch by
        rewinding the ring (LOOPK rw=1); per-position state lives in an SDRAM
        slot (X, normalised input h, attention output o, post-norm h2, FFN
        spill and per-chunk stats). The stream is the single-position stream
        with one embedding row per batch position.

        Host-KV mode: the program of a run whose batch starts at run_pos. Each
        head first copies its past K/V (positions < run_pos, streamed by the
        host) into the working block; every batch position's K and V go into
        the working block and into the position's slot (for the host)."""
        D, I, nl, nh, hd, S, C, nch = self.D, self.I, self.nl, self.nh, self.hd, self.S, self.C, self.nch
        NC = max(c for c in range(16, 513, 16) if D % c == 0)
        self.NC = NC
        SLOT = self.slot
        SX, SH, SO, SH2, SG = 0, D, 2 * D, 3 * D, 4 * D
        SAM, SSS = 4 * D + I, 4 * D + I + nch
        sl = self.slots
        sp = Alloc(8192)
        X, OUT = sp.take(D), sp.take(D)
        H1, H3, WC = OUT, OUT + C, OUT + 2 * C
        if 3 * C > D:
            H1, H3, WC = sp.take(C), sp.take(C), sp.take(C)
        QH, KH, VH, T1, T2 = (sp.take(hd) for _ in range(5))
        RC = sp.take(2 * hd)
        RS = RC + hd
        hk = self.host_kv
        MS = sp.take(16) if self.tree else None        # tree mode: this slot's attention mask
        if hk and 2 * S <= D:
            ATT, VSB = X, X + S        # X is dead during the head loop (reloaded from the slot after it)
        else:
            ATT, VSB = sp.take(S), sp.take(S)
        WN = sp.take(NC)
        CONST, ONE = sp.take(8), sp.take(1)
        AMARR, SSARR = sp.take(nch), sp.take(nch)
        if hk:
            # staging for copying the past K/V from the stream into the working
            # block: free SCRATCH if there is enough, else X (dead there too)
            free = 8192 - sp.top
            STGN = min(free, 4096) if free >= 1024 else D
            STG = sp.take(STGN) if free >= 1024 else X
        xa = Alloc(8192, align=16)
        X0 = xa.take(D)
        XQ, XK, XV, XP = xa.take(hd), xa.take(hd), xa.take(hd), xa.take(S)
        self.scratch_top, self.xbuf_top = sp.top, xa.top
        k_row = hd // 4 + 1
        if hk:
            # this run's working block: positions 0 .. wb_n(run_pos)-1
            WB = self.wb_base
            VSTR, vt, vs, blk = self.wb_layout(self.wb_n(run_pos))
            KB, VTB, VSA, KV1 = WB, WB + vt, WB + vs, 0
        else:
            # the KV cache: one block per (layer, head), selected with base_kv
            blk = self.blk
            VSTR = S // 4
            KB, VTB, VSA, KV1 = (self.kv_base + self.k_off, self.kv_base + self.vt_off,
                                 self.kv_base + self.vs_off, 1)

        P = []
        E = lambda op, **kw: P.append(isa.encode(op, **kw))  # noqa: E731
        Vv = isa.VOPS

        def vec(name, dst, a, n, b=0, s=0, t=0, r=0, nfp=0, ds=1, as_=1, bs=1, **kw):
            E(isa.OP_VOP, vop=Vv[name], dst=dst, a=a, b=b, n=n, s=s, t=t, r=r, nfp=nfp,
              ds=ds, **{"as": as_}, bs=bs, **kw)

        def scal(name, s, t=0, r=0, **kw):
            E(isa.OP_VOP, vop=Vv[name], s=s, t=t, r=r, n=1, **kw)

        def quant(src, n, xdst, qscale=13, nfp=0, skip=0, **kw):
            vec("ABSMAX", 0, src, n, r=2, nfp=nfp, skip=skip, **kw)
            scal("SRECIP", 2, r=3, skip=skip)
            scal("SMUL", 3, 12, r=3, skip=skip)
            scal("SMUL", 2, qscale, r=4, skip=skip)
            vec("QUANT8", xdst, src, n, s=3, nfp=nfp, skip=skip, **kw)

        def ring_load(local, n, skip=0, **kw):
            E(isa.OP_DMA, mode=isa.DMA_LOAD, base=RING, local=local, n=n, skip=skip, **kw)

        def ring_mxu(rows, rwords, out, scale, rscale=7, fmt=isa.FMT_T2, hdr=0, xbase=X0 // 16, **kw):
            E(isa.OP_MXU, base=RING, rows=rows, rwords=rwords, fmt=fmt, hdr=hdr, scale=scale,
              rscale=rscale, xbase=xbase, out=out, **kw)

        def slot_load(off, local, n, skip=0, **kw):
            E(isa.OP_DMA, mode=isa.DMA_LOAD, base=sl + off, base_k=1, local=local, n=n, skip=skip, **kw)

        def slot_store(off, local, n, skip=0, **kw):
            E(isa.OP_DMA, mode=isa.DMA_STORE, base=sl + off, base_k=1, local=local, n=n, skip=skip, **kw)

        def loop(kind, count, body, skip=0, rw=0, pred=0):
            start = len(P)
            E(kind, count=count, len=0, skip=skip, rw=rw, pred=pred)
            body()
            n = len(P) - start - 1
            P[start] = isa.encode(kind, count=count, len=n, skip=skip, rw=rw, pred=pred)

        def seth(**kw):
            f = dict(hs_scr=0, hs_xb=0, hs_sd=0, kvshift=0, ls_sd=0, ks_sd=SLOT)
            f.update(kw)
            E(isa.OP_SETH, **f)

        def rmsnorm(src, dst, skip=0):
            """dst = src * rsqrt(mean(src^2)+eps) * w, w streamed in NC-word chunks."""
            vec("SUMSQ", 0, src, D, r=1, skip=skip)
            scal("SMUL", 1, 10, r=1, skip=skip)
            scal("SADD", 1, 11, r=1, skip=skip)
            scal("SRSQRT", 1, r=1, skip=skip)
            vec("MULS", dst, src, D, s=1, skip=skip)
            seth(hs_scr=NC)

            def body():
                ring_load(WN, NC, skip=skip)
                vec("MUL", dst, dst, NC, b=WN, dst_h=1, a_h=1, skip=skip)
            loop(isa.OP_LOOP, D // NC, body, skip=skip)

        E(isa.OP_SETK, kmax=self.kmax)                                  # must be first
        for r, v in ((10, 1.0 / D), (11, 1e-5), (12, 127.0), (13, 1.0 / 127),
                     (14, 1.0 / (127 * math.sqrt(hd))), (15, 1.0 / I)):
            E(isa.OP_SETS, r=r, imm=f2u(v))
        E(isa.OP_DMA, mode=isa.DMA_LOAD, base=self.const_base, local=ONE, n=1)
        seth()

        def emb():
            ring_load(X, D)                                             # this position's embedding
            slot_store(SX, X, D)
        loop(isa.OP_LOOPK, 0, emb, rw=0)

        def layer():
            ring_load(CONST, 8)

            def innorm():
                slot_load(SX, X, D)
                rmsnorm(X, OUT)
                slot_store(SH, OUT, D)
            loop(isa.OP_LOOPK, 0, innorm, rw=1)
            if hk:      # base_kv addresses the (L, H) entry of a slot's KV store
                seth(hs_scr=hd, hs_sd=2 * k_row, ls_sd=nh * 2 * k_row)
            else:       # base_kv addresses the (L, H) block of the KV cache
                seth(hs_scr=hd, hs_sd=blk, ls_sd=nh * blk)

            def head():
                if hk and run_pos > 0:
                    # this (layer, head)'s past K/V, streamed by the host -> the working block
                    for off in range(0, blk, STGN):
                        n = min(STGN, blk - off)
                        ring_load(STG, n)
                        E(isa.OP_DMA, mode=isa.DMA_STORE, base=WB + off, local=STG, n=n)

                def pos_k():
                    slot_load(SH, OUT, D)
                    quant(OUT, D, X0)
                    scal("SADD", 4, 0, r=8)
                    if self.tree:   # the slot's RoPE row: its tree depth, from the tree table
                        E(isa.OP_DMA, mode=isa.DMA_LOAD, base=self.tt_base - run_pos * self.TW,
                          pstride=self.TW, local=RC, n=2 * hd)
                    else:
                        E(isa.OP_DMA, mode=isa.DMA_LOAD, base=self.rope_base, pstride=2 * hd, local=RC, n=2 * hd)
                    for i, dst in ((0, QH), (1, KH), (2, VH)):
                        vec("SUM", 0, CONST + i, 1, r=7)
                        ring_mxu(hd, D // 16, dst, scale=8)
                    for vb in (QH, KH):
                        vec("MUL", T1, vb, hd, b=RC)
                        vec("MUL", T2, RS, hd, b=vb, bswap=1)
                        vec("ADD", vb, T1, hd, b=T2)
                    quant(KH, hd, XK)
                    E(isa.OP_DMA, mode=isa.DMA_XROW, base=KB, pstride=k_row, base_kv=KV1, sreg=4,
                      local=XK, n=hd)
                    if hk:   # ... and into the slot's KV store, which the host reads back
                        E(isa.OP_DMA, mode=isa.DMA_XROW, base=sl + self.SKV, base_k=1, base_kv=1, sreg=4,
                          local=XK, n=hd)
                    quant(VH, hd, XV)
                    E(isa.OP_DMA, mode=isa.DMA_SCATTER, base=VTB, base_kv=KV1, stride=VSTR,
                      local=XV, n=hd)
                    E(isa.OP_DMA, mode=isa.DMA_SREG, base=VSA, pstride=1, base_kv=KV1, sreg=4)
                    if hk:
                        E(isa.OP_DMA, mode=isa.DMA_XROW, base=sl + self.SKV + k_row, base_k=1, base_kv=1,
                          sreg=4, local=XV, n=hd)
                    quant(QH, hd, XQ, qscale=14)
                    E(isa.OP_MXU, base=KB, base_kv=KV1, rows=1, rfp=1, rwords=hd // 4,
                      fmt=isa.FMT_I8, hdr=1, scale=4, xbase=XQ // 16, out=ATT)
                    if self.tree:   # mask the batch slots that are not this slot's ancestors
                        E(isa.OP_DMA, mode=isa.DMA_LOAD, base=self.tt_base + 2 * hd - run_pos * self.TW,
                          pstride=self.TW, local=MS, n=16)
                        vec("ADD", ATT + run_pos, ATT + run_pos, min(16, S - run_pos), b=MS)
                    vec("MAX", 0, ATT, 1, nfp=1, r=5)
                    vec("EXPS", ATT, ATT, 1, nfp=1, s=5)
                    vec("SUM", 0, ATT, 1, nfp=1, r=6)
                    scal("SRECIP", 6, r=6)
                    E(isa.OP_DMA, mode=isa.DMA_LOAD, base=VSA, base_kv=KV1, local=VSB, n=1, nfp=1)
                    vec("MUL", ATT, ATT, 1, b=VSB, nfp=1)
                    vec("ABSMAX", 0, ATT, 1, nfp=1, r=2)
                    scal("SRECIP", 2, r=3)
                    scal("SMUL", 3, 12, r=3)
                    scal("SMUL", 2, 13, r=4)
                    scal("SMUL", 4, 6, r=4)
                    vec("QUANT8", XP, ATT, 1, nfp=1, s=3)
                    E(isa.OP_MXU, base=VTB, base_kv=KV1, rows=hd, rwfp=1, rstride=VSTR,
                      fmt=isa.FMT_I8, hdr=0, scale=4, xbase=XP // 16, out=OUT, head_h=1)
                    # this head's slice of the position's attention output -> its slot
                    E(isa.OP_DMA, mode=isa.DMA_STORE, base=sl + SO, base_k=1, t_is_h=1, tstride=hd,
                      local=OUT, local_h=1, n=hd)
                loop(isa.OP_LOOPK, 0, pos_k, rw=1)
            loop(isa.OP_LOOP, nh, head)
            seth()

            def innernorm():
                slot_load(SO, OUT, D)
                rmsnorm(OUT, OUT)                                       # inner_attn_ln
                slot_store(SO, OUT, D)
            loop(isa.OP_LOOPK, 0, innernorm, rw=1)
            OC = self.OC

            def ochunk():
                def pos_k():
                    slot_load(SO, OUT, D)
                    quant(OUT, D, X0)
                    vec("SUM", 0, CONST + 3, 1, r=7)
                    ring_mxu(OC, D // 16, OUT, scale=4)                 # rows H*OC .. of o_proj
                    E(isa.OP_DMA, mode=isa.DMA_LOAD, base=sl + SX, base_k=1, t_is_h=1, tstride=OC, local=X, n=OC)
                    vec("ADD", X, X, OC, b=OUT)
                    E(isa.OP_DMA, mode=isa.DMA_STORE, base=sl + SX, base_k=1, t_is_h=1, tstride=OC, local=X, n=OC)
                loop(isa.OP_LOOPK, 0, pos_k, rw=1)
            loop(isa.OP_LOOP, D // OC, ochunk)

            def postnorm():
                slot_load(SX, X, D)
                rmsnorm(X, OUT)                                         # post_attention_layernorm
                slot_store(SH2, OUT, D)
            loop(isa.OP_LOOPK, 0, postnorm, rw=1)
            seth()

            def chunk1():
                def pos_k():
                    slot_load(SH2, OUT, D)
                    quant(OUT, D, X0)
                    scal("SADD", 4, 0, r=8)
                    vec("SUM", 0, CONST + 4, 1, r=7)
                    ring_mxu(C, D // 16, H1, scale=8)
                    vec("SUM", 0, CONST + 5, 1, r=7)
                    ring_mxu(C, D // 16, H3, scale=8)
                    vec("SILUMUL", H1, H1, C, b=H3)
                    vec("SUMSQ", 0, H1, C, r=5)
                    ring_load(WC, C)
                    vec("MUL", H1, H1, C, b=WC)
                    vec("ABSMAX", 0, H1, C, r=6)
                    E(isa.OP_DMA, mode=isa.DMA_SREG, base=sl + SAM, base_k=1, t_is_h=1, tstride=1, sreg=6)
                    E(isa.OP_DMA, mode=isa.DMA_SREG, base=sl + SSS, base_k=1, t_is_h=1, tstride=1, sreg=5)
                    E(isa.OP_DMA, mode=isa.DMA_STORE, base=sl + SG, base_k=1, t_is_h=1, tstride=C, local=H1, n=C)
                loop(isa.OP_LOOPK, 0, pos_k, rw=1)
            loop(isa.OP_LOOP, nch, chunk1)

            def chunk2():
                def pos_k():
                    slot_load(SAM, AMARR, nch)
                    slot_load(SSS, SSARR, nch)
                    vec("MAX", 0, AMARR, nch, r=6)
                    vec("SUM", 0, SSARR, nch, r=5)
                    scal("SMUL", 5, 15, r=5)
                    scal("SADD", 5, 11, r=5)
                    scal("SRSQRT", 5, r=5)
                    scal("SRECIP", 6, r=3)
                    scal("SMUL", 3, 12, r=3)
                    scal("SMUL", 6, 13, r=4)
                    scal("SMUL", 4, 5, r=4)
                    E(isa.OP_DMA, mode=isa.DMA_LOAD, base=sl + SG, base_k=1, t_is_h=1, tstride=C, local=H1, n=C)
                    vec("QUANT8", X0, H1, C, s=3)
                    vec("SUM", 0, CONST + 6, 1, r=7)
                    ring_mxu(D, C // 16, OUT, scale=4)
                    slot_load(SX, X, D)
                    vec("ADD", X, X, D, b=OUT)
                    slot_store(SX, X, D)
                loop(isa.OP_LOOPK, 0, pos_k, rw=1)
            loop(isa.OP_LOOP, nch, chunk2)
        loop(isa.OP_LOOPL, nl, layer)
        if self.LC is None:
            # final norm + lm_head for the batch's last position only (K = BATCH-1
            # outside loops); the lm_head streams once, no rewind needed
            slot_load(SX, X, D, skip=1)
            rmsnorm(X, OUT, skip=1)
            quant(OUT, D, X0, skip=1)
            for (fmt, r0, n), nw in zip(self.cls_parts, self.cls_nws):
                ring_mxu(n, nw, 0, scale=4, rscale=0, fmt=fmt, hdr=1, argmax=1, rstride=r0, skip=1)
        else:
            # final norm + lm_head for every position that predicts a token: the
            # batch's last prompt position, or (generation) the current token and
            # each draft. lm_head in ring-sized row chunks, argmax merged per
            # position by the controller.
            def fnorm():
                slot_load(SX, X, D, skip=1)
                rmsnorm(X, OUT, skip=1)
                slot_store(SH, OUT, D, skip=1)
            loop(isa.OP_LOOPK, 0, fnorm, rw=1, pred=1, skip=1)
            def lm_pos(rows, nw, fmt, off=0, head_h=0):
                def pk():
                    slot_load(SH, OUT, D, skip=1)
                    quant(OUT, D, X0, skip=1)
                    E(isa.OP_MXU, base=RING, rows=rows, rwords=nw, fmt=fmt, hdr=1, scale=4,
                      rscale=0, xbase=X0 // 16, out=0, argmax=1, head_h=head_h, rstride=off, skip=1)
                return pk
            nw_ref = self.cls_nws[-1]
            for (fmt, r0, n), nw in zip(self.cls_parts, self.cls_nws):
                # rows per chunk: the same ring words as an lm_chunk of the main section
                LC = max(1, self.LC * nw_ref // nw)
                nlc, rem = n // LC, n % LC
                if nlc:
                    seth(hs_scr=LC)
                    loop(isa.OP_LOOP, nlc, lambda: loop(isa.OP_LOOPK, 0, lm_pos(LC, nw, fmt, r0, 1),
                                                         rw=1, pred=1, skip=1), skip=1)
                if rem:
                    loop(isa.OP_LOOPK, 0, lm_pos(rem, nw, fmt, r0 + nlc * LC, 0), rw=1, pred=1, skip=1)
        E(isa.OP_END)
        assert len(P) <= 1024, len(P)
        return P


def machine(prog_obj, vpu):
    from tllm.iss.machine import Machine
    from tllm.compiler.common import image_to_array
    m = Machine(vpu)
    top = max(b + len(w) for b, w in prog_obj.img.items())
    arr = image_to_array(prog_obj.img, top)
    m.sdram[:len(arr)] = arr
    m.imem = prog_obj.prog
    m.feed = prog_obj.words
    return m
