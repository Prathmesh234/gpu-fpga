"""TLLM controller ISA: exact 128-bit instruction encodings.

Single source of truth for the assembler (compiler), the Python system
reference (tllm/iss/machine.py) and the RTL decoder (hw/rtl/control/ctrl.sv). Bit positions are
given as (msb, lsb) inclusive. Every instruction: [127:120] opcode,
[119] SKIP_PROMPT (skip while POS + 1 < PLEN).

Scalar registers s0..s15 (s0 always reads 0). Special values the controller
keeps: POS, TOK, PLEN, NGEN, SAMP (last argmax index).
"""

OP_NOP, OP_VOP, OP_MXU, OP_DMA, OP_SETS, OP_END, OP_SETH, OP_LOOP, OP_LOOPL = 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08
OP_LOOPK, OP_SETK = 0x09, 0x0A

# MXU / DMA base == RING: read the next words of the host weight stream (SDRAM ring)
RING = 0x1FFFFF

COMMON = {"op": (127, 120), "skip": (119, 119)}

# ---- VOP: one VPU command -------------------------------------------------
VOP_FIELDS = {
    "vop": (118, 113),
    "dst": (112, 99),     # scratch word address, or XBUF byte address for QUANT8
    "a": (98, 86),
    "b": (85, 73),
    "n": (72, 59),        # element count; with nfp: n = POS + n (n as offset)
    "nfp": (58, 58),
    "ds": (57, 56),
    "as": (55, 54),
    "bs": (53, 52),
    "bswap": (51, 51),
    "s": (50, 47),        # sreg index for scalar s
    "t": (46, 43),        # sreg index for scalar t
    "r": (42, 39),        # sreg index receiving the scalar result (0 = discard)
    "dst_h": (38, 38),    # dst += H*hs_scr (or H*hs_xb for QUANT8)
    "a_h": (37, 37),      # a += H*hs_scr
    "b_h": (36, 36),      # b += H*hs_scr
}
VOPS = {
    "ADD": 0, "SUB": 1, "MUL": 2, "MULS": 3, "ADDS": 4, "EXPS": 5, "SILUMUL": 6, "MULADD": 7,
    "SUM": 16, "SUMSQ": 17, "MAX": 18, "ABSMAX": 19,
    "QUANT8": 24,
    "SRSQRT": 32, "SRECIP": 33, "SMUL": 34, "SADD": 35,
}

# ---- MXU: one matvec over an SDRAM-resident matrix ------------------------
MXU_FIELDS = {
    "base": (118, 98),    # SDRAM word address of row 0 (plus POS*pstride)
    "pstride": (97, 82),  # words added per POS
    "rows": (81, 66),     # with rfp: rows = POS + rows (rows as offset, usually 1)
    "rfp": (65, 65),
    "rwords": (64, 55),   # weight words per row (excluding header); with rwfp:
    "rwfp": (54, 54),     #   rwords = (POS + 4) >> 2 and columns >= POS+1 are masked
    "rstride": (53, 38),  # words between row starts (0 = contiguous: rwords + hdr)
    "fmt": (37, 36),      # 0 I8, 1 I4, 2 T2
    "hdr": (35, 35),      # row starts with an fp32 scale word
    "scale": (34, 31),    # sreg: x scale (and row scale when hdr = 0... see below)
    "rscale": (30, 27),   # sreg: row scale when hdr = 0 (0 -> 1.0)
    "xbase": (26, 17),    # XBUF 128-bit word address of column 0
    "out": (16, 4),       # scratch word address of row 0's result
    "argmax": (3, 3),     # 1: no store, SAMP = argmax_r y[r] (first max wins)
    "accum": (2, 2),      # 1: scratch[out + r] = fadd(scratch[out + r], y[r])
    "base_kv": (1, 1),    # base += (H >> kvshift) * hs_sd
    "head_h": (0, 0),     # out += H*hs_scr, xbase += H*hs_xb/16
}
FMT_I8, FMT_I4, FMT_T2 = 0, 1, 2
WEIGHTS_PER_WORD = {FMT_I8: 4, FMT_I4: 8, FMT_T2: 16}

# ---- DMA -------------------------------------------------------------------
DMA_FIELDS = {
    "mode": (118, 115),
    "base": (114, 94),    # SDRAM word address (+ POS*pstride + TOK*tstride)
    "pstride": (93, 78),
    "tstride": (77, 62),
    "local": (61, 48),    # scratch word address or XBUF byte address
    "n": (47, 34),        # count (words, elements or bytes per mode); with nfp: n = POS + n
    "nfp": (33, 33),
    "stride": (32, 17),   # SCATTER: SDRAM word stride between consecutive bytes
    "fmt": (16, 15),      # DEQ: I8 / I4
    "sreg": (14, 11),     # XROW header scale / SREG source
    "base_kv": (10, 10),  # base += (H >> kvshift) * hs_sd + L * ls_sd
    "local_h": (9, 9),    # local += H*hs_xb (XROW/SCATTER) or H*hs_scr (LOAD/STORE/DEQ)
    "base_k": (8, 8),     # base += K * ks_sd          (prefill: the position's slot)
    "t_is_h": (7, 7),     # tstride multiplies H instead of TOK
}
DMA_LOAD, DMA_STORE, DMA_DEQ, DMA_XROW, DMA_SCATTER, DMA_SREG = 0, 1, 2, 3, 4, 5
# LOAD    : scratch[local + i] = sdram[addr + i], i < n (words)
# STORE   : sdram[addr + i] = scratch[local + i], i < n (words)
# DEQ     : row at addr = [fp32 scale][packed fmt weights]; scratch[local + i] =
#           fmul(itof(w[i]), scale), i < n (elements)
# XROW    : sdram[addr] = s[sreg]; sdram[addr + 1 + k] = XBUF bytes local+4k..+3, 4k < n
# SCATTER : for i < n: byte lane (POS & 3) of sdram[addr + i*stride + (POS >> 2)]
#           = XBUF byte local + i
# SREG    : sdram[addr] = s[sreg]

# ---- SETS ------------------------------------------------------------------
SETS_FIELDS = {"r": (118, 115), "imm": (31, 0)}

# ---- SETH: strides for head-loop (H) relative addressing --------------------
SETH_FIELDS = {"hs_scr": (118, 106), "hs_xb": (105, 93), "hs_sd": (92, 72), "kvshift": (71, 69),
               "ls_sd": (68, 48), "ks_sd": (47, 27)}
# base_kv offset = (H >> kvshift) * hs_sd + L * ls_sd + K * ks_sd

# ---- LOOP: run the next `len` instructions `count` times, H = 0..count-1 ----
# LOOPL: the same with the outer register L; a LOOP may sit inside a LOOPL body.
# H and L read 0 outside their loops.
# LOOPK: the position loop of a prefill batch, K = 0..BATCH-1 (count is
#   ignored: the batch size is decided per run, see SETK). Every iteration
#   rewinds the weight ring to where the loop started, so each position of the
#   batch reads the same streamed weights; ring credits are held back until
#   the loop exits. POS-relative fields use POS + K; inside the loop TOK is
#   the token of position POS + K. Outside a LOOPK, K = BATCH - 1 (the last
#   position of the batch). May nest inside LOOP and LOOPL.
# LOOPK pred=1: K starts at max(0, PLEN-1-POS) - inside the prompt only the
#   batch's last position predicts anything; during generation every position
#   (the current token and the drafts) does.
# MXU argmax: inside a LOOPK the result is merged into position K's best
#   (strictly greater key wins, so the first maximum in row order is kept);
#   with head_h the row index is offset by H*hs_scr (lm_head in row chunks);
#   a ring-mode argmax also adds `rstride` (unused for ring reads) to the index.
# Speculative verification (host command 'V 1'): every token-emitting run -
#   each generation run and the run that ends the prompt - covers the current
#   token plus the host's drafts ('D' command; BATCH = 1 + ndrafts, or the
#   prompt's remaining tokens + ndrafts). END accepts the longest prefix of
#   drafts that equal the chip's own argmax at the previous position, emits
#   those drafts and the argmax after them, sends 0xFFFE, and continues at
#   the newest token. The output equals plain greedy decoding.
# SETK kmax: the largest prefill batch the program supports (default 1).
#   Each run starts with BATCH = min(KMAX, PLEN - POS) while inside the prompt,
#   else 1; END advances POS by BATCH. SKIP_PROMPT skips while
#   POS + BATCH < PLEN (no lm_head unless the batch holds the last prompt token).
LOOP_FIELDS = {"count": (118, 103), "len": (102, 93), "rw": (92, 92),    # rw: LOOPK rewinds the ring
               "pred": (91, 91)}  # pred: LOOPK starts at the first position whose next token is needed
SETK_FIELDS = {"kmax": (118, 103)}


def _put(word, field, value):
    msb, lsb = field
    width = msb - lsb + 1
    if value < 0:
        value &= (1 << width) - 1
    if value >> width:
        raise ValueError(f"value {value} does not fit {width} bits")
    return word | (value << lsb)


def _get(word, field):
    msb, lsb = field
    return (word >> lsb) & ((1 << (msb - lsb + 1)) - 1)


FIELDS_BY_OP = {OP_VOP: VOP_FIELDS, OP_MXU: MXU_FIELDS, OP_DMA: DMA_FIELDS,
                OP_SETS: SETS_FIELDS, OP_END: {}, OP_NOP: {}, OP_SETH: SETH_FIELDS,
                OP_LOOP: LOOP_FIELDS, OP_LOOPL: LOOP_FIELDS, OP_LOOPK: LOOP_FIELDS,
                OP_SETK: SETK_FIELDS}


def encode(op, skip=0, **kw):
    fields = FIELDS_BY_OP[op]
    w = _put(0, COMMON["op"], op)
    w = _put(w, COMMON["skip"], skip)
    for k, v in kw.items():
        if k not in fields:
            raise KeyError(f"unknown field {k} for op {op}")
        w = _put(w, fields[k], int(v))
    return w


def decode(w):
    op = _get(w, COMMON["op"])
    d = {"op": op, "skip": _get(w, COMMON["skip"])}
    for k, f in FIELDS_BY_OP.get(op, {}).items():
        d[k] = _get(w, f)
    return d


def to_bytes(w):
    """16 bytes, little endian (byte 0 = bits 7:0), as the host streams them."""
    return w.to_bytes(16, "little")


def sv_localparams():
    """Emit SystemVerilog localparams for the field positions (hw/rtl/include/isa_fields.svh)."""
    out = ["// generated by llm/tllm/isa.py - do not edit"]
    for name, fields in (("C", COMMON), ("V", VOP_FIELDS), ("M", MXU_FIELDS),
                         ("D", DMA_FIELDS), ("S", SETS_FIELDS), ("H", SETH_FIELDS),
                         ("L", LOOP_FIELDS), ("K", SETK_FIELDS)):
        for k, (msb, lsb) in fields.items():
            out.append(f"`define {name}_{k.upper()} {msb}:{lsb}")
    return "\n".join(out) + "\n"


def markdown():
    """Field tables for docs/isa.md (kept in sync by regenerating)."""
    names = {OP_VOP: "VOP", OP_MXU: "MXU", OP_DMA: "DMA", OP_SETS: "SETS", OP_SETH: "SETH",
             OP_LOOP: "LOOP / LOOPL / LOOPK", OP_SETK: "SETK"}
    out = ["| field | bits |", "|-------|------|"]
    out += [f"| {k} | {m}:{l} |" for k, (m, l) in COMMON.items()]
    for op, name in names.items():
        out += ["", f"**{name}** (opcode 0x{op:02X})", "", "| field | bits |", "|-------|------|"]
        out += [f"| `{k}` | {m}:{l} |" for k, (m, l) in FIELDS_BY_OP[op].items()]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    import sys
    if "--markdown" in sys.argv:
        print(markdown())
    else:
        from tllm import paths
        p = paths.INCLUDE / "isa_fields.svh"
        p.write_text(sv_localparams())
        print("wrote", p)
