"""Reference for the MXU integer path and SDRAM matrix packing.

pack_matrix(W_q, fmt, row_scales=None) -> list of 32-bit words (row-major,
rows padded to whole words, optional fp32 header per row).
mxu_acc(words, ...) -> int32 accumulators per row, exactly as the RTL.
"""
import numpy as np
import struct

WPW = {0: 4, 1: 8, 2: 16}


def f2u(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def pack_row(wrow, fmt):
    n = WPW[fmt]
    nw = (len(wrow) + n - 1) // n
    pad = np.zeros(nw * n, dtype=np.int64)
    pad[:len(wrow)] = wrow
    words = []
    for w in range(nw):
        v = 0
        for k in range(n):
            q = int(pad[w * n + k])
            if fmt == 0:
                v |= (q & 0xFF) << (8 * k)
            elif fmt == 1:
                v |= (q & 0xF) << (4 * k)
            else:
                code = {0: 0, 1: 1, -1: 3}[q]
                v |= code << (2 * k)
        words.append(v)
    return words


def pack_matrix(W, fmt, row_scales=None):
    out = []
    for r in range(W.shape[0]):
        if row_scales is not None:
            out.append(f2u(row_scales[r]))
        out += pack_row(W[r], fmt)
    return out


def row_words(ncols, fmt):
    return (ncols + WPW[fmt] - 1) // WPW[fmt]


def unpack_word(v, fmt):
    n = WPW[fmt]
    out = []
    for k in range(n):
        if fmt == 0:
            q = (v >> (8 * k)) & 0xFF
            q = q - 256 if q & 0x80 else q
        elif fmt == 1:
            q = (v >> (4 * k)) & 0xF
            q = q - 16 if q & 0x8 else q
        else:
            c = (v >> (2 * k)) & 3
            q = 1 if c == 1 else (-1 if c == 3 else 0)
        out.append(q)
    return out


def mxu_acc(mem, base, rows, rwords, rstride, fmt, hdr, xbuf, xbase, ncols=0):
    """mem: dict/array of words; xbuf: int8 array (bytes, 16 per XBUF word).
    Returns (accs, row_scales_or_None)."""
    rowlen = rwords + hdr
    stride = rstride if rstride else rowlen
    n = WPW[fmt]
    accs, scales = [], []
    for r in range(rows):
        a0 = base + r * stride
        if hdr:
            scales.append(int(mem[a0]))
        acc = 0
        for w in range(rwords):
            ws = unpack_word(int(mem[a0 + hdr + w]), fmt)
            for k in range(n):
                col = w * n + k
                xv = int(xbuf[xbase * 16 + col]) if (xbase * 16 + col) < len(xbuf) else 0
                if ncols and col >= ncols:
                    xv = 0
                acc += xv * ws[k]
        acc = ((acc + 2**31) % 2**32) - 2**31
        accs.append(acc)
    return accs, (scales if hdr else None)
