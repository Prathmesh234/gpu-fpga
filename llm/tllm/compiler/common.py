"""Helpers shared by the compilers: weight-row quantization and packing in the
MXU's formats, an SDRAM/scratch allocator, and image flattening.

Weight rows as the MXU reads them (docs/architecture.md, MXU):

    [fp32 row scale][word 0][word 1]...[word nw-1]

one 32-bit header word with the row's scale followed by the packed weights:
    int8 (FMT_I8)  4 weights per word, byte k = weight k (two's complement)
    int4 (FMT_I4)  8 weights per word, nibble k = weight k (two's complement)
    ternary (T2)  16 weights per word, 2-bit code k: 0 -> 0, 1 -> +1, 3 -> -1
The MXU accumulates weight x int8 activation exactly in int32 and scales the
sum by row scale x activation scale (fp32).
"""
import numpy as np

from tllm import isa

# largest magnitude of a quantized weight; int4 also uses -8 (two's complement)
QMAX = {isa.FMT_I8: 127, isa.FMT_I4: 7}


def quant_rows(W, fmt):
    """Round-to-nearest per-row quantization: scale = absmax(row) / qmax.

    Returns (q int64 (rows, cols), scale float32 (rows,)). Rows that are all
    zero get scale 1.0 so the header is never 0/denormal.
    """
    W = np.asarray(W, dtype=np.float32)
    qmax = QMAX[fmt]
    amax = np.max(np.abs(W), axis=1)
    scale = (amax / qmax).astype(np.float32)
    scale[scale == 0] = np.float32(1.0)
    q = np.clip(np.rint(W / scale[:, None]), -qmax - (1 if fmt == isa.FMT_I4 else 0), qmax).astype(np.int64)
    return q, scale


def pack_rows(q, fmt, scales):
    """Integer rows -> flat uint32 words, each row = [fp32 scale header, words...].

    Returns (words, nw) where nw is the number of weight words per row (the
    header is not counted; the MXU's `rwords` field is nw and `hdr=1` says a
    header precedes each row).
    """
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
    else:  # ternary: 2-bit codes, -1 -> 3
        code = np.where(pad == 1, 1, np.where(pad == -1, 3, 0)).astype(np.uint32).reshape(rows, nw, 16)
        words = np.zeros((rows, nw), dtype=np.uint32)
        for k in range(16):
            words |= code[:, :, k] << np.uint32(2 * k)
    out = np.zeros((rows, nw + 1), dtype=np.uint32)
    out[:, 0] = np.asarray(scales, dtype=np.float32).view(np.uint32)
    out[:, 1:] = words
    return out.reshape(-1), nw


class Alloc:
    """Bump allocator for a fixed-size memory (SDRAM words or scratch words)."""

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


def image_to_array(img, top):
    """{base address: uint32 words} -> one dense uint32 array of length `top`."""
    a = np.zeros(top, dtype=np.uint32)
    for base, words in img.items():
        a[base:base + len(words)] = words
    return a
