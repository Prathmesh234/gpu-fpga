"""Base-3 packing of ternary weights for the host->FPGA stream (hw/rtl/compute/tern_unpack.sv).
5 trits per byte (d0 + 3d1 + 9d2 + 27d3 + 81d4; digit 0->0, 1->+1, 2->-1);
80 trits = 16 bytes = 5 T2 words."""
import numpy as np

def pack_base3(trits):
    t = np.asarray(trits, dtype=np.int64)
    assert len(t) % 80 == 0, "pad to a multiple of 80 trits (5 T2 words)"
    d = np.where(t == 1, 1, np.where(t == -1, 2, 0)).reshape(-1, 5)
    return (d * np.array([1, 3, 9, 27, 81])).sum(axis=1).astype(np.uint8).tobytes()

def t2_words(trits):
    t = np.asarray(trits, dtype=np.int64)
    code = np.where(t == 1, 1, np.where(t == -1, 3, 0)).astype(np.uint32).reshape(-1, 16)
    w = np.zeros(len(code), dtype=np.uint32)
    for k in range(16):
        w |= code[:, k] << np.uint32(2 * k)
    return w
