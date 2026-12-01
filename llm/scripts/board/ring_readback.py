"""Board test of the weight-ring write path: 'T' payloads into the SDRAM ring,
read back with 'R' and compared word for word.

  mode 0  raw 32-bit words                (host_if -> word FIFO -> SDRAM)
  mode 1  base-3 bytes, 5 trits per byte  (host_if -> tern_unpack -> FIFO -> SDRAM)

The streamed smoke tests only see this path through a whole model run; this
test isolates it, and on a mismatch prints which words and trits differ.

  .venv/bin/python scripts/board/ring_readback.py [--groups N] [--seed S]
"""
import argparse
import struct
import sys
import time

import numpy as np

import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # this repo's tllm, not an installed one

from tllm.host.resident import Board  # noqa: E402
from tllm.host.stream import t2_to_base3  # noqa: E402

RING_BASE = 0x100000          # word address, 256-aligned (the upper half of the SDRAM)
RING_LG = 12                  # 4096-word ring


def random_t2(rng, n):
    """n ternary words: 16 two-bit codes each, 00 = 0, 01 = +1, 11 = -1."""
    codes = rng.choice(np.array([0, 1, 3], dtype=np.uint32), size=(n, 16))
    return (codes << (2 * np.arange(16, dtype=np.uint32))).sum(axis=1).astype(np.uint32)


def setup_ring(b):
    b.p.write(b"Q" + struct.pack("<I", RING_BASE)[:3] + bytes([RING_LG]))
    r = b.p.read_exact(1, 1.0)
    if r != b"q":
        raise RuntimeError(f"Q: got {r!r}")


def check(name, want, got):
    bad = np.nonzero(want != got)[0]
    if len(bad) == 0:
        print(f"{name}: {len(want)} words MATCH")
        return True
    print(f"{name}: {len(bad)} of {len(want)} words differ")
    for i in bad[:8]:
        diff = [k for k in range(16) if (int(want[i]) >> 2 * k) & 3 != (int(got[i]) >> 2 * k) & 3]
        print(f"  word {i} (group {i // 5}, word {i % 5}): want {want[i]:08x} got {got[i]:08x}, trits {diff}")
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--groups", type=int, default=200, help="16-byte base-3 groups (5 words each)")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    b = Board()
    ok = True

    raw = rng.integers(0, 1 << 32, size=5 * a.groups, dtype=np.uint64).astype(np.uint32)
    setup_ring(b)
    b.p.write(b"T\x00" + struct.pack("<I", len(raw))[:3] + raw.tobytes())
    time.sleep(0.05)
    ok &= check("mode 0 (raw)", raw, b.read(RING_BASE, len(raw)))

    t2 = random_t2(rng, 5 * a.groups)
    setup_ring(b)
    b.p.write(b"T\x01" + struct.pack("<I", a.groups)[:3] + t2_to_base3(t2))
    time.sleep(0.05)
    ok &= check("mode 1 (base-3)", t2, b.read(RING_BASE, len(t2)))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
