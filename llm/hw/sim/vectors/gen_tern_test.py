"""Test vectors for hw/sim/tb/tb_tern.sv (the base-3 ternary unpacker).

Random ternary weights are packed the way the host sends them (5 trits per
byte, tllm.compiler.ternary.pack_base3) and the expected unpacker output is
the MXU's 2-bit code words (16 weights per word, t2_words). 80 trits = 16
bytes = 5 words, so NB (the byte count, a multiple of 16) must be passed to
the testbench as -DNB=<bytes>.
    .venv/bin/python hw/sim/vectors/gen_tern_test.py [n_bytes]      (default 4096)
"""
import os
import sys

import numpy as np

from tllm import paths
from tllm.compiler.ternary import pack_base3, t2_words


def main():
    nb = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
    assert nb % 16 == 0 and nb <= 4096, "a multiple of 16 bytes, at most the testbench's 4096"
    rng = np.random.default_rng(7)
    # every byte value that can occur: draw trits uniformly, plus a run of all
    # -1 (byte 242, the largest) and all 0 at the start
    trits = rng.integers(-1, 2, size=nb * 5)
    trits[:80], trits[80:160] = -1, 0
    data = np.frombuffer(pack_base3(trits), dtype=np.uint8)
    words = t2_words(trits)
    out = os.path.join(paths.BUILD, "tern_t")
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, "bytes.hex"), "w").write("\n".join(f"{b:02x}" for b in data) + "\n")
    open(os.path.join(out, "words.hex"), "w").write("\n".join(f"{w:08x}" for w in words) + "\n")
    print(f"{nb} bytes -> {len(words)} words in {out} (simulate with -DNB={nb})")


if __name__ == "__main__":
    main()
