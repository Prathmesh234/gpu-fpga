#!/usr/bin/env python3
"""Host runtime for the TLLM bitstream (rtl/tllm_top.sv).

    llm/.venv/bin/python llm/host/tllm.py <model.bin> <tokenizer.bin> "<prompt>" [ngen]
        [--fmt i4] [--cls i4] [--seq N] [--noload] [--check]

Compiles the model (ref/compile_llama.py), uploads the SDRAM image over the
12.9 Mbaud link in checksummed chunks, loads the program, runs generation on the
FPGA and prints tokens as they arrive, with timing. --check also runs the
system reference and compares token streams.
"""
import os
import struct
import sys
import time

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "..", "ref"))
sys.path.insert(0, os.path.join(here, "..", "models"))
from ftdi_usb import UsbPort, LINK_BAUD  # noqa: E402
import isa  # noqa: E402
from compile_llama import load_llama2c, compile_model, image_to_array  # noqa: E402

CHUNK = 1 << 15          # words per W command (128 KB)


class Board:
    def __init__(self, baud=None):
        self.p = UsbPort(baud or LINK_BAUD)
        self.p.write(b"E")
        r = self.p.read_exact(1, 1.0)
        if r != b"e":
            raise RuntimeError(f"board not responding (got {r!r}); is the TLLM bitstream loaded?")

    def checksum(self, addr, n):
        self.p.write(b"C" + struct.pack("<I", addr)[:3] + struct.pack("<I", n)[:3])
        r = self.p.read_exact(8, 5.0)
        if len(r) != 8:
            raise RuntimeError("checksum: no reply")
        return struct.unpack("<II", r)

    def write(self, addr, words):
        words = np.asarray(words, dtype=np.uint32)
        self.p.write(b"W" + struct.pack("<I", addr)[:3] + struct.pack("<I", len(words))[:3] + words.tobytes())

    def upload(self, image, verbose=True):
        t0 = time.time()
        n = len(image)
        for a in range(0, n, CHUNK):
            w = image[a:a + CHUNK]
            exp = (int(np.sum(w, dtype=np.uint64)) & 0xFFFFFFFF, int(np.bitwise_xor.reduce(w)) if len(w) else 0)
            for attempt in range(4):
                self.write(a, w)
                got = self.checksum(a, len(w))
                if got == exp:
                    break
                print(f"  chunk @{a}: checksum mismatch {got} != {exp}, retry {attempt + 1}")
            else:
                raise RuntimeError(f"upload failed at word {a}")
            if verbose:
                done = min(a + CHUNK, n)
                el = time.time() - t0
                print(f"\r  uploaded {done * 4 / 1e6:6.2f} / {n * 4 / 1e6:.2f} MB  "
                      f"({done * 4 / el / 1e3:.0f} KB/s)", end="", flush=True)
        if verbose:
            print()

    def load_program(self, prog):
        data = b"".join(isa.to_bytes(p) for p in prog)
        self.p.write(b"I" + struct.pack("<H", len(prog)) + data)
        time.sleep(0.05)

    def generate(self, prompt, ngen, on_token=None, timeout=600):
        self.p.write(b"G" + struct.pack("<HH", len(prompt), ngen) + struct.pack(f"<{len(prompt)}H", *prompt))
        out = []
        times = []
        t0 = time.time()
        buf = b""
        while time.time() - t0 < timeout:
            buf += self.p.read_exact(2, 0.05) if len(buf) < 2 else b""
            while len(buf) >= 2:
                tok = struct.unpack("<H", buf[:2])[0]
                buf = buf[2:]
                if tok == 0xFFFF:
                    return out, times, time.time() - t0
                out.append(tok)
                times.append(time.time() - t0)
                if on_token:
                    on_token(tok)
        raise TimeoutError(f"generation timed out after {len(out)} tokens")

    def stats(self, mhz=54):
        self.p.write(b"S")
        r = self.p.read_exact(16, 2.0)
        tot, vpu, mxu, dma = struct.unpack("<4I", r)
        return dict(total_ms=tot / mhz / 1e3, vpu_ms=vpu / mhz / 1e3, mxu_ms=mxu / mhz / 1e3, dma_ms=dma / mhz / 1e3)


def main():
    a = sys.argv[1:]
    model, tokp, prompt = a[0], a[1], a[2]
    ngen = int(a[3]) if len(a) > 3 and not a[3].startswith("--") else 64
    fmt = isa.FMT_I4 if "--fmt" in a and a[a.index("--fmt") + 1] == "i4" else isa.FMT_I8
    cls_fmt = isa.FMT_I4 if "--cls" in a and a[a.index("--cls") + 1] == "i4" else isa.FMT_I8
    seq = int(a[a.index("--seq") + 1]) if "--seq" in a else None
    import llama2c
    cfg, w = load_llama2c(model)
    keep = None
    if "--vocab" in a:
        # keep the K most frequent TinyStories tokens (models/vocab_prune.py counts)
        K = int(a[a.index("--vocab") + 1])
        import glob
        cpath = sorted(glob.glob(os.path.join(here, "..", "models", "cache", "**", "vocab_counts_*.npy"),
                                 recursive=True))[0]
        counts = np.load(cpath)
        keep = [int(i) for i in np.argsort(-counts, kind="stable")[:K]]
        for must in (0, 1, 2):
            if must not in keep:
                keep[-1 - must] = must
        keep = sorted(set(keep))
    full_vocab = cfg["vocab"]
    img, prog, meta = compile_model(cfg, w, fmt, cls_fmt, seq, keep=keep)
    image = image_to_array(img, meta["kv_base"])        # weights only; KV region is written by the chip
    tok = llama2c.Tokenizer(tokp, full_vocab)
    ptoks_full = tok.encode(prompt, bos=True)
    if keep is not None:
        index = {t: i for i, t in enumerate(keep)}
        missing = [t for t in ptoks_full if t not in index]
        assert not missing, f"prompt tokens outside the kept vocabulary: {missing}"
        ptoks = [index[t] for t in ptoks_full]
        to_full = lambda i: keep[i]  # noqa: E731
    else:
        ptoks = ptoks_full
        to_full = lambda i: i  # noqa: E731
    assert len(ptoks) + ngen <= meta["max_seq"], "prompt + ngen exceeds the compiled context"
    b = Board()
    print(f"model {os.path.basename(model)}: {meta['n_instr']} instructions, image {len(image) * 4 / 1e6:.2f} MB, "
          f"{meta['bytes_per_token_weights'] / 1e6:.2f} MB weights/token")
    if "--noload" not in a:
        b.upload(image)
    b.load_program(prog)
    prev = ptoks[-1]

    def text(x):
        return x.decode("utf-8", "replace") if isinstance(x, (bytes, bytearray)) else x
    prev = ptoks_full[-1]
    sys.stdout.write(text(tok.decode(ptoks_full)))

    def show(t):
        nonlocal prev
        if t != 0xFFFF:
            sys.stdout.write(text(tok.decode_piece(prev, to_full(t))))
            sys.stdout.flush()
            prev = to_full(t)

    out, times, dt = b.generate(ptoks, ngen, on_token=show)
    print()
    st = b.stats()
    first = times[0] if times else 0
    rate = (len(out) - 1) / (times[-1] - times[0]) if len(out) > 1 else 0
    print(f"{len(out)} tokens in {dt:.2f}s: first token {first * 1e3:.0f} ms (prompt {len(ptoks)}), "
          f"steady {rate:.1f} tok/s | on-chip: {st}")
    if "--check" in a:
        from tllm_ref import Machine
        from run_ref import get_vpu
        m = Machine(get_vpu("ref" if "--vpu-ref" in a else "np"))
        arr = image_to_array(img, meta["top"])
        m.sdram[:len(arr)] = arr
        m.imem = prog
        ref = m.run(ptoks, ngen)
        same = sum(1 for x, y in zip(out, ref) if x == y)
        print(f"reference agreement: {same}/{len(ref)} (first mismatch at "
              f"{next((i for i, (x, y) in enumerate(zip(out, ref)) if x != y), None)})")


if __name__ == "__main__":
    main()
