#!/usr/bin/env python3
"""Host runtime for streamed models (BitNet b1.58): the weights live in this
Mac's RAM and stream over the 8 Mbaud link into the FPGA's SDRAM ring every
token; the FPGA computes everything else.

    llm/.venv/bin/python llm/host/tllm_stream.py large "The capital of France is" 8 [--seq 64]

Ternary matrices go base-3 packed (1.6 bit/weight, 'T' mode 1), norms /
scales / embeddings / lm_head raw ('T' mode 0). Flow control: the chip sends
a credit every 4096 ring words it consumes; we never run more than
ring_size - margin words ahead.
"""
import os
import struct
import sys
import threading
import time

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "..", "ref"))
sys.path.insert(0, os.path.join(here, "..", "models"))
sys.path.insert(0, os.path.join(here, "..", "sim"))
import isa  # noqa: E402
from compile_bitnet import BitnetProgram  # noqa: E402
from compile_llama import image_to_array  # noqa: E402
from tern_pack import pack_base3  # noqa: E402

CMD_WORDS = 1 << 14          # words per 'T' command


def t2_to_base3(words):
    w = np.asarray(words, dtype=np.uint32)
    codes = ((w[:, None] >> (2 * np.arange(16, dtype=np.uint32))) & 3).reshape(-1)
    trits = np.where(codes == 1, 1, np.where(codes == 3, -1, 0))
    return pack_base3(trits)


class Packed:
    """One stream segment, pre-encoded as 'T' commands."""
    def __init__(self, words, kind):
        words = np.asarray(words, dtype=np.uint32)
        self.nwords = len(words)
        self.cmds = []
        if kind == "t2" and len(words) % 5 == 0:
            step = (CMD_WORDS // 5) * 5
            for i in range(0, len(words), step):
                w = words[i:i + step]
                self.cmds.append((len(w), b"T\x01" + struct.pack("<I", len(w))[:3] + t2_to_base3(w)))
        else:
            for i in range(0, len(words), CMD_WORDS):
                w = words[i:i + CMD_WORDS]
                self.cmds.append((len(w), b"T\x00" + struct.pack("<I", len(w))[:3] + w.tobytes()))
        self.nbytes = sum(len(c) for _, c in self.cmds)


class StreamPlan:
    def __init__(self, prog):
        self.prog = prog
        t0 = time.time()
        C, D = prog.C, prog.D
        nw = C * (D // 16)
        self.layers = []
        for e in prog.layers:
            segs = [Packed(e["const"], "raw"), Packed(e["input"], "raw"), Packed(e["qkv"], "t2"),
                    Packed(e["inner"], "raw"), Packed(e["o"], "t2"), Packed(e["post"], "raw")]
            for c in range(prog.nch):
                base = c * (2 * nw + C)
                segs += [Packed(e["ffn"][base:base + 2 * nw], "t2"),
                         Packed(e["ffn"][base + 2 * nw:base + 2 * nw + C], "raw")]
            segs.append(Packed(e["down"], "t2"))
            self.layers.append(segs)
        self.tail = [Packed(prog.final_norm, "raw"), Packed(prog.cls_words, "raw")]
        self.body_bytes = sum(s.nbytes for L in self.layers for s in L)
        self.tail_bytes = sum(s.nbytes for s in self.tail)
        print(f"stream encoded in {time.time() - t0:.0f}s: {self.body_bytes / 1e6:.1f} MB/token body + "
              f"{self.tail_bytes / 1e6:.1f} MB lm_head ({len(prog.prog)} instructions)")

    def segments(self, pos, tok, plen):
        yield Packed(self.prog.embed[tok].view(np.uint32), "raw")
        for L in self.layers:
            yield from L
        if pos + 1 >= plen:
            yield from self.tail


class Board:
    def __init__(self):
        from ftdi_usb import UsbPort
        self.p = UsbPort(8_000_000)
        self.p.write(b"E")
        if self.p.read_exact(1, 1.0) != b"e":
            raise RuntimeError("board not responding; is the TLLM bitstream loaded?")
        self.credit = 0           # ring words consumed (from credits)
        self.tokens = []
        self.done = False
        self.lock = threading.Condition()

    def reader(self):
        buf = b""
        while not self.done:
            buf += self.p._read_some(20)
            while len(buf) >= 2:
                v = buf[0] | (buf[1] << 8)
                buf = buf[2:]
                with self.lock:
                    if v == 0xFFFF:
                        self.done = True
                    elif v & 0x8000:
                        k = v & 0x3FFF
                        # credits are k mod 2^14 in units of 4096 words
                        base = self.credit // 4096
                        k_full = base - (base % 16384) + k
                        if k_full < base:
                            k_full += 16384
                        self.credit = k_full * 4096
                    else:
                        self.tokens.append(v)
                    self.lock.notify_all()


def main():
    a = sys.argv[1:]
    which = a[0] if a else "large"
    prompt = a[1] if len(a) > 1 else "The capital of France is"
    ngen = int(a[2]) if len(a) > 2 and not a[2].startswith("--") else 8
    seq = int(a[a.index("--seq") + 1]) if "--seq" in a else 64
    import bitnet
    model = bitnet.Bitnet(which)
    sp = bitnet.sp_tokenizer()
    ptoks = [bitnet.BOS] + sp.encode(prompt)
    prog = BitnetProgram(model, max_seq=seq)
    plan = StreamPlan(prog)
    b = Board()
    # resident image: constants, RoPE (KV is written by the chip)
    top = max(base + len(w) for base, w in prog.img.items())
    image = image_to_array(prog.img, top)
    from tllm import Board as RBoard
    rb = RBoard.__new__(RBoard)
    rb.p = b.p
    rb.upload(image)
    rb.load_program(prog.prog)
    b.p.write(b"Q" + struct.pack("<I", prog.ring_base)[:3] + bytes([prog.ring_log2]))
    assert b.p.read_exact(1, 1.0) == b"q"
    margin = 8192
    th = threading.Thread(target=b.reader, daemon=True)
    th.start()
    b.p.write(b"G" + struct.pack("<HH", len(ptoks), ngen) + struct.pack(f"<{len(ptoks)}H", *ptoks))
    sent = 0
    t0 = time.time()
    seq_toks = list(ptoks)
    sys.stdout.write(sp.decode(ptoks[1:]))
    sys.stdout.flush()
    for pos in range(len(ptoks) + ngen - 1):
        if pos >= len(ptoks):
            # the token for this position is the one the chip just sampled
            with b.lock:
                while len(b.tokens) < pos - len(ptoks) + 1:
                    b.lock.wait()
                tok = b.tokens[pos - len(ptoks)]
            seq_toks.append(tok)
            sys.stdout.write(sp.decode(seq_toks[1:])[len(sp.decode(seq_toks[1:-1])):])
            sys.stdout.flush()
        tok = seq_toks[pos]
        for seg in plan.segments(pos, tok, len(ptoks)):
            for n, cmd in seg.cmds:
                with b.lock:
                    while sent + n > b.credit + prog.ring_size - margin:
                        b.lock.wait(0.5)
                b.p.write(cmd)
                sent += n
        el = time.time() - t0
        print(f"\n[pos {pos}: {sent * 4 / 1e6:.1f} MB of ring words sent, {el:.0f}s elapsed]", file=sys.stderr)
    with b.lock:
        while not b.done:
            b.lock.wait(1.0)
    print()
    print(f"{len(b.tokens)} tokens in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
