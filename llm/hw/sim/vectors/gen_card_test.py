"""Weights from the microSD card, full chip (docs/microsd.md): the tiny
BitNet-shaped model with every run's constant segments - the layers and the
classifier - read from a card image by the chip ('F' a CMD18 frame, then 'K'),
and only the embedding rows over the link ('T'), exactly as a host would run a
card. Before that the host sets the card up through 'J' and 'X' (identification
at a slow clock, then 4 data lines). Writes, for hw/sim/tb/tb_ring.sv built with
-DSD_CARD: card.hex (the card image), and the conversation, where
  fffffb n   waits until n reply bytes have arrived (an 'X' was answered: the
             host sends nothing while the chip talks to the card),
  fffffc n   waits until n card segments are in the ring (0xFFFD messages).
  .venv/bin/python hw/sim/vectors/gen_card_test.py [ngen]
"""
import os
import struct
import sys

import numpy as np

from tllm import paths
from tllm.compiler.bitnet import BitnetProgram, machine
from tllm.compiler.common import image_to_array, pack_rows, quant_rows
from tllm.compiler.ternary import pack_base3
from tllm.iss.vpu import VpuRef
from tllm.testing import tiny_model

RCA = 0xB368                     # the card model's relative address


def frame(idx, arg):
    """A 48-bit SD command frame with its CRC7, as an integer."""
    head = (0b01 << 38) | (idx << 32) | arg
    crc = 0
    for i in range(39, -1, -1):
        fb = ((head >> i) & 1) ^ ((crc >> 6) & 1)
        crc = (crc << 1) & 0x7F
        if fb:
            crc ^= 0x09
    return (head << 8) | (crc << 1) | 1


def payloads(words, kind):
    """A stream segment as the (mode, n, bytes) of the commands that carry it -
    base-3 for the ternary part, raw for the rest - like tllm.testing.stream_commands."""
    words = np.asarray(words, dtype=np.uint32)
    out = []
    n5 = (len(words) // 5) * 5 if kind == "t2" else 0
    if n5:
        w = words[:n5]
        codes = ((w[:, None] >> (2 * np.arange(16, dtype=np.uint32))) & 3).reshape(-1)
        out.append((1, n5 // 5, pack_base3(np.where(codes == 1, 1, np.where(codes == 3, -1, 0)))))
    if n5 < len(words):
        out.append((0, len(words) - n5, words[n5:].tobytes()))
    return out


def main():
    ngen = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    ring_lg, kmax = 13, 1
    model = tiny_model()
    prog = BitnetProgram(model, max_seq=16, chunk=64, kmax=kmax)
    rng = np.random.default_rng(99)
    q, sc = quant_rows(rng.normal(0, 1, size=(model.cfg.vocab_size, model.cfg.hidden)).astype(np.float32), prog.cls_fmt)
    prog.cls_words, _ = pack_rows(q, prog.cls_fmt, sc)
    prog.ring_size = 1 << ring_lg
    prompt = [1, 7, 20, 5, 9]
    toks = machine(prog, VpuRef()).run(prompt, ngen)
    seq = prompt + toks

    # ---- the card image: every constant segment's payload, each from a 512-byte block
    card, where = bytearray(), {}
    for key, items in (("body", prog.stream_body()), ("tail", prog.stream_tail())):
        for i, (w, kind) in enumerate(items):
            for j, (mode, n, data) in enumerate(payloads(w, kind)):
                where[(key, i, j)] = (len(card) // 512, mode, n)
                card += data + bytes(-len(data) % 512)

    out = os.path.join(paths.BUILD, "ring_t")
    os.makedirs(out, exist_ok=True)
    top = max(b + len(w) for b, w in prog.img.items())
    open(f"{out}/sdram.hex", "w").write("\n".join(f"{v:08x}" for v in image_to_array(prog.img, top)) + "\n")
    for lane in range(4):
        open(f"{out}/imem{lane}.hex", "w").write(
            "\n".join(f"{(p >> (32 * lane)) & 0xFFFFFFFF:08x}" for p in prog.prog) + "\n")
    open(f"{out}/card.hex", "w").write("\n".join(f"{b:02x}" for b in card) + "\n")

    # ---- the conversation
    recs = []

    def raw(b):
        recs.append(("raw", b))

    nreply = 0

    def x(idx, arg, rlen):
        nonlocal nreply
        raw(b"F" + frame(idx, arg).to_bytes(6, "little"))
        raw(b"X" + bytes([rlen]))
        nreply += 6
        recs.append(("rwait", nreply))              # the 6-byte response arrives before anything else is sent
    raw(b"J" + bytes([8, 0]))                         # slow clock, one data line
    nreply += 1
    x(0, 0, 0)
    x(8, 0x1AA, 48)
    for _ in range(3):                                # the model is ready at the third ACMD41
        x(55, 0, 48)
        x(41, 0x40FF8000, 48)
    x(2, 0, 136)
    x(3, 0, 48)
    x(7, RCA << 16, 48)
    x(55, RCA << 16, 48)
    x(6, 2, 48)                                       # ACMD6: 4 data lines
    raw(b"J" + bytes([2, 1]))                         # fast clock, 4 lines
    raw_bytes = nreply + 1                            # replies so far: 'j', 13 responses, 'j'
    assert raw_bytes == 1 + 13 * 6 + 1
    raw(b"Q" + struct.pack("<I", prog.ring_base)[:3] + bytes([ring_lg]))
    raw(b"G" + struct.pack("<HH", len(prompt), ngen) + struct.pack(f"<{len(prompt)}H", *prompt))
    nk = 0
    p, plen = 0, len(prompt)
    while p < plen + ngen - 1:
        batch = min(kmax, plen - p) if p < plen else 1
        for t in seq[p:p + batch]:                    # embedding rows: per run, over the link
            w = prog.embed[t].view(np.uint32)
            recs.append(("T", b"T\x00" + struct.pack("<I", len(w))[:3] + w.tobytes()))
        parts = [("body", i) for i in range(len(prog.stream_body()))]
        if p + batch >= plen:
            parts += [("tail", i) for i in range(len(prog.stream_tail()))]
        for key, i in parts:
            j = 0
            while (key, i, j) in where:
                blk, mode, n = where[(key, i, j)]
                raw(b"F" + frame(18, blk).to_bytes(6, "little"))
                recs.append(("K", b"K" + bytes([mode]) + struct.pack("<I", n)[:3]))
                nk += 1
                recs.append(("kwait", nk))
                j += 1
        p += batch
    with open(f"{out}/stream.hex", "w") as f:
        for kind, r in recs:
            if kind in ("kwait", "rwait"):
                f.write(f"{'fffffc' if kind == 'kwait' else 'fffffb'} {r:06x}\n\n")
                continue
            nwords = (int.from_bytes(r[2:5], "little") * (5 if r[1] == 1 else 1)) if kind in ("T", "K") else 0
            f.write(f"{nwords:06x} {len(r):06x}\n" + " ".join(f"{x:02x}" for x in r) + "\n")
    open(f"{out}/expect.hex", "w").write(f"{ngen:04x}\n" + "".join(f"{t:04x}\n" for t in toks))
    print(f"prompt {prompt} -> {toks}; card image {len(card)} bytes ({len(card) // 512} blocks), "
          f"{nk} card segments, {len(recs)} records; RAWB {raw_bytes + 1}")


if __name__ == "__main__":
    main()
