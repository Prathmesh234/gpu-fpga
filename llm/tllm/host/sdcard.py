"""microSD card on the chip (docs/microsd.md): command frames, the card's
setup through the chip ('F' + 'X', 'J'), and the card image layout.

  frame(idx, arg)        a 48-bit SD command frame with its CRC7
  setup(port)            identify the card and switch it to 4 data lines
  read_blocks(port, ..)  card blocks into the ring ('F' + 'K'), then over USB
                         ('R'): checks, with nothing running
  CardImage(prog)        the constant segments of a weight pass, block-aligned,
                         behind a header block that names the model, so a card
                         can be checked before it is used
  check_card(port, img)  the card in the board holds exactly this image

Writing the image to a card happens on the Mac (scripts/card/write_card.py),
never by this module.
"""
import hashlib
import struct

import numpy as np

from tllm.compiler.ternary import pack_base3

BLOCK = 512
MAGIC = b"TLLMCARD"


def frame(idx, arg):
    """A 48-bit command frame: start 0, transmission 1, index, argument, CRC7, end 1."""
    head = (0b01 << 38) | ((idx & 0x3F) << 32) | (arg & 0xFFFFFFFF)
    crc = 0
    for i in range(39, -1, -1):
        fb = ((head >> i) & 1) ^ ((crc >> 6) & 1)
        crc = (crc << 1) & 0x7F
        if fb:
            crc ^= 0x09
    return (head << 8) | (crc << 1) | 1


def command(port, idx, arg, resp_bits=48, timeout=1.0):
    """Send one command through the chip ('F', then 'X'); the response's last 48 bits."""
    port.write(b"F" + frame(idx, arg).to_bytes(6, "little"))
    port.write(b"X" + bytes([resp_bits]))
    r = port.read_exact(6, timeout)
    if len(r) != 6:
        raise RuntimeError(f"CMD{idx}: no reply from the chip")
    return int.from_bytes(r, "little")


def setup(port, slow_div=68, fast_div=2, wide=True):
    """Identify the card and select it; 4 data lines if `wide`. Returns the RCA.
    slow_div: SD clock half-period in system clocks during identification
    (<= 400 kHz: 68 at 54 MHz, 90 at 72 MHz); fast_div afterwards."""
    port.write(b"J" + bytes([slow_div, 0]))
    if port.read_exact(1, 1.0) != b"j":
        raise RuntimeError("the chip has no card reader (built without SD = 1?)")
    command(port, 0, 0, 0)                                    # CMD0: idle
    r = command(port, 8, 0x1AA)                               # CMD8: 2.7-3.6 V, check pattern
    if (r >> 8) & 0xFFF != 0x1AA:
        raise RuntimeError(f"CMD8: no SD v2 card answered ({r:012x}); is a card in the slot?")
    for _ in range(200):                                      # ACMD41 until ready (~1 s)
        command(port, 55, 0)
        ocr = (command(port, 41, 0x40FF8000) >> 8) & 0xFFFFFFFF
        if ocr >> 31:
            break
    else:
        raise RuntimeError("ACMD41: the card never became ready")
    if not (ocr >> 30) & 1:
        raise RuntimeError("an SDSC card: block addressing needs SDHC/SDXC")
    command(port, 2, 0, 136)                                  # CMD2: CID
    rca = (command(port, 3, 0) >> 24) & 0xFFFF                # CMD3: relative address
    command(port, 7, rca << 16)                               # CMD7: select
    if wide:
        command(port, 55, rca << 16)
        command(port, 6, 2)                                   # ACMD6: 4 data lines
    port.write(b"J" + bytes([fast_div, 1 if wide else 0]))
    if port.read_exact(1, 1.0) != b"j":
        raise RuntimeError("J: no reply")
    return rca


def read_blocks(port, blk, nblocks, ring_base, ring_lg):
    """nblocks card blocks from blk, through the ring at ring_base (2^ring_lg
    words, >= 128 * nblocks): (bytes, CRC error?). Only while nothing runs:
    it reads the replies directly, and the next run's 'Q' resets the ring."""
    n = 128 * nblocks
    assert n <= 1 << ring_lg
    port.write(b"Q" + struct.pack("<I", ring_base)[:3] + bytes([ring_lg]))
    if port.read_exact(1, 1.0) != b"q":
        raise RuntimeError("Q: no reply")
    port.write(b"F" + frame(18, blk).to_bytes(6, "little") + b"K\x00" + struct.pack("<I", n)[:3])
    msg = port.read_exact(2, 5.0 + n / 1e5)
    if msg not in (b"\xfd\xff", b"\xfc\xff"):
        raise RuntimeError(f"K: no answer from the chip ({msg.hex()}); is a card set up?")
    port.write(b"R" + struct.pack("<I", ring_base)[:3] + struct.pack("<I", n)[:3])
    data = port.read_exact(4 * n, 5.0 + 4 * n / 40e3)
    if len(data) != 4 * n:
        raise RuntimeError(f"R: {len(data)} of {4 * n} bytes")
    return data, msg == b"\xfc\xff"


def parse_header(block):
    """A card image's header block -> dict (None if the card holds no image)."""
    if bytes(block[:len(MAGIC)]) != MAGIC:
        return None
    o = len(MAGIC)
    return dict(layout=bytes(block[o:o + 32]).hex(), payload=bytes(block[o + 32:o + 64]).hex(),
                blocks=struct.unpack("<I", bytes(block[o + 64:o + 68]))[0])


def check_card(port, img, ring_base, ring_lg):
    """Refuse a card that does not hold exactly this image (another model or
    layout, or none)."""
    block, crc_bad = read_blocks(port, 0, 1, ring_base, ring_lg)
    if crc_bad:
        raise RuntimeError("the card's header block failed its CRC (try 1 data line or a slower SD clock)")
    if not img.matches(block):
        h = parse_header(block)
        raise RuntimeError("the card holds no TLLM image" if h is None else
                           f"the card holds another image (layout {h['layout'][:16]}, payload {h['payload'][:16]}); "
                           f"write it with scripts/card/write_card.py and the same options as this run")


def payloads(words, kind):
    """A stream segment as the (mode, n, bytes) of the commands that carry it:
    base-3 for the ternary part, raw words for the rest (as 'T' does)."""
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


class CardImage:
    """The constant segments of a BitnetProgram's weight pass, each from a
    512-byte block, behind one header block: MAGIC, the SHA-256 of the layout
    (which segment part is where, recomputed by the host from the same program)
    and of the payload, and the block count. `where[(section, i, part)] =
    (block, mode, n)` maps the stream to the card; large segments are split so
    no 'K' asks for more than max_words ring words."""

    def __init__(self, prog, max_words=1 << 14):
        self.where, chunks = {}, []
        blk = 1                                               # block 0: the header
        for s, items in ((0, prog.stream_body()), (1, prog.stream_tail())):
            for i, (w, kind) in enumerate(items):
                if kind == "kv":
                    continue                                  # long-context K/V: per run, over USB
                w = np.asarray(w, dtype=np.uint32)
                part, step = 0, (max_words // 5) * 5
                for a in range(0, len(w), step):
                    for mode, n, data in payloads(w[a:a + step], kind):
                        self.where[(s, i, part)] = (blk, mode, n)
                        chunks.append(data + bytes(-len(data) % BLOCK))
                        blk += (len(data) + BLOCK - 1) // BLOCK
                        part += 1
        self.payload = b"".join(chunks)
        self.blocks = blk
        self.layout_hash = hashlib.sha256(repr(sorted(self.where.items())).encode()).digest()
        self.payload_hash = hashlib.sha256(self.payload).digest()
        head = MAGIC + self.layout_hash + self.payload_hash + struct.pack("<I", self.blocks)
        self.header = head + bytes(BLOCK - len(head))

    def matches(self, header_block):
        """Whether a card's block 0 says it holds exactly this image."""
        return bytes(header_block[:len(self.header)]) == self.header

    def bytes(self):
        return self.header + self.payload
