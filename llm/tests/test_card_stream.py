"""The microSD path's host side (docs/microsd.md): every constant segment read
from the card image ('F' + 'K', tllm.host.stream.CardSeg) must put exactly the
ring words into the ring that the USB stream ('T', Packed) puts there. The
chip's side - the same commands against a card model - is make sim-card."""
import struct

import numpy as np

from tllm.compiler.bitnet import BitnetProgram
from tllm.compiler.ternary import t2_words
from tllm.host.sdcard import BLOCK, CardImage, check_card, parse_header
from tllm.host.stream import CardCmd, CardSeg, Packed, StreamPlan
from tllm.testing import tiny_model


def base3_words(data):
    """Inverse of pack_base3 + t2_words: 16-byte groups -> T2 words."""
    d = np.frombuffer(data, np.uint8).astype(np.int64)
    digits = (d[:, None] // np.array([1, 3, 9, 27, 81])) % 3
    trits = np.where(digits == 1, 1, np.where(digits == 2, -1, 0)).reshape(-1)
    return t2_words(trits)


def words_of(cmd, image):
    """The ring words one command delivers."""
    if isinstance(cmd, CardCmd):
        assert cmd[:1] == b"F" and cmd[7:8] == b"K"
        f = int.from_bytes(cmd[1:7], "little")
        assert (f >> 40) & 0x3F == 18                        # CMD18 at the segment's block
        blk = (f >> 8) & 0xFFFFFFFF
        mode, n = cmd[8], int.from_bytes(cmd[9:12], "little")
        raw = image[blk * BLOCK: blk * BLOCK + (16 * n if mode == 1 else 4 * n)]
    else:
        assert cmd[:1] == b"T"
        mode, n = cmd[1], int.from_bytes(cmd[2:5], "little")
        raw = cmd[5:]
    return base3_words(raw) if mode == 1 else np.frombuffer(raw, np.uint32)


def program(**kw):
    prog = BitnetProgram(tiny_model(), max_seq=32, chunk=64, kmax=4, o_chunk=32, lm_chunk=20, **kw)
    prog.cls_words = np.arange(64 * 20, dtype=np.uint32)     # any classifier words
    return prog


def test_card_segments_carry_the_same_words():
    for kw in ({}, {"host_kv": True}):
        prog = program(**kw)
        img = CardImage(prog, max_words=1000)                # small parts: several per segment
        image = img.bytes()
        usb, card = StreamPlan(prog), StreamPlan(prog, card=img)
        nparts = 0
        for su, sc in zip(usb.body + usb.tail, card.body + card.tail):
            if not isinstance(su, Packed):
                assert su == sc                              # a host-KV placeholder stays one
                continue
            assert isinstance(sc, CardSeg) and sc.nbytes == 0 and sc.nwords == su.nwords
            wu = np.concatenate([words_of(c, image) for _, c in su.cmds])
            wc = np.concatenate([words_of(c, image) for _, c in sc.cmds])
            assert np.array_equal(wu, wc)
            assert sum(n for n, _ in sc.cmds) == len(wc)     # the credits count what the ring gets
            nparts += len(sc.cmds)
        assert nparts > len([s for s in usb.body if isinstance(s, Packed)])   # split segments too


def test_the_header_names_the_image():
    prog = program()
    img = CardImage(prog)
    h = parse_header(img.header)
    assert h["layout"] == img.layout_hash.hex() and h["blocks"] == img.blocks
    assert img.matches(img.bytes()[:BLOCK])
    other = CardImage(program(host_kv=True))                 # another layout: refused
    assert not other.matches(img.header)
    assert parse_header(bytes(BLOCK)) is None


class FakePort:
    """'Q', 'F' + 'K', 'R' against a card image held in memory."""
    def __init__(self, image):
        self.image, self.out, self.ring = image, b"", (0, 0)

    def write(self, b):
        if b[:1] == b"Q":
            self.out += b"q"
        elif b[:1] == b"F":
            blk = (int.from_bytes(b[1:7], "little") >> 8) & 0xFFFFFFFF
            n = int.from_bytes(b[9:12], "little")
            self.data = self.image[blk * BLOCK: blk * BLOCK + 4 * n]
            self.out += struct.pack("<H", 0xFFFD)
        elif b[:1] == b"R":
            self.out += self.data

    def read_exact(self, n, timeout):
        r, self.out = self.out[:n], self.out[n:]
        return r


def test_check_card_refuses_another_image():
    prog = program()
    img = CardImage(prog)
    check_card(FakePort(img.bytes()), img, prog.ring_base, prog.ring_log2)
    other = CardImage(program(host_kv=True))
    try:
        check_card(FakePort(other.bytes()), img, prog.ring_base, prog.ring_log2)
    except RuntimeError as e:
        assert "another image" in str(e)
    else:
        raise AssertionError("a card with another image was accepted")
