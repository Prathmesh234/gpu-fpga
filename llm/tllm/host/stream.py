"""Board driver for streamed models (BitNet b1.58): the weights live in the
Mac's RAM and stream over the 12.9 Mbaud link into an SDRAM ring on the FPGA
every weight pass; the FPGA computes everything else (docs/streaming.md).

Wire format: ternary matrices base-3 packed (5 trits per byte, 1.6 bit/weight,
'T' mode 1), norms / scales / embeddings / classifier raw ('T' mode 0).
Flow control: the chip sends a credit every 4096 ring words it consumes; the
host never runs more than ring_size - margin words ahead.

  Packed / StreamPlan  one weight pass encoded once, replayed every pass
  lookup_drafts        prompt-lookup drafts (an n-gram match in the text so far)
  DraftModel           a small host model proposing drafts (it only guesses;
                       the FPGA's model decides every emitted token)
  Board                the USB side: upload, credits, tokens, run markers
Command line: scripts/run_streamed.py.
"""
import struct
import threading
import time

import numpy as np

from tllm.compiler.ternary import pack_base3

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
        n5 = (len(words) // 5) * 5 if kind == "t2" else 0
        step = (CMD_WORDS // 5) * 5
        for i in range(0, n5, step):                        # ternary, base-3 packed
            w = words[i:min(i + step, n5)]
            self.cmds.append((len(w), b"T\x01" + struct.pack("<I", len(w) // 5)[:3] + t2_to_base3(w)))
        for i in range(n5, len(words), CMD_WORDS):          # remainder / raw segments
            w = words[i:i + CMD_WORDS]
            self.cmds.append((len(w), b"T\x00" + struct.pack("<I", len(w))[:3] + w.tobytes()))
        self.nbytes = sum(len(c) for _, c in self.cmds)


class StreamPlan:
    """Pre-encodes the position-independent part of the stream (all layers +
    lm_head) once; per position only the embedding row is new."""
    def __init__(self, prog):
        self.prog = prog
        t0 = time.time()
        segs = prog.segments(0, [0], 1)                      # one position, with the lm_head tail
        self.emb_kind = segs[0][1]
        n_tail = 2                                           # final norm, lm_head
        self.body = [Packed(w, k) for w, k in segs[1:-n_tail]]
        self.tail = [Packed(w, k) for w, k in segs[-n_tail:]]
        self.body_bytes = sum(s.nbytes for s in self.body)
        self.tail_bytes = sum(s.nbytes for s in self.tail)
        print(f"stream encoded in {time.time() - t0:.0f}s: {self.body_bytes / 1e6:.1f} MB/token body + "
              f"{self.tail_bytes / 1e6:.1f} MB lm_head ({len(prog.prog)} instructions)")

    def segments(self, pos, toks, plen):
        """One run's stream: an embedding row per batch position, the layers,
        and the lm_head when the batch reaches the end of the prompt."""
        toks = [toks] if np.isscalar(toks) else list(toks)
        for t in toks:
            yield Packed(self.prog.embed[t].view(np.uint32), "raw")
        yield from self.body
        if pos + len(toks) >= plen:
            yield from self.tail


def lookup_drafts(seq, k, nmax=4):
    """Prompt-lookup drafting: find the latest earlier occurrence of the last
    n tokens (n = nmax..1) and propose the k tokens that followed it."""
    for n in range(min(nmax, len(seq) - 1), 0, -1):
        tail = seq[-n:]
        for i in range(len(seq) - n - 1, -1, -1):
            if seq[i:i + n] == tail:
                return seq[i + n:i + n + k]
    return []


def _link_bps():
    from tllm.host.usb import LINK_BAUD, line_rate
    return line_rate(LINK_BAUD) or LINK_BAUD


link_bps = _link_bps()


class DraftModel:
    """A small model on the host proposing drafts (it only guesses: the
    FPGA's model decides every token). Kept in sync with the accepted text;
    its KV cache is position-indexed, so a rejected draft is simply
    overwritten next time."""
    def __init__(self, which, max_len):
        from tllm.models import bitnet
        self.m = bitnet.Bitnet(which)
        self.cache = self.m.new_cache(max_len)
        self.seq = []

    def propose(self, seq, k):
        if k <= 0:
            return []
        p = 0
        while p < min(len(self.seq), len(seq)) and self.seq[p] == seq[p]:
            p += 1
        p = min(p, len(seq) - 1)                       # recompute at least the last token
        logits = self.m.forward(np.array([seq[p:]]), self.cache, p)[0, -1]
        self.seq = list(seq)
        out = []
        for _ in range(k):
            t = int(np.argmax(logits))
            out.append(t)
            logits = self.m.forward(np.array([[t]]), self.cache, len(self.seq))[0, 0]
            self.seq.append(t)
        return out


class Board:
    def __init__(self):
        from tllm.host.usb import UsbPort, LINK_BAUD, set_spec_mode
        self.p = UsbPort(LINK_BAUD)
        self.p.write(b"E")
        if self.p.read_exact(1, 1.0) != b"e":
            raise RuntimeError("board not responding; is the TLLM bitstream loaded?")
        set_spec_mode(self.p, False)      # callers that want drafts send 'V 1' themselves
        self.credit = 0           # ring words consumed (from credits)
        self.tokens = []
        self.runs_done = 0        # 0xFFFE markers seen (speculative mode)
        self.done = False
        self.lock = threading.Condition()

    def reader(self):
        buf = b""
        while not self.done:
            buf += self.p.read_available(20)
            while len(buf) >= 2:
                v = buf[0] | (buf[1] << 8)
                buf = buf[2:]
                with self.lock:
                    if v == 0xFFFF:
                        self.done = True
                    elif v == 0xFFFE:
                        self.runs_done += 1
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
