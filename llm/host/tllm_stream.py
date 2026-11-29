#!/usr/bin/env python3
"""Host runtime for streamed models (BitNet b1.58): the weights live in this
Mac's RAM and stream over the 12.9 Mbaud link into the FPGA's SDRAM ring every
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
    from ftdi_usb import LINK_BAUD, line_rate
    return line_rate(LINK_BAUD) or LINK_BAUD


link_bps = _link_bps()


class DraftModel:
    """A small model on the host proposing drafts (it only guesses: the
    FPGA's model decides every token). Kept in sync with the accepted text;
    its KV cache is position-indexed, so a rejected draft is simply
    overwritten next time."""
    def __init__(self, which, max_len):
        import bitnet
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
        from ftdi_usb import UsbPort, LINK_BAUD
        self.p = UsbPort(LINK_BAUD)
        self.p.write(b"E")
        if self.p.read_exact(1, 1.0) != b"e":
            raise RuntimeError("board not responding; is the TLLM bitstream loaded?")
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


def main():
    a = sys.argv[1:]
    which = a[0] if a else "large"
    prompt = a[1] if len(a) > 1 else "The capital of France is"
    ngen = int(a[2]) if len(a) > 2 and not a[2].startswith("--") else 8
    seq = int(a[a.index("--seq") + 1]) if "--seq" in a else 64
    kmax = int(a[a.index("--kmax") + 1]) if "--kmax" in a else 1
    chunk = int(a[a.index("--chunk") + 1]) if "--chunk" in a else 512
    spec = "--spec" in a or "--draft" in a  # speculative verification
    draft_name = a[a.index("--draft") + 1] if "--draft" in a else None   # host draft model (else prompt lookup)
    lm_chunk = int(a[a.index("--lmchunk") + 1]) if "--lmchunk" in a else (512 if spec else None)
    ochunk = int(a[a.index("--ochunk") + 1]) if "--ochunk" in a else None
    cls_quant = a[a.index("--cls") + 1] if "--cls" in a else "absmax"     # classifier: absmax | mse | gptq-mse
    cls_split = int(a[a.index("--cls-split") + 1]) if "--cls-split" in a else 0   # int8 rows for ids < N
    import bitnet
    model = bitnet.Bitnet(which)
    sp = bitnet.sp_tokenizer()
    ptoks = [bitnet.BOS] + sp.encode(prompt)
    prog = BitnetProgram(model, max_seq=seq, kmax=kmax, chunk=chunk, o_chunk=ochunk, lm_chunk=lm_chunk,
                         cls_quant=cls_quant, cls_split=cls_split)
    drafter = DraftModel(draft_name, seq + kmax) if draft_name else None
    plan = StreamPlan(prog)
    print(f"layout: ring {prog.ring_size} words @ {prog.ring_base}, kv @ {prog.kv_base}, slots {prog.slots} x{kmax}, "
          f"scratch {prog.scratch_top}, xbuf {prog.xbuf_top}; wire bytes/token: "
          f"{(plan.body_bytes + plan.tail_bytes) / 1e6:.1f} MB -> {(plan.body_bytes + plan.tail_bytes) / (link_bps / 10):.0f} s at {link_bps / 10e3:.0f} KB/s")
    if "--dry" in a:
        return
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
    if spec:
        b.p.write(b"V\x01")
        assert b.p.read_exact(1, 1.0) == b"v"
    th = threading.Thread(target=b.reader, daemon=True)
    th.start()
    b.p.write(b"G" + struct.pack("<HH", len(ptoks), ngen) + struct.pack(f"<{len(ptoks)}H", *ptoks))
    sent = 0
    t0 = time.time()
    seq_toks = list(ptoks)
    sys.stdout.write(sp.decode(ptoks[1:]))
    sys.stdout.flush()
    pos, plen = 0, len(ptoks)
    runs = 0
    emit_runs = 0          # runs sent that emit tokens (the one finishing the prompt, then every generation run)
    while len(seq_toks) - plen < ngen:
        drafts = []
        if pos < plen:                                         # same rules as the chip
            left = plen - pos
            if spec and left <= kmax:
                # the run that ends the prompt also carries drafts after the prompt
                k = min(kmax - left, max(0, seq - plen))
                drafts = drafter.propose(seq_toks, k) if drafter else lookup_drafts(seq_toks, k)
                b.p.write(b"D" + bytes([len(drafts)]) + struct.pack(f"<{len(drafts)}H", *drafts))
                run_toks = seq_toks[pos:plen] + drafts
            else:
                run_toks = seq_toks[pos:pos + min(kmax, left)]
            batch = len(run_toks)
        else:
            # the previous run's tokens decide this run's position and drafts
            with b.lock:
                if spec:   # every token-emitting run ends with a 0xFFFE marker
                    while b.runs_done < emit_runs and not b.done:
                        b.lock.wait(0.5)
                else:      # one token per run
                    while len(b.tokens) < len(seq_toks) - plen + 1 and not b.done:
                        b.lock.wait(0.5)
                new = b.tokens[len(seq_toks) - plen:]
            if not new:
                break
            seq_toks += new
            sys.stdout.write(sp.decode(seq_toks[1:])[len(sp.decode(seq_toks[1:-len(new)])):])
            sys.stdout.flush()
            if len(seq_toks) - plen >= ngen:
                break
            pos = len(seq_toks) - 1                            # the newest token is this run's current token
            if spec:
                k = min(kmax - 1, max(0, seq - len(seq_toks)))
                drafts = drafter.propose(seq_toks, k) if drafter else lookup_drafts(seq_toks, k)
                b.p.write(b"D" + bytes([len(drafts)]) + struct.pack(f"<{len(drafts)}H", *drafts))
            batch = 1 + len(drafts)
            run_toks = [seq_toks[pos]] + drafts
        if pos >= plen or pos + batch >= plen:
            emit_runs += 1
        for seg in plan.segments(pos, run_toks, plen):
            for n, cmd in seg.cmds:
                with b.lock:
                    while sent + n > b.credit + prog.ring_size - margin:
                        b.lock.wait(0.5)
                b.p.write(cmd)
                sent += n
        runs += 1
        el = time.time() - t0
        print(f"\n[run {runs}: pos {pos}..{pos + batch - 1}{' drafts ' + str(drafts) if drafts else ''}: "
              f"{sent * 4 / 1e6:.1f} MB of ring words sent, {el:.0f}s elapsed]", file=sys.stderr)
        if pos < plen:
            pos += batch
    with b.lock:
        while not b.done:
            b.lock.wait(1.0)
    print()
    print("text:", repr(sp.decode(ptoks[1:] + b.tokens)))
    print(f"{len(b.tokens)} tokens {b.tokens} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
