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
  Board                the USB side: upload, credits, tokens, run markers, reads
  run_hostkv           long-context mode: the K/V of every position on the host
                       (docs/long_context.md)
Command line: scripts/run_streamed.py.
"""
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor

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


class CardCmd(bytes):
    """'F' (a CMD18 frame at a segment's first block) + 'K': the chip reads the
    segment from the microSD card into the ring and answers 0xFFFD (0xFFFC: a
    CRC error). host_if takes no other command meanwhile, so Board.send holds
    the link until that answer (docs/microsd.md)."""


class CardSeg:
    """A constant stream segment read from the card instead of sent over USB."""
    def __init__(self, parts):
        from tllm.host.sdcard import frame
        self.cmds = [(n * 5 if mode == 1 else n,
                      CardCmd(b"F" + frame(18, blk).to_bytes(6, "little") + b"K" + bytes([mode]) + struct.pack("<I", n)[:3]))
                     for blk, mode, n in parts]
        self.nwords = sum(w for w, _ in self.cmds)
        self.nbytes = 0                                       # nothing over the link


class StreamPlan:
    """Pre-encodes the position-independent part of the stream (all layers +
    lm_head) once; per run only the embedding rows (and, in host-KV mode, the
    past K/V blocks) are new. card (tllm.host.sdcard.CardImage, written to the
    board's card): those parts are read from the card ('F' + 'K') instead."""
    def __init__(self, prog, card=None):
        self.prog = prog
        t0 = time.time()

        def seg(section, i, w, kind):
            if card is None:
                return Packed(w, kind)
            parts, j = [], 0
            while (section, i, j) in card.where:
                parts.append(card.where[(section, i, j)])
                j += 1
            assert parts, f"segment {section}/{i} is not on the card image"
            return CardSeg(parts)
        # host-KV mode: an (L, H) placeholder where that head's past K/V block goes
        self.body = [w if k == "kv" else seg(0, i, w, k) for i, (w, k) in enumerate(prog.stream_body())]
        self.tail = [seg(1, i, w, k) for i, (w, k) in enumerate(prog.stream_tail())]
        self.body_bytes = sum(s.nbytes for s in self.body if isinstance(s, (Packed, CardSeg)))
        self.tail_bytes = sum(s.nbytes for s in self.tail)
        print(f"stream encoded in {time.time() - t0:.0f}s: {self.body_bytes / 1e6:.1f} MB/token body + "
              f"{self.tail_bytes / 1e6:.1f} MB lm_head ({len(prog.prog)} instructions)")

    def segments(self, pos, toks, plen, kv=None):
        """One run's stream: an embedding row per batch position, the layers,
        and the lm_head when the batch reaches the end of the prompt. kv
        (tllm.host.kvstore.KVStore): host-KV mode's past K/V blocks."""
        toks = [toks] if np.isscalar(toks) else list(toks)
        for t in toks:
            yield Packed(self.prog.embed[t].view(np.uint32), "raw")
        for s in self.body:
            if isinstance(s, Packed):
                yield s
            elif pos > 0:
                yield Packed(kv.block(*s, pos), "raw")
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


def with_lookup(propose):
    """A drafting policy: the draft model's proposal, unless prompt lookup
    (the continuation of an earlier occurrence of the last tokens) agrees with
    it on the first token and offers at least two - then the lookup's, which
    on repetitive text is often long and right. Replayed against the 3B's real
    outputs at kmax 12: 9 passes instead of 10 for a 60-token factual answer,
    10 as before for a 25-token story; lookup alone is worse on both
    (docs/ablations/draft_models.md)."""
    def policy(seq, k):
        d = list(propose(seq, k))
        look = lookup_drafts(seq, k)
        return look if (len(look) > 1 and d and look[0] == d[0]) else d
    return policy


def _link_bps():
    from tllm.host.usb import LINK_BAUD, line_rate
    return line_rate(LINK_BAUD) or LINK_BAUD


link_bps = _link_bps()


class DraftModel:
    """A small model on the host proposing drafts (it only guesses: the
    FPGA's model decides every token). Kept in sync with the accepted text;
    its KV cache is position-indexed, so a rejected draft is simply
    overwritten next time.

    fast: keep the ternary weights as float32 instead of int8, so no matmul
    converts them first - the same drafts 2-4x sooner (BitNet-xl: ~0.25-0.5 s
    instead of 1.0 s per token) for ~3.6 GB more RAM. Off by default: next to
    the 3B's compiled stream it needs 12.5 GB at its peak, and on a 16 GB Mac
    the swapping costs far more than drafting does."""
    def __init__(self, which, max_len, fast=False):
        from tllm.models import bitnet
        self.m = bitnet.Bitnet(which, compact=not fast)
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
        self.raw = bytearray()    # an 'R' reply being collected by the reader thread
        self.raw_want = 0
        self.ydata = bytearray()  # a 'Y' read's words, from its chunks
        self.ychunk = 0           # bytes of the current 'Y' chunk still to come
        self.kdone = self.kerr = 0   # card segments in the ring (0xFFFD), with CRC errors (0xFFFC)
        self.wlock = threading.Lock()

    def send(self, data, timeout=30.0):
        """One whole command: the stream and a background readback share the
        link. A card segment (CardCmd) holds it until the chip has read it."""
        with self.wlock:
            if not isinstance(data, CardCmd):
                self.p.write(data)
                return
            with self.lock:
                k0 = self.kdone
            self.p.write(data)
            deadline = time.time() + timeout
            with self.lock:
                while self.kdone == k0:
                    if time.time() > deadline or self.done:
                        raise RuntimeError("card segment: no 0xFFFD from the chip")
                    self.lock.wait(0.5)
                if self.kerr:
                    raise RuntimeError(f"card segment: {self.kerr} with CRC errors (0xFFFC)")

    def load_program(self, prog):
        """Write IMEM ('I'). Safe while the chip waits for 'D' between runs: it
        fetches nothing there and starts the next run at instruction 0."""
        from tllm import isa
        self.send(b"I" + struct.pack("<H", len(prog)) + b"".join(isa.to_bytes(p) for p in prog))

    def read_bg(self, addr, n, timeout=None):
        """n SDRAM words with 'Y': possible while a pass runs - the words come in
        0xC000|m chunks between its messages (hw/rtl/io/host_if.sv). One read at
        a time; ~67 KB/s, like 'R'."""
        with self.lock:
            self.ydata = bytearray()
        self.send(b"Y" + struct.pack("<I", addr)[:3] + struct.pack("<I", n)[:3])
        deadline = time.time() + (timeout or 10 + 4 * n / 40e3)
        with self.lock:
            while len(self.ydata) < 4 * n:
                if time.time() > deadline or self.done:
                    raise RuntimeError(f"Y {addr:#x}: {len(self.ydata)} of {4 * n} bytes")
                self.lock.wait(0.5)
            data = bytes(self.ydata)
        return np.frombuffer(data, dtype=np.uint32).copy()

    def read(self, addr, n):
        """n SDRAM words with 'R' (~67 KB/s), while the reader thread runs and the
        chip sends no messages (idle, or waiting between runs): the reader hands
        the raw reply bytes over instead of parsing them as messages."""
        with self.lock:
            self.raw, self.raw_want = bytearray(), 4 * n
        self.send(b"R" + struct.pack("<I", addr)[:3] + struct.pack("<I", n)[:3])
        deadline = time.time() + 5 + 4 * n / 40e3
        with self.lock:
            while len(self.raw) < self.raw_want:
                if time.time() > deadline:
                    raise RuntimeError(f"read {addr:#x}: {len(self.raw)} of {self.raw_want} bytes")
                self.lock.wait(0.5)
            data, self.raw_want = bytes(self.raw), 0
        return np.frombuffer(data, dtype=np.uint32).copy()

    def start_reader(self):
        """Run reader() on a thread (kept, so close() can wait for it)."""
        self.thread = threading.Thread(target=self.reader, daemon=True)
        self.thread.start()
        return self.thread

    def close(self):
        """Stop the reader thread, then release the USB device - closing it under
        a running read raises in the thread."""
        self.done = True
        if getattr(self, "thread", None) is not None:
            self.thread.join(2.0)
        self.p.close()

    def reader(self):
        buf = b""
        while not self.done:
            buf += self.p.read_available(20)
            with self.lock:
                if len(self.raw) < self.raw_want and buf:     # an 'R' reply: raw bytes
                    take = self.raw_want - len(self.raw)
                    self.raw += buf[:take]
                    buf = buf[take:]
                    self.lock.notify_all()
            while buf:
                if self.ychunk:                               # inside a 'Y' chunk: data bytes
                    take = min(self.ychunk, len(buf))
                    with self.lock:
                        self.ydata += buf[:take]
                        self.ychunk -= take
                        self.lock.notify_all()
                    buf = buf[take:]
                    continue
                if len(buf) < 2:
                    break
                v = buf[0] | (buf[1] << 8)
                buf = buf[2:]
                with self.lock:
                    if v == 0xFFFF:
                        self.done = True
                    elif v == 0xFFFE:
                        self.runs_done += 1
                    elif 0xC001 <= v <= 0xC040:               # a 'Y' chunk of (v & 0xFF) words follows
                        self.ychunk = 4 * (v & 0xFF)
                    elif v in (0xFFFD, 0xFFFC):               # a card segment is in the ring
                        self.kdone += 1
                        self.kerr += v == 0xFFFC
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


def run_hostkv(b, prog, plan, prompt, ngen, propose=None, on_run=None, margin=8192, overlap=True, tree=None):
    """Long-context mode on the board (docs/long_context.md): the K/V of every
    position lives on the host. Expects the image uploaded, prog.program_for(0)
    loaded, the ring set up ('Q'), 'V 3' sent, b.reader running and 'G' sent.

    Every run waits for 'D' (prefill runs too) and ends with 0xFFFE. Between
    runs the host loads the next run's program and sends its drafts; each
    run's stream carries the past K/V block of every (layer, head). The
    finished positions' K/V is read back from their slots
      overlap=True:  during the next run ('Y', layer by layer on another
                     thread); the stream sends a layer's first past K/V block
                     only once that layer is back - so the reads also finish
                     before the run overwrites the slots
      overlap=False: before the next run ('R'), with the drafts made meanwhile
      propose(seq, k) -> up to k drafts (None: no drafts)
      tree(seq, k)    -> up to k nodes [(token, parent)] (tllm.host.tree):
                      tree verification instead - prog compiled with tree=True,
                      the chip in 'V 7' mode and 'G' sent with ngen 0xFFFF.
                      Before each run the host writes the run's tree table
                      ('W') and position ('P'); the chip reports every slot's
                      prediction and the host keeps the path they confirm.
                      'P' 0xFFFF ends generation.
      on_run(info)    called after each run with a dict of what it did
    Returns the generated tokens."""
    from tllm.host.kvstore import KVStore
    from tllm.host.tree import walk
    kv = KVStore(prog)
    kmax, S, plen = prog.kmax, prog.S, len(prompt)
    assert plen + ngen <= S, f"prompt + tokens ({plen} + {ngen}) exceed the context ({S})"
    assert tree is None or prog.tree, "tree verification needs a program compiled with tree=True"
    seq, pos, runs, sent = list(prompt), 0, 0, 0
    npred = 0           # the chip's messages consumed so far (tree mode reports more than it keeps)
    LW = kv.layer_words

    def read_back(p0, slots):
        """Positions p0, p0+1, .. from these batch slots, layer-major; returns its duration."""
        t = time.time()
        for L in range(prog.nl):
            for i, s in enumerate(slots):
                kv.put_layer(p0 + i, L, b.read_bg(kv.slot_addr(s) + L * LW, LW))
        return time.time() - t

    def batch_at(pos):
        """(prefill run?, tokens of the batch before drafts, room for drafts) at pos."""
        if pos < plen and plen - pos > kmax:
            return True, seq[pos:pos + kmax], 0
        first = seq[pos:plen] if pos < plen else [seq[pos]]
        return False, first, min(kmax - len(first), S - pos - len(first))

    pool = ThreadPoolExecutor(max_workers=1)
    early = None        # ((tokens so far, k), Future): the next run's drafts, made during the readback
    readback = None     # overlap: Future of the last run's readback (its duration)
    while len(seq) - plen < ngen and not b.done:
        t0 = time.time()
        wait0 = kv.wait_s
        # ---- this run's batch, by the chip's rules
        prefill, first, k = batch_at(pos)
        nodes = []
        if tree is not None:
            nodes = list(tree(seq, k))[:k] if (not prefill and k > 0) else []
            drafts = [max(t, 0) for t, _ in nodes]          # a placeholder node (token -1) runs as 0
        elif early is not None and early[0] == (len(seq), k):
            drafts = list(early[1].result())[:k]             # re-raises if the draft model failed
        else:
            drafts = list(propose(seq, k))[:k] if (propose and k > 0) else []
        early = None
        toks = first + drafts
        root = len(first) - 1                               # the current token's batch slot
        if tree is not None:
            # the run's tree table (a chain inside the prompt) and its position
            parents = list(range(-1, root)) + [root if p < 0 else root + 1 + p for _, p in nodes]
            base, words = prog.tree_rows(pos, parents)
            b.send(b"W" + struct.pack("<I", base)[:3] + struct.pack("<I", len(words))[:3] + words.tobytes())
            b.send(b"P" + struct.pack("<H", pos))
        if runs:
            b.load_program(prog.program_for(pos))           # the chip waits for 'D' meanwhile
        b.send(b"D" + bytes([len(drafts)]) + struct.pack(f"<{len(drafts)}H", *drafts))
        sent0 = sent
        for seg in plan.segments(pos, toks, plen, kv):
            for n, cmd in seg.cmds:
                with b.lock:
                    while sent + n > b.credit + prog.ring_size - margin and not b.done:
                        b.lock.wait(0.5)
                b.send(cmd)
                sent += n
        runs += 1
        readback_s = readback.result() if readback is not None else 0.0   # done: the stream needed all of it
        readback = None
        with b.lock:                                         # every run ends with 0xFFFE
            while b.runs_done < runs and not b.done:
                b.lock.wait(0.5)
            got = b.tokens[npred:]
        npred += len(got)
        # the protocol's invariants: a prefill run emits nothing; an emitting run
        # emits its accepted drafts, then the chip's own token - or, in tree mode,
        # the prediction at every slot from the current token on
        slots = None                                         # final positions' batch slots (None: in order)
        if prefill:
            assert not got, f"run {runs} (prefill at {pos}) emitted {got}"
            new = []
        elif tree is not None:
            assert len(got) == len(toks) - root, f"run {runs} at {pos}: {len(got)} predictions for {len(toks)} slots"
            path, nxt = walk(nodes, got)
            new = [nodes[i][0] for i in path] + [nxt]
            slots = list(range(root + 1)) + [root + 1 + i for i in path]
        else:
            if not b.done or got:
                assert 1 <= len(got) <= len(drafts) + 1 and got[:-1] == drafts[:len(got) - 1], \
                    f"run {runs} at {pos}: drafts {drafts}, tokens {got}"
            new = got
        seq += new
        new_pos = pos + kmax if prefill else pos + root + len(new)
        if slots is None:
            slots = list(range(new_pos - pos))
        t1 = time.time()
        if len(seq) - plen < ngen:
            if overlap:
                # read back in the background; the next run's drafts are made meanwhile
                readback = pool.submit(read_back, pos, slots)
            else:
                # the next run's drafts depend only on the tokens: compute them on
                # another thread while the finished positions' K/V are read back
                _, _, k_next = batch_at(new_pos)
                if propose and k_next > 0 and tree is None:
                    early = ((len(seq), k_next), pool.submit(propose, list(seq), k_next))
                for i, q in enumerate(range(pos, new_pos)):
                    kv.put(q, b.read(kv.slot_addr(slots[i]), prog.kv_store_words))
                readback_s = time.time() - t1
        if on_run:
            # readback_s: overlap - the previous run's readback, done during this run;
            # kv_wait_s: how long this run's stream waited for it
            on_run(dict(run=runs, pos=pos, batch=len(toks), drafts=drafts, tokens=new,
                        ring_words=sent - sent0, stream_s=t1 - t0, readback_s=readback_s,
                        kv_wait_s=kv.wait_s - wait0, positions_read=new_pos - pos,
                        tree=nodes if tree is not None else None))
        pos = new_pos
    if tree is not None and not b.done:                      # tree mode: the host ends generation
        b.send(b"P\xff\xff")
        b.send(b"D\x00")
        with b.lock:
            deadline = time.time() + 10
            while not b.done and time.time() < deadline:
                b.lock.wait(0.5)
    pool.shutdown(wait=False)
    return seq[plen:plen + ngen]
