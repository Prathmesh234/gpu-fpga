"""Board driver for models resident in the FPGA's SDRAM (llama2.c stories*).

The whole model fits in the 8 MB SDRAM: the host uploads the image once
(checksummed 'W' chunks over the 12.9 Mbaud link), loads the program into the
chip's instruction memory and starts generation; the chip feeds each sampled
token back to itself, so the host only receives token ids.
Command line: scripts/run_resident.py. Protocol: docs/host_link.md.
"""
import struct
import time

import numpy as np

from tllm import isa
from tllm.host.usb import UsbPort, LINK_BAUD, set_spec_mode

CHUNK = 1 << 15          # words per W command (128 KB)


class Board:
    def __init__(self, baud=None):
        self.p = UsbPort(baud or LINK_BAUD)
        self.p.write(b"E")
        r = self.p.read_exact(1, 1.0)
        if r != b"e":
            raise RuntimeError(f"board not responding (got {r!r}); is the TLLM bitstream loaded?")
        set_spec_mode(self.p, False)      # resident models never use drafts

    def read(self, addr, n):
        """n SDRAM words from addr ('R'; ~54 KB/s - for tests and debugging).

        In chunks of 16 words: bitstreams up to tllm54h lose reply bytes once
        their 64-byte TX FIFO fills (host_if's registered tx_v lags the FIFO's
        ready by a cycle), and a 16-word reply is exactly 64 bytes."""
        out = []
        for a in range(addr, addr + n, 16):
            k = min(16, addr + n - a)
            self.p.write(b"R" + struct.pack("<I", a)[:3] + struct.pack("<I", k)[:3])
            r = self.p.read_exact(4 * k, 2.0)
            if len(r) != 4 * k:
                raise RuntimeError(f"read: {len(r)} of {4 * k} bytes")
            out.append(np.frombuffer(r, dtype=np.uint32))
        return np.concatenate(out)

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

    def stats(self, mhz=67.5):
        """The chip's cycle counters ('S') in ms at the chip's clock (67.5 MHz by default)."""
        self.p.write(b"S")
        r = self.p.read_exact(16, 2.0)
        tot, vpu, mxu, dma = struct.unpack("<4I", r)
        return dict(total_ms=tot / mhz / 1e3, vpu_ms=vpu / mhz / 1e3, mxu_ms=mxu / mhz / 1e3, dma_ms=dma / mhz / 1e3)
