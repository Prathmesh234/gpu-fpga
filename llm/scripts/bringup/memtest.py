#!/usr/bin/env python3
"""SDRAM self-test against llm/hw/bringup/memtest_top.sv over the 8 Mbaud libusb link.
  .venv/bin/python scripts/bringup/memtest.py [pages=8192] [mode=0] [seed] [mhz=72]"""
import struct, sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # this repo's tllm, not an installed one

from tllm.host.usb import UsbPort  # noqa: E402

def run(p, pages, mode, seed, mhz):
    p.write(b"T" + struct.pack("<BIH", mode, seed if mode == 0 else 0, pages))
    rep = p.read_exact(24, timeout=10.0)
    if len(rep) < 24:
        print("no reply", rep.hex()); return None
    errs, wcyc, rcyc, bidx, bgot, bexp = struct.unpack("<6I", rep)
    mb = pages * 1024 / 1e6
    print(f"pages {pages} mode {mode}: errs {errs}/{pages*256} words | write {mb/(wcyc/mhz/1e6):.1f} MB/s"
          f" | read {mb/(rcyc/mhz/1e6):.1f} MB/s" + (f" | first bad idx {bidx} got {bgot:08x} exp {bexp:08x}" if errs else ""))
    return errs

if __name__ == "__main__":
    a = sys.argv[1:]
    pages = int(a[0]) if a else 8192
    mode = int(a[1]) if len(a) > 1 else 0
    seed = int(a[2], 0) if len(a) > 2 else 0x12345678
    mhz = float(a[3]) if len(a) > 3 else 72
    p = UsbPort(8_000_000)
    p.write(b"E"); print("alive:", p.read_exact(1, 0.5))
    run(p, pages, mode, seed, mhz)
