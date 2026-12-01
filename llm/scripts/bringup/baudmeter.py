#!/usr/bin/env python3
"""Ask the BL616 bridge for UART rates by raw FTDI divisor encodings and
measure what it really puts on the wire (hw/bringup/baudmeter_top.sv at 108 MHz).

FTDI H-type divisors are 12 MHz / (n + f/8), with n = 0 -> 12M and n = 1 ->
8M special-cased; real FTDI chips reject n = 1 with a fraction. The bridge is
firmware, so this tries those encodings too.
  .venv/bin/python scripts/bringup/baudmeter.py
"""
import struct
import time

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # this repo's tllm, not an installed one

from tllm.host.usb import UsbPort, PORT_IDX  # noqa: E402

FRAC_CODE = [0, 3, 2, 4, 1, 5, 6, 7]
CLK = 108e6


def enc(n, f):
    """FTDI H-type encoding of divisor n + f/8 (12 MHz base)."""
    e = n | (FRAC_CODE[f] << 14) | 0x20000
    return e & 0xFFFF, (((e >> 16) & 0xFF) << 8) | PORT_IDX


def measure(p, value, index):
    p.dev.ctrl_transfer(0x40, 3, value, index)
    time.sleep(0.03)                       # > 9.7 ms of silence re-arms the meter
    p.flush()
    p.write(b"\x55" * 65536)
    try:
        r = p.read_exact(8, 1.5)
    except Exception as e:                 # no (decodable) reply
        return None, str(e)
    if len(r) < 8:
        return None, f"short reply {r!r}"
    S, m, skipped = struct.unpack("<IHH", r)
    if S == 0:
        return None, "S = 0"
    return CLK * 131072 / S, f"m {m} clk/2 bits, skipped {skipped}"


def main():
    p = UsbPort(8_000_000)
    rows = [("12M (n=0)", *enc(0, 0)), ("8M (n=1)", *enc(1, 0)), ("6M (n=2)", *enc(2, 0)),
            ("4M (n=3)", *enc(3, 0))]
    rows += [(f"12M/(1+{f}/8) = {12 / (1 + f / 8):.2f}M", *enc(1, f)) for f in range(1, 8)]
    rows += [(f"12M/(0+{f}/8) = {96 / f:.1f}M", *enc(0, f)) for f in (7, 6)]
    for label, v, i in rows:
        rate, info = measure(p, v, i)
        r = f"{rate / 1e6:8.4f} Mbaud" if rate else "      no reply"
        print(f"{label:24s} value 0x{v:04x} index 0x{i:04x}: {r}  ({info})", flush=True)
    p.close()


if __name__ == "__main__":
    main()
