#!/usr/bin/env python3
"""Directional UART tests against llm/hw/bringup/linktest2_top.sv.

  .venv/bin/python scripts/bringup/linktest2.py <baud> down <n>                 FPGA->host stream
  .venv/bin/python scripts/bringup/linktest2.py <baud> up <n> [chunk] [pace]    host->FPGA, paced
      pace = fraction of line rate to send at (default 0.95)
"""
import struct
import sys
import time

import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # this repo's tllm, not an installed one

from tllm.host.serialport import Port  # noqa: E402


def lfsr_bytes(n):
    out = bytearray(n)
    s = 0xACE1
    for i in range(n):
        out[i] = s & 0xFF
        s = (s >> 1) ^ 0xB400 if (s & 1) else (s >> 1)
    return bytes(out)


def down(p, n, gap=0):
    exp = lfsr_bytes(n)
    t0 = time.time()
    p.write(b"S" + struct.pack("<IH", n, gap))
    got = p.read_exact(n, timeout=1.0)
    dt = time.time() - t0
    bad = next((i for i, (a, b) in enumerate(zip(exp, got)) if a != b), None)
    ok = len(got) == n and bad is None
    print(f"down {p.baud} gap {gap}: {len(got)}/{n} bytes, first_bad={bad}, "
          f"{len(got)/dt/1e3:.1f} KB/s (line {p.baud/10e3:.0f})  {'OK' if ok else 'FAIL'}")
    return ok


def up(p, n, chunk=64, pace=0.95):
    data = lfsr_bytes(n)
    p.write(b"R" + struct.pack("<I", n))
    t0 = time.time()
    per = chunk * 10 / p.baud / pace
    for k, i in enumerate(range(0, n, chunk)):
        tgt = t0 + k * per
        while time.time() < tgt:
            pass
        p.write(data[i:i + chunk])
    dt = time.time() - t0
    rep = p.read_exact(8, timeout=1.0)
    if len(rep) < 8:
        print(f"up {p.baud} chunk {chunk} pace {pace}: no reply (bytes lost; FPGA still waiting)")
        return False
    errs, cnt = struct.unpack("<II", rep)
    ok = errs == 0 and cnt == n
    print(f"up {p.baud} chunk {chunk} pace {pace}: cnt={cnt} errs={errs} "
          f"{n/dt/1e3:.1f} KB/s  {'OK' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    baud = int(sys.argv[1])
    if "--usb" in sys.argv:
        sys.argv.remove("--usb")
        from tllm.host.usb import UsbPort
        p = UsbPort(baud)
    else:
        p = Port(baud)
    p.write(b"E")
    print("alive:", p.read_exact(1, 0.5))
    if sys.argv[2] == "down":
        down(p, int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 0)
    else:
        up(p, int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 64,
           float(sys.argv[5]) if len(sys.argv) > 5 else 0.95)
