#!/usr/bin/env python3
"""Measure the usable UART bandwidth: blast random bytes at the echo bitstream
(llm/hw/bringup/linktest_top.sv) while reading the echo on another thread.

  .venv/bin/python scripts/bringup/linktest.py <baud> [nbytes] [--chunk N]
"""
import os
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # this repo's tllm, not an installed one

from tllm.host.serialport import Port  # noqa: E402


def main():
    baud = int(sys.argv[1])
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 200_000
    chunk = 512
    if "--chunk" in sys.argv:
        chunk = int(sys.argv[sys.argv.index("--chunk") + 1])
    p = Port(baud)
    data = os.urandom(n)
    got = bytearray()
    t0 = time.time()

    def reader():
        nonlocal got
        got = bytearray(p.read_exact(n, timeout=1.5))

    th = threading.Thread(target=reader)
    th.start()
    # keep the FPGA FIFO (1 KB) from overflowing: never run more than `chunk`
    # bytes ahead of what has been echoed back... we can't see `got` grow from
    # here cheaply, so just write; the echo rate equals the line rate.
    for i in range(0, n, chunk):
        p.write(data[i:i + chunk])
    th.join()
    dt = time.time() - t0
    errs = sum(1 for a, b in zip(data, got) if a != b)
    ok = len(got) == n and errs == 0
    print(f"baud {baud:>9}: sent {n} got {len(got)} mismatches {errs} "
          f"time {dt:.3f}s  -> {len(got)/dt/1e3:8.1f} KB/s each way "
          f"(line max {baud/10/1e3:.1f})  {'OK' if ok else 'FAIL'}")
    p.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
