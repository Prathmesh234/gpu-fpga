"""What limits FPGA -> host: the bridge, or the way the host reads it?

The chip may send at most ~80 KB/s back to the Mac (docs/ablations/link_rates.md):
faster, the BL616 bridge drops bytes. This measures the bridge's forwarding
rate under different host read strategies, with hw/bringup/linktest2_top.sv
streaming an LFSR sequence one byte every `gap` clocks:

  latency   the FTDI latency timer (ms): how long the bridge holds a partial packet
  size      bytes asked for per bulk read (a read ends at the first short packet)
  threads   readers issuing synchronous reads concurrently, so more than one IN
            transfer is outstanding (the bytes' order is then not checked, only
            their count: the forwarding rate)

For each read it records the bytes returned and the time, which shows whether
the bridge answers with full packets, one small packet per millisecond, etc.

  .venv/bin/python scripts/bringup/link_in.py [gap] [bytes]
"""
import os
import statistics
import struct
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))
import usb.core                                       # noqa: E402

from linktest2 import lfsr_bytes                      # noqa: E402  (the FPGA's sequence)
from tllm.host.usb import EP_IN, PORT_IDX, UsbPort    # noqa: E402

BAUD = 12_904_800


def strip(raw, mps=512):
    return b"".join(raw[k + 2:k + mps] for k in range(0, len(raw), mps))


def trial(p, n, gap, latency, size, threads):
    p.dev.ctrl_transfer(0x40, 9, latency, PORT_IDX)
    p.flush()
    stats = []                         # (bytes, seconds) per read
    got = []
    lock = threading.Lock()
    done = threading.Event()
    total = [0]

    def reader():
        while not done.is_set():
            t = time.perf_counter()
            try:
                raw = bytes(p.dev.read(EP_IN, size, timeout=50))
            except usb.core.USBTimeoutError:
                raw = b""
            d = strip(raw)
            with lock:
                stats.append((len(d), time.perf_counter() - t))
                if d:
                    got.append(d)
                    total[0] += len(d)
                    if total[0] >= n:
                        done.set()

    ts = [threading.Thread(target=reader, daemon=True) for _ in range(threads)]
    t0 = time.perf_counter()
    p.write(b"S" + struct.pack("<IH", n, gap))
    for t in ts:
        t.start()
    idle = 0
    last = 0
    while not done.is_set():               # stop once nothing arrives for 0.3 s
        time.sleep(0.1)
        idle = idle + 1 if total[0] == last else 0
        last = total[0]
        if idle >= 3:
            done.set()
    dt = time.perf_counter() - t0 - (0.3 if idle >= 3 else 0)
    for t in ts:
        t.join()
    data = b"".join(got)
    nonempty = [b for b, _ in stats if b]
    ok = ""
    if threads == 1:
        exp = lfsr_bytes(n)
        bad = next((i for i, (a, b) in enumerate(zip(exp, data)) if a != b), None)
        ok = "lossless" if len(data) == n and bad is None else f"first wrong byte {bad}"
    print(f"gap {gap:5d} latency {latency:2d} size {size:6d} threads {threads}: "
          f"{len(data)}/{n} bytes, {len(data) / dt / 1e3:6.1f} KB/s; reads with data "
          f"{len(nonempty)}, median {statistics.median(nonempty) if nonempty else 0:.0f} B, "
          f"median read time {1e3 * statistics.median(t for _, t in stats):.2f} ms  {ok}",
          flush=True)


def main():
    gap = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 400_000
    p = UsbPort(BAUD)
    try:
        for latency in (1, 2, 16):
            trial(p, n, gap, latency, 16384, 1)
        for size in (512, 65536):
            trial(p, n, gap, 1, size, 1)
        for threads in (2, 4):
            trial(p, n, gap, 1, 16384, threads)
    finally:
        p.dev.ctrl_transfer(0x40, 9, 1, PORT_IDX)
        p.close()


if __name__ == "__main__":
    main()
