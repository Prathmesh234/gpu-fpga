"""Burst-size probe of the 3 Mbaud macOS-driver path (historical: docs/host_link.md).
    .venv/bin/python scripts/bringup/burstprobe.py <baud>"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # this repo's tllm, not an installed one

from tllm.host.serialport import Port  # noqa: E402
baud = int(sys.argv[1]); p = Port(baud)
for s in [64, 128, 256, 512, 1024, 2048, 4096, 8192]:
    ok = 0
    for _ in range(3):
        d = os.urandom(s); p.write(d); g = p.read_exact(s, 0.3)
        ok += (g == d)
        if g != d: p.flush()
    print(f"baud {baud} burst {s}: {ok}/3 lossless")
