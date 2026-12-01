#!/usr/bin/env python3
"""Probe the Tang Nano 20K microSD slot through hw/bringup/spibridge_top.sv (SD SPI mode)."""
import struct, sys, time
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # this repo's tllm, not an installed one

from tllm.host.usb import UsbPort  # noqa: E402

p = UsbPort(8_000_000)
def cmd(c, n=0):
    p.write(c); return p.read_exact(n, 1.0) if n else None
def xfer(bs):
    p.write(b"X" + struct.pack("<H", len(bs)) + bytes(bs))
    return p.read_exact(len(bs), 2.0)
def sdcmd(idx, arg, crc=0x01, extra=8):
    frame = [0x40 | idx] + list(struct.pack(">I", arg)) + [crc]
    r = xfer(frame + [0xFF] * extra)
    resp = r[len(frame):]
    return resp

print("div:", cmd(b"D" + struct.pack("<H", 90), 1))     # ~400 kHz
p.write(b"P" + struct.pack("<H", 12)); time.sleep(0.01)  # 96 clocks, CS high
print("cs low:", cmd(b"L", 1))
r = sdcmd(0, 0, 0x95); print("CMD0 ->", r.hex())
r1 = next((b for b in r if b != 0xFF), None)
if r1 is None:
    print("NO CARD (no response to CMD0: MISO stays high)"); sys.exit(1)
r = sdcmd(8, 0x1AA, 0x87); print("CMD8 ->", r.hex())
ok = False
for i in range(200):
    sdcmd(55, 0, 0x65)
    r = sdcmd(41, 0x40000000, 0x77)
    r1 = next((b for b in r if b != 0xFF), 0xFF)
    if r1 == 0x00:
        ok = True; break
    time.sleep(0.01)
print("ACMD41 ready:", ok, "after", i + 1, "tries")
r = sdcmd(58, 0, 0xFD); print("CMD58 (OCR) ->", r.hex())
r = sdcmd(9, 0, 0xAF, extra=40); print("CMD9 (CSD) ->", r.hex())
k = r.find(b"\xfe")
if k >= 0 and len(r) >= k + 17:
    csd = r[k + 1:k + 17]
    if csd[0] >> 6 == 1:
        c_size = ((csd[7] & 0x3F) << 16) | (csd[8] << 8) | csd[9]
        print(f"SDHC/SDXC capacity: {(c_size + 1) * 512 * 1024 / 1e9:.2f} GB")
    else:
        print("SDSC card (CSD v1)")
print("cs high:", cmd(b"H", 1))
