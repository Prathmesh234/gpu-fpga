#!/usr/bin/env python3
"""Bring up the microSD card on the board (docs/microsd.md), step by step.

Needs the card chip (make bitstream-sd && make flash-sd) and a card in the
board's TF slot. Reads only - nothing is written to the card.

  .venv/bin/python scripts/card/card_check.py [--div 2] [--speed MB]

  1. the chip has a card reader ('J' answers)
  2. identification on one data line at ~400 kHz (CMD0, CMD8, ACMD41, CMD2,
     CMD3, CMD7): the card is an SDHC/SDXC card and answers
  3. block 0 on one data line, then on four (ACMD6) at the fast clock: a CRC
     error only on four lines means DAT1/DAT2 do not reach the FPGA (pins 85
     and 80 are from Sipeed's pinout, unverified) - runs then use one line
  4. block 0 as a TLLM card image: which model / layout it holds
  5. --speed MB: that many MB read into the ring, timed (the SD clock is
     54 MHz / (2 * div): div 2 = 13.5 MHz, 4-bit = 6.75 MB/s at most)
"""
import argparse
import os
import struct
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from tllm.host import sdcard                          # noqa: E402
from tllm.host.usb import LINK_BAUD, UsbPort          # noqa: E402

RING_BASE, RING_LG = 1 << 20, 20                      # 4 MB of SDRAM, nothing else running


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--div", type=int, default=2, help="SD clock half-period in system clocks after setup")
    ap.add_argument("--speed", type=float, default=0, help="MB to read for a speed test")
    a = ap.parse_args()
    p = UsbPort(LINK_BAUD)
    p.write(b"E")
    if p.read_exact(1, 1.0) != b"e":
        raise SystemExit("board not responding; is the card bitstream loaded (make flash-sd)?")

    print("1-2. identification, one data line:")
    rca = sdcard.setup(p, fast_div=a.div, wide=False)
    print(f"     a card answered: RCA {rca:04x}, SDHC/SDXC")
    one, bad1 = sdcard.read_blocks(p, 0, 1, RING_BASE, RING_LG)
    print(f"3.   block 0 on one line: {'CRC ERROR' if bad1 else 'CRC ok'}")
    sdcard.command(p, 55, rca << 16)
    sdcard.command(p, 6, 2)                                  # ACMD6: four data lines
    p.write(b"J" + bytes([a.div, 1]))
    assert p.read_exact(1, 1.0) == b"j"
    four, bad4 = sdcard.read_blocks(p, 0, 1, RING_BASE, RING_LG)
    same = four == one
    print(f"     block 0 on four lines: {'CRC ERROR' if bad4 else 'CRC ok'}, "
          f"{'the same bytes' if same else 'DIFFERENT bytes'}")
    wide = not bad4 and same
    if not wide:
        print("     -> DAT1/DAT2 do not work: use one data line (wide=False); check pins 85 and 80")
        sdcard.command(p, 55, rca << 16)
        sdcard.command(p, 6, 0)
        p.write(b"J" + bytes([a.div, 0]))
        assert p.read_exact(1, 1.0) == b"j"
    h = sdcard.parse_header(one)
    print("4.   " + ("no TLLM image on the card (block 0 is something else)" if h is None else
                    f"TLLM image: {h['blocks']} blocks ({h['blocks'] * 512 / 1e6:.0f} MB), layout "
                    f"{h['layout'][:16]}, payload {h['payload'][:16]}"))
    if a.speed:
        n_blocks = int(a.speed * 1e6 / 512)
        step = (1 << RING_LG) // 128                         # blocks per ring fill
        t, bad, blk = time.time(), 0, 0
        while blk < n_blocks:
            k = min(step, n_blocks - blk)
            p.write(b"Q" + struct.pack("<I", RING_BASE)[:3] + bytes([RING_LG]))
            assert p.read_exact(1, 1.0) == b"q"
            p.write(b"F" + sdcard.frame(18, blk).to_bytes(6, "little") + b"K\x00" + struct.pack("<I", 128 * k)[:3])
            msg = p.read_exact(2, 30.0)
            if msg not in (b"\xfd\xff", b"\xfc\xff"):
                raise SystemExit(f"K: no answer ({msg.hex()})")
            bad += msg == b"\xfc\xff"
            blk += k
        dt = time.time() - t
        print(f"5.   {n_blocks * 512 / 1e6:.0f} MB in {dt:.1f}s: {n_blocks * 512 / dt / 1e6:.2f} MB/s on "
              f"{'four lines' if wide else 'one line'} at div {a.div}; {bad} reads with CRC errors "
              f"(the 3B's pass: {704 / (n_blocks * 512 / dt / 1e6):.0f}s from the card)")
    p.close()


if __name__ == "__main__":
    main()
