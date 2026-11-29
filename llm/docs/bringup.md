# Board bring-up notes

Facts about the Tang Nano 20K and the open-source flow that cost time to find.

## Board and tools

- Gowin GW2AR-18C (GW2A-18C family) with 8 MB in-package SDRAM, a 27 MHz
  crystal, 6 LEDs, a TF (microSD) slot, and a BL616 microcontroller as the USB
  interface (JTAG + UART).
- Open-source flow: yosys `synth_gowin`, nextpnr-himbaechel
  (`--device GW2AR-LV18QN88C8/I7 --vopt family=GW2A-18C`), gowin_pack,
  openFPGALoader (`-b tangnano20k`, SRAM load until power-off). From the OSS
  CAD suite (`~/Tools/oss-cad-suite`).
- Block RAM: yosys' Gowin library offers a true-dual-port BRAM that
  nextpnr-himbaechel cannot place; `hw/syn/brams_nodp.txt` is the library
  without it.
- The SDRAM pins are placed by the flow (no constraints needed); the
  constraints file `hw/constraints/board.cst` covers the clock, UART and LEDs.

## Clocks and timing

- nextpnr prints "Max frequency" twice; the second (post-route) is the real
  one. DSP (multiplier) paths are not timed at all.
- The chip runs at 54 MHz. A 72 MHz build passes post-route timing (110 MHz)
  but computes wrong results on the board. The on-board unit tests
  (`scripts/board/unit_ops.py`) narrowed it down: every vector op, every MXU
  format and the DMA are bit-exact at 72 MHz; only the VPU's *scalar*
  operations (SMUL, SADD, SUM, SUMSQ) fail, intermittently (1-3 of 28 tests
  per run, ~40% of SMUL/SADD trials), always in bit 29 - an operand exponent
  off by 2^6 - and only when SCRATCH holds data from an earlier DMA load.
  Writing a SETS value through the same register and SDRAM path is clean,
  so the fault is in how the VPU selects and latches its scalar operands
  (AND-OR muxes over scalar registers, SCRATCH read data and feedback paths).
  nextpnr times all of it as passing, so the true path likely involves block
  RAM read data or a DSP, which the flow does not time. Open; 67.5 MHz is
  being tried as the next step.
- Placement, not timing, is the binding limit: nextpnr finds no legal
  placement above ~87-88% of the LUT positions (LUT4 + ALU). A different
  placement seed (`SEED=2`) sometimes helps near the wall
  (docs/ablations/area.md).

## SDRAM

- SDRAM clock = inverted system clock, CAS latency 2.
- Read capture: at 72 MHz rising edge, RD_LAT 3; at 54 MHz the falling edge
  (RD_LAT 3, CAP_NEG 1); rising edge fails at 54 MHz with RD_LAT 2 and 3.
- The simulation model needs RD_LAT 2 where the board needs 3 (the board's
  I/O path adds a cycle).
- Above 72 MHz: write/command-side bit errors (docs/ablations/sdram_clock.md).

## USB link

- The macOS FTDI driver refuses more than 3 Mbaud; talk to the bridge through
  libusb (`tllm/host/usb.py`).
- The bridge's real baud rates are not the requested ones: build the FPGA's
  UART for the *measured* rate (12.905M for "12M") - docs/ablations/link_rates.md.
- At low rates the bridge drops writes larger than its 64-byte buffer unless
  paced; at 8 Mbaud and above, unpaced 64 KB writes are lossless.
- FPGA -> host is lossless only at <= 1 byte per 1000 clocks (54 KB/s).

## Host machine

- Long board runs (a 3B weight pass is ~9 minutes) stall when the Mac
  idle-sleeps: run them under `caffeinate -is` (the host writes stop, the
  chip simply waits for words).
- Python 3.13+ ignores `.pth` files carrying macOS's hidden flag, which can
  break `pip install -e .`; the Makefile sets `PYTHONPATH` so it does not
  matter there (README, setup).
