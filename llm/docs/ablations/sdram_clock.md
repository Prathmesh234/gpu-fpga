# Ablation: SDRAM clock and read capture

**Question.** Resident models are bound by SDRAM bandwidth (one 32-bit word
per clock). How fast can the in-package SDRAM run, and where must the read
data be captured?

**Answer.** 72 MHz is clean (278.6 MB/s read, 276.5 MB/s write, 97% of
peak). Above it, single high bits fail on the write/command side; a
phase-shifted SDRAM clock would be needed. The capture point depends on the
clock: at 72 MHz rising edge with RD_LAT 3; at 54 MHz (the chip's clock
today) the falling edge (RD_LAT 3, CAP_NEG 1) - rising edge fails there at
RD_LAT 2 and 3.

## Method

`hw/bringup/memtest_top.sv` writes the whole 8 MB with an xorshift32 stream
(or the word index), reads it back and reports errors and cycle counts over
the link (`scripts/bringup/memtest.py`). SDRAM clock = inverted system clock,
CAS latency 2, full-page bursts (`hw/rtl/memory/sdram_stream.sv`).

## Results

At 72 MHz:

| read capture | result (8 MB, 2,097,152 words) |
|--------------|--------------------------------|
| RD_LAT 2, rising edge | every word read 0xFFFFFFFF (too early) |
| RD_LAT 3, rising edge | 0 errors |
| RD_LAT 3, falling edge | 0 errors |

Clock sweep (full 8 MB xorshift test, error count):

| clock | RD_LAT 3 rise | RD_LAT 3 fall | RD_LAT 4 | read bandwidth |
|-------|---------------|---------------|----------|----------------|
| 72 MHz  | 0 | 0 | — | 278.6 MB/s |
| 90 MHz  | 1452 | 1062 | all (one beat late) | 349.0 MB/s |
| 99 MHz  | 2945 | 2930 | all | 384.1 MB/s |
| 108 MHz | 6168 | 999,998 | all | 419.3 MB/s |

## Observations

- Above 72 MHz the failures are mostly single high bits (b30/b31) and both
  capture edges fail about equally: the margin lost is on the write/command
  side (half-cycle setup with the inverted clock), not read capture.
- The simulation model (`hw/sim/models/sdram_model.sv`, tAC 5.4 ns, no board
  delays) passes RD_LAT 2 and fails RD_LAT 3 rising: on the board the I/O
  path adds about one cycle. Simulation and board use different RD_LAT.
- Open: a PLL phase-shifted SDRAM clock (rPLL CLKOUTP) to win back the
  margin - worth +25-50% for resident models. It does not matter for the
  streamed 3B, which is link-bound.
- The chip itself runs at 54 MHz: a 72 MHz build computes wrong results on
  the board although post-route timing passes; nextpnr does not time DSP
  paths (docs/bringup.md).

## Reproduce

```sh
SRCS="hw/bringup/memtest_top.sv hw/rtl/memory/sdram_stream.sv hw/rtl/io/uart_fast.sv hw/rtl/board/pll.sv" \
    FREQ=72 bash hw/build.sh memtest_top mt72 -set PLL_MHZ 72 -set RD_LAT 3
openFPGALoader -b tangnano20k build/mt72.fs && .venv/bin/python scripts/bringup/memtest.py
```
