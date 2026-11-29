# In-package SDRAM bring-up (measured on the board)

`llm/rtl/sdram_stream.sv` - full-page burst controller (1..256 words per
request, one ACT per 1 KB row, closed page). `llm/rtl/memtest_top.sv` writes
the whole 8 MB with an xorshift32 stream (or the word index), reads it back
and reports errors and cycle counts over the 8 Mbaud link
(`llm/host/memtest.py`).

At 72 MHz, SDRAM clock = inverted system clock, CL = 2:

| read capture                 | result (8 MB, 2,097,152 words) |
|------------------------------|--------------------------------|
| RD_LAT 2, rising edge        | all words read 0xFFFFFFFF (too early) |
| RD_LAT 3, rising edge        | 0 errors |
| RD_LAT 3, falling edge       | 0 errors |

Bandwidth: **read 278.6 MB/s, write 276.5 MB/s** (97% of 4 B x 72 MHz).
The simulation model (`llm/sim/sdram_model.sv`, tAC 5.4 ns, no board delays)
passes RD_LAT 2 and fails RD_LAT 3 rising; on the board the I/O path adds
about one cycle.

## Clock sweep (inverted SDRAM clock, CL 2, full 8 MB xorshift test)

| clock | RD_LAT 3 rise | RD_LAT 3 fall | RD_LAT 4 | read BW |
|-------|---------------|---------------|----------|---------|
| 72 MHz  | 0 errors | 0 errors | — | 278.6 MB/s |
| 90 MHz  | 1452 | 1062 | all (one beat late) | 349.0 MB/s |
| 99 MHz  | 2945 | 2930 | all | 384.1 MB/s |
| 108 MHz | 6168 | 999998 | all | 419.3 MB/s |

Above 72 MHz the failures are mostly single high bits (b30/b31), and both
capture edges fail about equally, so it is the write/command side (half-cycle
setup with the inverted clock), not read capture. TODO: a PLL phase-shifted
SDRAM clock (rPLL CLKOUTP / PSDA) to buy back the margin; worth +25-50%
bandwidth for resident models. The design runs at 72 MHz until then.
