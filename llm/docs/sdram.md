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
