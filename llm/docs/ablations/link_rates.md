# Ablation: how fast can the host link go?

**Question.** Streamed models are bound by the host -> FPGA link. The board's
only link is a BL616 microcontroller emulating an FTDI FT2232D USB-UART. The
first measurement found 8 Mbaud working and 12 Mbaud failing. Is 8 Mbaud
really the limit?

**Answer.** No: the bridge never sends the rate it is asked for. "8M" is
really 7.844 Mbaud and "12M" is 12.905 Mbaud, which is why a receiver built
for 12.000M failed. Built for the measured rate, the link runs at **1290 KB/s,
lossless over 300 MB** - 1.65x the 784 KB/s of "8M" (which was itself 100% of
its real 7.844M line). The 3B's weight pass went from 890 s to 549 s.
FPGA -> host is limited by the bridge's IN path to ~80 KB/s; 67 KB/s is
lossless with margin (it was run at 54 KB/s until the gap was swept).

## Method

1. **Measure the line rate.** `hw/bringup/baudmeter_top.sv` (108 MHz) times
   the incoming bits while the host streams 0x55 bytes - on the wire a
   square wave with one falling edge every 2 bits. It finds the shortest
   falling-to-falling interval, then sums 65,536 intervals of ~2 bits
   (longer ones are gaps between bytes). 131,072 bits / sum = the bit
   period, and the FPGA replies at that measured rate, so no rate needs to be
   known in advance. `scripts/bringup/baudmeter.py` tries every FTDI divisor
   encoding, including ones real FTDI chips reject. RTL test: `make sim-baudmeter`.
2. **Check losslessness** at each candidate rate with
   `hw/bringup/linktest2_top.sv`: the host streams an LFSR sequence, the
   FPGA checks every byte and reports errors and count.

## Results

What the bridge puts on the wire per SET_BAUDRATE divisor (12 MHz base, n + f/8):

| divisor | requested | measured |
|---------|-----------|----------|
| 0 (special) | 12M | **12.9048M** |
| 1 + 1/8, 1 + 2/8 (invalid on FTDI) | 10.7M, 9.6M | **10.0012M** |
| 1 (special), 1 + 3/8 .. 1 + 5/8 | 8M | 7.8441M |
| 1 + 6/8, 1 + 7/8 | 6.9M, 6.4M | 6.6675M |
| 2 | 6M | 5.6345M |
| 3 | 4M | 4.0005M |
| 0 + 6/8, 0 + 7/8 | 16M, 13.7M | 12.9048M (the maximum) |

The pattern fits a ~100 MHz UART clock with a coarse divider.

Host -> FPGA, FPGA receiver built for the measured rate:

| rate | receiver clock | bytes | errors | throughput |
|------|----------------|-------|--------|------------|
| 10.0012M | 54 MHz | 20 MB | 0 | 1000.0 KB/s |
| 12.9048M | 54 MHz (4.2 clocks/bit) | 20 MB | 0 | 1289.8 KB/s |
| 12.9048M | 108 MHz | 20 MB | 0 | 1288.1 KB/s |
| **12.9048M** | **54 MHz** | **300 MB** | **0** | **1290.4 KB/s** |

FPGA -> host at 12.9048M, FPGA sending one byte every `gap` clocks (54 MHz;
`scripts/bringup/linktest2.py 12904800 down <bytes> <gap> --usb`):

| gap (clocks) | bytes | result |
|--------------|-------|--------|
| 0, 20, 60, 200 | | bytes lost (bridge) |
| 300 / 400 / 500 / 600 | 2 MB | bytes lost; the received rate saturates at 78-81 KB/s |
| 700 | 5 MB | lossless, 77.0 KB/s (3% below the saturation) |
| **800** | **10 MB** | **lossless, 67.4 KB/s** |
| 900 | 10 MB | lossless, 59.9 KB/s |
| 1000 | | lossless, 53.9 KB/s (the chip's setting until now) |

The bridge forwards at most ~80 KB/s to the host. The chip's `TX_GAP` moves
to 800 clocks at 54 MHz (67 KB/s, 15% below that, so a busy host has margin):
+25% for every reply and the long-context K/V readback.

**Is that limit the bridge's, or the host's way of reading?** The bridge's.
`scripts/bringup/link_in.py` sends 400,000 bytes at 540 KB/s (gap 100) and
reads them with different strategies:

| host side | bytes received | first lost byte |
|-----------|----------------|-----------------|
| FTDI latency timer 1, 2, 16 ms (16 KB reads) | 71,432 | 9,212 |
| reads of 512 B, 16 KB, 64 KB | 71,432 | 9,212 |
| 2 and 4 threads reading concurrently (several IN transfers outstanding) | 71,432 - 71,486 | - |

Every strategy gets the same bytes, which fits a bridge with a ~9 KB buffer
that empties at ~80 KB/s: 9 KB + 0.74 s x 80 KB/s = 71 KB. The bytes come in
bursts of 4,590 (9 full 510-byte packets), so the host is not polling too
slowly. Nothing on the Mac changes it; a reply stream above ~80 KB/s
needs other firmware in the bridge. (The ~9 KB buffer also means short
bursts at the full line rate are lossless - only the average matters.)

## Consequences

- `tllm.host.usb.LINE_RATES` maps measured rates to divisor encodings;
  `LINK_BAUD` = 12.9048M is what the chip is built for (`hw/rtl/tllm_top.sv`
  `BAUD`); `TLLM_BAUD=8000000` talks to older bitstreams.
- The chip throttles its transmitter to one byte per 1000 clocks
  (`tx_throttle`, hw/rtl/io/uart_fast.sv): tokens and credits are tiny.
- 12.9M is the bridge's top rate. Beyond it the next weight store would be a
  microSD card in the board's slot (SD 4-bit mode, ~20 MB/s, docs/performance.md).

## Reproduce

```sh
make sim-baudmeter
SRCS="hw/bringup/baudmeter_top.sv hw/rtl/board/pll.sv" FREQ=108 bash hw/build.sh baudmeter_top baudmeter -set PLL_MHZ 108
openFPGALoader -b tangnano20k build/baudmeter.fs && .venv/bin/python scripts/bringup/baudmeter.py
SRCS="hw/bringup/linktest2_top.sv hw/rtl/io/uart_fast.sv hw/rtl/board/pll.sv" FREQ=54 \
    bash hw/build.sh linktest2_top lt2_54_129m -set PLL_MHZ 54 -set BAUD 12904800
openFPGALoader -b tangnano20k build/lt2_54_129m.fs
.venv/bin/python scripts/bringup/linktest2.py 12904800 up 300000000 65536 50 --usb
.venv/bin/python scripts/bringup/linktest2.py 12904800 down 400000 1000 --usb
```
