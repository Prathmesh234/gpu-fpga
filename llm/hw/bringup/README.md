# hw/bringup - designs that measure the board

Small standalone tops, each built on its own with `hw/build.sh`, used to
measure the board before (and while) designing the chip. Each has a host
script in `scripts/bringup/`; the results are in docs/ablations/.

| design | measures | host script | results |
|--------|----------|-------------|---------|
| `baudmeter_top.sv` | the USB bridge's real line rate: times incoming bits at 108 MHz and replies at the measured rate | `baudmeter.py` | docs/ablations/link_rates.md |
| `linktest2_top.sv` | directional link tests: FPGA streams an LFSR sequence (`S`), or checks the host's (`R`) | `linktest2.py` | docs/ablations/link_rates.md |
| `linktest_top.sv` | the first echo test through the macOS driver | `linktest.py`, `burstprobe.py` | docs/host_link.md |
| `memtest_top.sv` | writes and reads back all 8 MB of SDRAM, reports errors and cycles | `memtest.py` | docs/ablations/sdram_clock.md |
| `spibridge_top.sv` (+ `hw/constraints/sd.cst`) | bridges the UART to the microSD slot in SPI mode | `sdprobe.py` | docs/host_link.md (no card in the slot) |

Build example:

```sh
SRCS="hw/bringup/baudmeter_top.sv hw/rtl/board/pll.sv" FREQ=108 \
    bash hw/build.sh baudmeter_top baudmeter -set PLL_MHZ 108
openFPGALoader -b tangnano20k build/baudmeter.fs
.venv/bin/python scripts/bringup/baudmeter.py
```

The UART modules come from `hw/rtl/io/uart_fast.sv`, the PLL from
`hw/rtl/board/pll.sv`, the SDRAM controller from `hw/rtl/memory/sdram_stream.sv`.
