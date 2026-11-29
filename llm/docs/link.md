# Host <-> FPGA link (measured on the board, Nov 2026)

The Tang Nano 20K's only host link is the BL616 USB bridge, which emulates an
FT2232D (`bcdDevice 0x0500`): interface A = JTAG, interface B = UART to FPGA
pins 69/70. It runs at USB high speed.

| What                     | Result |
|--------------------------|--------|
| macOS AppleUSBFTDI       | refuses > 3 Mbaud (EINVAL from IOSSIOSPEED) |
| libusb, FT2232H divisor  | 4M, 6M, 8M work; "12M does not" - see below: the bridge sends 12.90M |
| host->FPGA @ 3M (driver) | 270 KB/s, needs <=64 B paced writes (bridge drops otherwise) |
| host->FPGA @ 8M (libusb) | 784 KB/s lossless, unpaced 64 KB writes (100% of the real 7.84M line) |
| **host->FPGA @ 12.9M**   | **1290 KB/s, lossless over 300 MB** (receiver at 54 MHz, 4.2 clocks/bit) |
| FPGA->host @ 8M          | drops if bursty; lossless at ~72 KB/s (1 byte / 1000 clk @ 72 MHz) |
| FPGA->host @ 12.9M       | still the bridge's limit, rate-matched or not: lossless at 1 byte / 1000 clk @ 54 MHz (54 KB/s); gaps of 200, 60, 20, 0 clk lose bytes |
| round trip (1 byte)      | 1.1 ms min, 6.0 ms median |

## What the bridge really sends (rtl/baudmeter_top.sv, host/baudmeter.py)

The FPGA times the incoming bit period at 108 MHz while the host streams
0x55 (a square wave, one falling edge per 2 bits) and replies at the measured
rate, so every divisor encoding can be tried without knowing the answer:

| SET_BAUDRATE (FTDI H-type divisor)   | requested | on the wire |
|--------------------------------------|-----------|-------------|
| 0 (special)                          | 12M       | **12.905M** |
| 1 + 1/8, 1 + 2/8 (invalid on FTDI)   | 10.7M, 9.6M | **10.001M** |
| 1 (special), 1 + 3/8 .. 1 + 5/8      | 8M ..     | 7.844M      |
| 1 + 6/8, 1 + 7/8                     | 6.9M, 6.4M | 6.668M     |
| 2                                    | 6M        | 5.635M      |
| 3                                    | 4M        | 4.001M      |

The bridge's UART clock is ~100 MHz with a coarse divider, so the "12M"
failure was a 7.5% rate mismatch, not a bridge limit: built for 12.905M the
receiver is lossless (20 MB at 54 and 108 MHz, then 300 MB at 54 MHz). The
earlier "8M" link was itself 2% off (FPGA 8.0M vs line 7.844M) and got away
with it. `host/ftdi_usb.py` LINE_RATES maps measured rates to encodings;
`LINK_BAUD` (12.9048M, or `TLLM_BAUD`) is what the TLLM chip is built for.

Consequences for the design:
- Weight streaming (host RAM -> FPGA) is capped at ~1.29 MB/s (was 0.78). A
  model whose weights do not fit on the board is bound by bytes/token / 1.29 MB/s.
- Replies must be small and throttled by the FPGA (token ids, not logits).
- Per-token round trips cost ms: the forward pass must run on the FPGA
  without host involvement in the middle.

Reproduce: `bash llm/build.sh linktest2_top lt2_8m -set BAUD 8000000`,
flash, then `llm/.venv/bin/python llm/host/linktest2.py 8000000 up 1000000 65536 50 --usb`.

## microSD slot (probed Nov 2026)

`rtl/spibridge_top.sv` + `host/sdprobe.py` drive the TF slot in SPI mode
(CLK 83, CMD 82, DAT0 84, DAT3 81). No card answered CMD0 (MISO stays high
through 512 power-up clocks and 5 retries), so the slot is presumably empty.
A card would be the single biggest win for streamed models: SD 4-bit mode
reads ~20 MB/s, about 25x the USB link.
