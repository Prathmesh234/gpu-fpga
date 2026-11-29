# Host <-> FPGA link (measured on the board, Nov 2026)

The Tang Nano 20K's only host link is the BL616 USB bridge, which emulates an
FT2232D (`bcdDevice 0x0500`): interface A = JTAG, interface B = UART to FPGA
pins 69/70. It runs at USB high speed.

| What                     | Result |
|--------------------------|--------|
| macOS AppleUSBFTDI       | refuses > 3 Mbaud (EINVAL from IOSSIOSPEED) |
| libusb, FT2232H divisor  | 4M, 6M, 8M work; 12M does not (bridge) |
| host->FPGA @ 3M (driver) | 270 KB/s, needs <=64 B paced writes (bridge drops otherwise) |
| host->FPGA @ 8M (libusb) | **784 KB/s lossless, unpaced 64 KB writes** (98% of line rate) |
| FPGA->host @ 8M          | drops if bursty; lossless at ~72 KB/s (1 byte / 1000 clk @ 72 MHz) |
| round trip (1 byte)      | 1.1 ms min, 6.0 ms median |

Consequences for the design:
- Weight streaming (host RAM -> FPGA) is capped at ~0.78 MB/s. A model whose
  weights do not fit on the board is bound by bytes/token / 0.78 MB/s.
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
