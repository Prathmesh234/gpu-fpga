# Host link: USB bridge, protocol, flow control

The Tang Nano 20K's only host connection is its BL616 microcontroller, which
emulates an FTDI FT2232D on USB high speed: interface A is JTAG (used by
openFPGALoader), interface B a UART to FPGA pins 69/70. Everything the chip
receives - programs, resident models, streamed weights, prompts, drafts -
arrives over that UART.

## Measured limits

| what | result |
|------|--------|
| macOS AppleUSBFTDI driver | refuses > 3 Mbaud (EINVAL from IOSSIOSPEED) |
| libusb (pyusb), FTDI divisors | the bridge's real rates differ from the requested ones: "12M" = 12.905M, "8M" = 7.844M, divisor 1 + 1/8 = 10.001M (docs/ablations/link_rates.md) |
| host -> FPGA at 12.905M | **1290 KB/s, lossless over 300 MB** (receiver at 54 MHz, 4.2 clocks per bit; 5.6 on the 72 MHz chip) |
| host -> FPGA at "8M" (7.844M) | 784 KB/s, lossless (the previous link) |
| host -> FPGA at 3M (macOS driver) | 270 KB/s, needs <= 64-byte paced writes |
| FPGA -> host | the bridge forwards at most ~80 KB/s and drops bytes beyond; the chip sends 67.5 KB/s (`TX_GAP` 800 clocks per byte at 54 MHz, 1067 at 72 MHz), lossless over 10 MB (until the sweep it sent 54 KB/s) |
| round trip (1 byte) | 1.1 ms minimum, 6.0 ms median |

Consequences for the design: weight streaming is capped at 1.29 MB/s, so a
streamed model is bound by bytes per weight pass / 1.29 MB/s; replies must be
small (token ids and credits, never logits); and the forward pass runs on the
FPGA without host round trips in the middle.

## Host side (`tllm/host/usb.py`)

`UsbPort` claims interface B with libusb, sets 8N1 and a 1 ms latency timer,
and writes the baud divisor directly (SET_BAUDRATE), bypassing the macOS
driver. `LINE_RATES` maps the measured line rates to the divisor encodings
that produce them; `LINK_BAUD` (12.9048M, or `$TLLM_BAUD`) is the rate the
chip is built for (`BAUD` parameter of `hw/rtl/tllm_top.sv`). Incoming USB
packets carry a 2-byte modem-status header per 512 bytes, which `UsbPort`
strips; it keeps unread bytes buffered across reads.

## Commands (host -> FPGA)

Little endian; `[n]` = n bytes. Parsed by `hw/rtl/io/host_if.sv` at any time,
including while the chip runs (weights and drafts arrive during generation).

| cmd | payload | effect / reply |
|-----|---------|----------------|
| `E` | | reply `e` (alive check) |
| `W` | addr[3] n[3] data[4n] | write n words to SDRAM (model upload) |
| `C` | addr[3] n[3] | reply sum32[4] xor32[4] of the region (upload checksum) |
| `R` | addr[3] n[3] | reply the n words as raw bytes (tests, uploads; nothing running) |
| `Y` | addr[3] n[3] | the n words in the background: the command returns at once and the words follow as `0xC000 \| m` chunks between the messages, while the chip runs and the stream goes on (long-context mode's K/V readback); one read at a time |
| `I` | n[2] instructions[16n] | load IMEM[0..n) (written in 32-bit lanes) |
| `Q` | base[3] lg[1] | the weight ring is 2^lg words at base (256-aligned); reply `q` |
| `T` | mode[1] n[3] payload | append n words to the ring: mode 0 = 4n raw bytes; mode 1 = 16n/5 base-3 bytes (5 trits per byte), unpacked to ternary words |
| `V` | mode[1] | bit 0: speculative mode on/off; bit 1 (with bit 0, `V 3`): also wait for `D` before every prefill run and end it with 0xFFFE (long-context mode); bit 2 (`V 7`): tree verification - the chip reports every slot's prediction and takes each run's position from `P` (docs/speculative.md); reply `v` |
| `P` | pos[2] | tree mode: the next run starts at pos; 0xFFFF ends generation (the chip sends 0xFFFF) |
| `D` | n[1] tokens[2n] | drafts (n <= 14) for the next run |
| `G` | plen[2] ngen[2] tokens[2 plen] | start: the prompt, then generate ngen tokens |
| `S` | | reply 16 bytes of cycle counters: total, (0), MXU, (0) |
| `F` `X` `J` `K` | | microSD card, chips built with `SD = 1` (docs/microsd.md): a command frame, send it (reply: the response), clock / data lines, a ring segment read from the card |

## Messages (FPGA -> host)

16-bit little-endian words, at 67.5 KB/s (`TX_GAP`: one byte per 800 clocks at 54 MHz):

| value | meaning |
|-------|---------|
| 0x0000 .. 0x7FFF | a generated token id |
| 0x8000 \| k | ring credit: the chip has consumed k * 4096 ring words (k mod 2^14) |
| 0xFFFE | end of one run's tokens (speculative mode; with `V 3` also the end of every prefill run) |
| 0xFFFD / 0xFFFC | a card segment (`K`) is in the ring / ... with a CRC error (`SD = 1`) |
| 0xC000 \| m | `Y` data: m (1..64) words follow as 4m raw bytes; no other message is sent inside the chunk (at most 3.8 ms) |
| 0xFFFF | end of generation |

Command replies (`e`, `q`, `v`, checksums, stats, `R` data) are raw bytes;
the host only issues those while nothing is running or the chip waits between
runs (after 0xFFFE, for `D`), when no messages are in flight - and not while a
`Y` is in progress. `Y` is the one read that may run alongside a pass: its
words are framed, so the reader thread tells them from tokens and credits.

## Flow control and run protocol

**Resident model** (`scripts/run_resident.py`): upload with `W` in 128 KB
chunks and verify each with `C`; load the program with `I`; `G`; read tokens
until 0xFFFF.

**Streamed model** (`scripts/run_streamed.py`, `tllm/host/stream.py`):

1. upload the small resident part (constants, RoPE) with `W`, the program
   with `I`, configure the ring with `Q`;
2. `G` with the prompt;
3. for every run, stream that run's weights with `T` commands in program
   order, never more than `ring_size - margin` words ahead of the last
   credit;
4. with drafts (`V 1`): before every token-emitting run, wait for the
   previous run's 0xFFFE, read its tokens, pick the drafts for the new
   position and send `D` - even with zero drafts, because the chip waits for
   it.

A reader thread collects tokens, credits and run markers while the main
thread streams.

**Long context** (`--hostkv`, docs/long_context.md): `V 3`, and between any
two runs: wait for 0xFFFE, load the next run's program with `I`, then `D`
(empty for a prefill run) and the run's stream, which carries each (layer,
head)'s past K/V block before that head's QKV rows
(`tllm.host.stream.run_hostkv`). The K/V of the positions the run finished
is read from their slots with `Y` on another thread, layer by layer, during
the next run; the stream sends a layer's first past K/V block only once that
layer is back, so every read also ends before the run overwrites its slot.
(`overlap=False`: with `R` between the runs, as before `Y` existed.)

## microSD slot

`hw/bringup/spibridge_top.sv` + `scripts/bringup/sdprobe.py` drive the TF
slot in SPI mode (CLK 83, CMD 82, DAT0 84, DAT3 81). No card answered CMD0
(MISO stays high through 512 power-up clocks and 5 retries): the slot is
empty. A card in SD 4-bit mode (~20 MB/s) would be ~15x the USB link and
the largest remaining speed-up for streamed models (docs/performance.md).

## Reproduce

```sh
.venv/bin/python scripts/bringup/baudmeter.py                       # with build/baudmeter.fs loaded
.venv/bin/python scripts/bringup/linktest2.py 12904800 up 300000000 65536 50 --usb
```
(full commands: docs/ablations/link_rates.md)
