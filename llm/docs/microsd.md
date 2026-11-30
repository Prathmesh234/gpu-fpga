# Weights from a microSD card

Status: **the card reader is built and verified in simulation; the board part
waits for a card** in the board's empty TF slot. Built with `SD = 1` only
(`tllm_top`'s parameter), so the default chip carries none of it.

## Why

A 3B weight pass streams 704 MB over USB at 1.29 MB/s: 549 s, 99% of every
pass (docs/performance.md). A card in SD 4-bit mode reads at up to ~20 MB/s,
so the same pass would take ~35-55 s - 10-15x - and the 3B would go from
~90-140 s to roughly 10-15 s per token. With one data line (if DAT1 and DAT2
turn out not to reach the FPGA) it is ~3-6 MB/s, still 2-5x.

## What goes on the card

The part of every pass that never changes: all layers' weights, norms and
scales, and the classifier - exactly the payload bytes of the `T` commands the
host sends today (ternary segments base-3 packed), each segment starting on a
512-byte block. ~704 MB, written once from the Mac (raw blocks, so the card is
erased: a dedicated card). The per-run parts - embedding rows and, in
long-context mode, the past K/V blocks - still come over USB.

## How it works

| piece | file | does |
|-------|------|------|
| card reader | `hw/rtl/io/sd_reader.sv` | SD clock (`div` system clocks per half period), command frames out on CMD and responses back, multi-block reads on 1 or 4 data lines with a CRC16 check per line, CMD12 and the busy wait, clock stop between blocks when the ring writer is full |
| host commands | `hw/rtl/io/host_if.sv` (`SD = 1`) | `F` frame[6]: the next 48-bit command frame (CRC7 computed by the host); `X` r[1]: send it, reply the response (6 bytes); `J` d[1] w[1]: clock divider, 4 data lines; `K` m[1] n[3]: like `T`, but the payload is read from the card (`F` holds the CMD18 at the segment's first block); then the message 0xFFFD (0xFFFC: a CRC error) |
| card model | `hw/sim/models/sd_card_model.sv` | the SD bus protocol for simulation: CRC7 / CRC16 (checked against the standard's constants), identification, ACMD6, CMD17/18/12 |

The host does the card's setup itself - a few dozen commands, once: CMD0,
CMD8, CMD55 + ACMD41 until ready, CMD2, CMD3, CMD7, CMD55 + ACMD6 for 4 data
lines - so the hardware only has to stream. Ordering stays the host's: it
sends `T` for the per-run parts and `F` + `K` for the card's, in program order,
and waits for each answer (an `X`'s response, a `K`'s 0xFFFD) before the next
command, because host_if is busy with the card meanwhile. The ring's credits
apply to `K` as to `T`.

## Verification

| test | what |
|------|------|
| `make sim-sd` | the reader against the card model: setup, 1-bit and 4-bit reads compared byte for byte (whole blocks, stops mid-block, a consumer stopping the clock, half the system clock), a corrupted bit caught by the CRC16 check |
| `make sim-card` | the whole chip with the card model: setup through `J`/`X`, every constant segment of the tiny model's runs from the card (230 `K` commands), the embedding rows over `T` - the tokens equal the simulator's |
| on the board | needs a card: the setup sequence, a check of DAT1/DAT2 (4-bit reads with CRC), then the stream tests and `make board-soak` |

## Budget and risks

- Area: `SD = 1` adds 404 LUT + 47 ALU + 319 flip-flops in synthesis. It did
  not place on the batch-widened chip (88.0%, over the ~87.5% wall); with the
  scalar registers in LUT RAM (docs/ablations/area.md) it places at 82.3%
  of the LUT positions, timing met (`make bitstream-sd`, build/tllm54sd.fs).
- Pins: CLK 83, CMD 82, DAT0 84, DAT3 81 are verified; DAT1 85 and DAT2 80
  are from Sipeed's pinout (inputs only - a wrong pin fails the CRC, and 1-bit
  mode still works).
- SD clock: the reader samples on its own rising edge; half the system clock
  (27 / 36 MHz) is the fastest setting and passes in simulation, but on the
  board the card's output delay may require a quarter (13.5 / 18 MHz, 4-bit:
  ~7-9 MB/s, 5-7x the link). Above 25 MHz the card must be switched to high
  speed (CMD6) first.
- Still to write: the host side for the board - the setup sequence with its
  checks, the card-image writer (it must refuse any disk that is not the
  card), and `K` streaming in `tllm/host/stream.py`.
