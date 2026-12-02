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

## What stays on USB, and what it will cost

With the weights on the card a 3B pass shrinks from ~560 s to roughly a
minute, so what still crosses USB becomes the bottleneck:

| per pass | over USB today | share of a ~60 s card pass |
|----------|----------------|----------------------------|
| embedding rows | 13 KB a position | negligible |
| past K/V (long-context mode) | 0.18 MB per past position: 4.4 MB at position 25, 44 MB at 250 | 6% at position 25, 57% at 250 |
| K/V readback (FPGA -> Mac, 67.5 KB/s) | 173 KB per final position: ~17 s for 6.7 positions | hidden by `Y` if under the pass |
| drafting (host) | 5-14 s | 10-20% unless hidden |

So with a card, long contexts need the past K/V off USB too. The natural
place is the card itself: the chip would write each pass's final K/V to a
card region (CMD25, CRC16 per data line - the reader's other half) and read
it back with the weights, ~1 MB of writes per pass. Not built.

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

## Host side

| piece | does |
|-------|------|
| `scripts/card/write_card.py` | writes the image of a run configuration raw to a card (sudo), refusing any disk that is not a whole, external, removable SD/USB disk of 1-256 GB, and only after its identifier is typed again; or to a file (`--image`) |
| `scripts/card/card_check.py` | the bring-up with a card in the slot: identification, block 0 on one and four data lines (DAT1/DAT2 check), the image on the card, read speed |
| `tllm.host.sdcard` | frames, `setup`, `read_blocks` (card -> ring -> `R`), `check_card` (refuses a card holding another image) |
| `tllm.host.stream` | `StreamPlan(prog, card=img)`: each constant segment as `F` + `K` commands (`CardSeg`); `Board.send` holds the link until the chip's 0xFFFD, because host_if takes no command while it reads the card - a background `Y` read waits meanwhile |
| `scripts/run_streamed.py --card` | sets the card up, checks its image, then runs with the weights from the card; only the embedding rows and the past K/V still cross USB |

Tests without a card: `tests/test_card_stream.py` (the card segments deliver
exactly the USB stream's words), `tests/test_card_writer.py` (the writer's
refusals), `make sim-card` (the chip against a card model).

## When a card arrives

```sh
make bitstream-sd && make flash-sd
.venv/bin/python scripts/card/card_check.py --speed 64      # empty card: no image yet, but the reads work
sudo .venv/bin/python scripts/card/write_card.py 3B --disk diskN --hostkv   # diskN from `diskutil list`
.venv/bin/python scripts/card/card_check.py                 # the image is there
.venv/bin/python scripts/run_streamed.py 3B "The capital of France is" 60 --kmax 12 --seq 256 \
    --chunk 576 --ochunk 800 --draft xl --lookup --cls gptq-mse --cls-split 4096 --hostkv --card
```
(`make qualify FS=build/tllm54sd.fs` first: the card chip is a new placement.)
