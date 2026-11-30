# Plan: weights from a microSD card (not built yet)

Status: **waiting for a card** in the board's TF slot. Nothing below is
implemented; this is the design to build when one is in.

## Why

A 3B weight pass streams 704 MB over USB at 1.29 MB/s: 549 s, 99% of every
pass (docs/performance.md). A microSD card in SD 4-bit mode delivers
~20 MB/s, so the same pass would take ~35 s - about 15x - and the 3B would
go from ~137 s to roughly 10-15 s per token. In SPI mode (one data line,
`hw/constraints/sd.cst` today) it is ~3-6 MB/s, still 2-5x. Whether the board
wires DAT1 and DAT2 to the FPGA (needed for 4-bit mode) gets checked first,
with the card in.

## What goes on the card

The part of every pass that never changes: all layers' weights, norms and
scales, and the classifier - exactly the `T` payload bytes the host sends
today (ternary segments base-3 packed), in program order, each segment
starting on a 512-byte block. ~704 MB, written once from the Mac with a card
reader (raw blocks, so the card is erased; a dedicated card). The per-run
parts - embedding rows and, in long-context mode, the past K/V blocks - still
come over USB.

## On the FPGA

- **Host-driven card setup.** The card's initialisation (CMD0, CMD8, ACMD41,
  CMD2/3/7, ACMD6 for 4 data lines, CMD6 for high speed) is a few dozen
  commands, once. The host sends each 48-bit command frame with its CRC
  already computed; the FPGA only shifts it out on CMD and returns the
  response. That keeps the command logic tiny.
- **Hardware data path.** A new command `K mode block n` appends n ring words
  (or 16-byte base-3 groups) read from the card starting at `block`: CMD18
  (multi-block read), 4 bits per SD clock into bytes, through the same path
  as a `T` payload (base-3 bytes into `tern_unpack`, raw bytes into words),
  into the weight ring; CMD12 stops it. CRC16 checked per block.
- **Flow control on the chip.** The reader stops the SD clock between blocks
  when the ring is nearly full (the card waits); no host credits needed for
  card data.
- **Ordering.** The host keeps sending commands in program order (`T` for the
  per-run parts, `K` for the card's), and waits for each `K` to finish before
  the next command. Consecutive constant segments are contiguous on the card,
  so a normal pass needs two `K` commands (all layers, the classifier); a
  long-context pass one per (layer, head) between the K/V blocks.

## Budget and risks

- Area: ~517 LUT positions are free before the placement wall
  (docs/ablations/area.md); the data path plus the command shifter is
  estimated at 300-500. Tight - may need a cut elsewhere.
- SD clock: high speed is 50 MHz at most; from the 54 / 67.5 MHz system clock
  the simple choice is half of it (27 / 34 MHz: ~13-16 MB/s in 4-bit mode),
  50 MHz needs a second PLL output.
- Verification: a behavioural SD card model in `hw/sim/models/` (block reads
  with CRC) for full-chip simulation, then the same board tests as today plus
  `make board-soak`.
