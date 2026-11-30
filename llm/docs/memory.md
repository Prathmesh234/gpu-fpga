# Memory: SDRAM controller, arbiter, layouts

The GW2AR-18C carries 8 MB of SDRAM in the package (2M x 32-bit words). It
holds the weights of resident models, the weight ring of streamed models, the
KV cache, the RoPE tables and the per-position slots of a batch.

## SDRAM controller (`hw/rtl/memory/sdram_stream.sv`)

- Full-page bursts: one request = 1..256 consecutive words within a 1 KB row
  (one ACTIVATE per row, closed page), so a matrix row streams at one word
  per clock: 278.6 MB/s read, 276.5 MB/s write at 72 MHz (97% of peak).
- Interface: `cmd_valid / cmd_ready / cmd_we / cmd_addr / cmd_len` (+ byte
  enables and a 2-bit tag), read data `rd_valid / rd_data / rd_tag`, write
  data requested with `wr_req / wr_tag`. The tag tells the arbiter which
  master a returning word belongs to.
- The SDRAM clock is the inverted system clock. Read capture is a parameter:
  `RD_LAT` (cycles after the read command) and `CAP_NEG` (capture on the
  falling edge). The chip runs at 67.5 MHz with RD_LAT 3 on the rising edge
  (CAP_NEG 0; the falling edge also passes there); 54 MHz needs the falling
  edge (CAP_NEG 1), 72 MHz the rising edge (docs/ablations/sdram_clock.md).
- Refresh every `REF_CYC` cycles, initialization after `INIT_CYC`.

## Arbiter (`hw/rtl/tllm_top.sv`)

Two masters share the controller:

- **host**: model uploads (`W`), checksums (`C`), reads (`R`) and the weight
  ring writer (`T`), all from `hw/rtl/io/host_if.sv`;
- **units**: the MXU's weight reads and the DMA's loads/stores (one unit is
  active at a time, so a mux picks it).

Round robin: each master issues freely when its request is up; returning read
words are routed by their tag. Neither master waits on the other's ready
signal (an earlier version did and deadlocked when both waited).

## The weight ring (streamed models)

A power-of-two region (`Q base lg`) that the host fills with `T` commands in
exactly the order the program consumes the words. MXU and DMA instructions
with `base = RING` read "the next words". Flow control:

- the chip sends a **credit** message `0x8000 | k` whenever its read pointer
  crosses a 4096-word boundary (k = words consumed / 4096, mod 2^14);
- the host never runs more than `ring_size - margin` words ahead of the last
  credit;
- inside a LOOPK with `rw` (one weight chunk reused for every position of a
  batch) the read pointer rewinds to the loop's start each iteration, and the
  credit is held at that mark until the loop exits, so the host cannot
  overwrite words that will be read again. The largest re-read chunk must fit
  in the ring with room to spare.

## Layouts

Word addresses (2,097,152 words = 8 MB). Compiled by `tllm/compiler/`.

**stories260K** (resident, int8, 512-position context):

| words | contents |
|-------|----------|
| 0 .. 77,240 | weights (int8 rows with fp32 row-scale headers), norms, the tied embedding/classifier, RoPE tables |
| 77,240 .. 138,680 | KV cache (int8) |

273 KB of weights read per token (`bytes_per_token_weights`).

**stories15M** (resident, int4, 128-position context):

| words | contents |
|-------|----------|
| 0 .. 1,964,384 | weights (int4 rows + headers), norms, embedding/classifier, RoPE |
| 1,964,384 .. 2,084,192 | KV cache |

99.4% of the SDRAM; 7.79 MB of weights per token. At int8 it only fits with
the classifier pruned to the 4096 most frequent ids
(docs/ablations/model_sizes.md).

**BitNet b1.58 3B** (streamed, 32-position context, batches of 8):

| words | contents |
|-------|----------|
| 0 .. 6,416 | constants, RoPE tables (cos / signed sin per position) |
| 6,416 .. 1,399,504 | KV cache: 26 layers x 32 heads x 32 positions, int8 K rows with scales and V transposed (5.57 MB) |
| 1,399,504 .. 1,571,328 | 8 position slots of 21,478 words: each position's residual and intermediate vectors during a batch |
| 1,571,328 .. 2,095,616 | weight ring, 524,288 words (2 MB) |

The KV cache is what limits the 3B's context to 32 positions: each position
costs 26 x 2 x 3200 bytes (+ scales) = 174 KB.

**BitNet b1.58 3B, long-context mode** (`--hostkv --seq 1024`, the KV cache in
the host's RAM, docs/long_context.md):

| words | contents |
|-------|----------|
| 0 .. 204,816 | constants, RoPE tables for 1024 positions |
| 204,816 .. 258,064 | the working block: one (layer, head)'s K rows, V transposed and V scales for up to 1024 positions, refilled per head every run |
| 258,064 .. 784,640 | 8 position slots of 64,734 words: the 21,470 above + the position's K and V rows for all 832 (layer, head) pairs, read back by the host |
| 784,640 .. 1,833,216 | weight ring, 1,048,576 words (4 MB) |

### KV cache format

Per (layer, KV head): K rows `[fp32 scale][head_dim int8]` written by DMA
XROW, one row per position, so q.K is an MXU matvec over the cached rows; V
stored transposed (row d = the d-th component of every position, one byte
per position, written by DMA SCATTER), so P.V is a second matvec, with the V
scales folded into the softmax weights.

## Reproduce

```sh
.venv/bin/python -m tllm.compiler.llama2c cache/tinyllamas/stories15M.bin build/c15 --fmt i4 --cls i4 --seq 128
.venv/bin/python scripts/run_streamed.py 3B "x" 1 --kmax 8 --seq 32 --chunk 576 --ochunk 800 --dry
```
