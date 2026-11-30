# Architecture

TLLM is a small LLM inference chip for the Tang Nano 20K (Gowin GW2AR-18C:
20,736 LUT4, 15,552 flip-flops, 46 x 18 Kbit block RAMs, 48 18x18
multipliers, 8 MB in-package SDRAM) with the host Mac as the memory for models
that do not fit on the board. It runs at 54 MHz, or at 72 MHz for the resident models
when a placement qualifies (docs/bringup.md). This page describes the
blocks and how a token is computed; the instruction set is docs/isa.md, the
host protocol docs/host_link.md, the VPU's arithmetic docs/vpu.md.

## Two regimes

| | resident (llama2.c stories260K, stories15M) | streamed (BitNet b1.58 large, xl, 3B) |
|---|---|---|
| weights | in SDRAM, uploaded once | in the Mac's RAM, streamed over USB into an SDRAM ring every weight pass |
| bound by | SDRAM bandwidth (one 32-bit word per clock) | the link: 1.29 MB/s |
| per token | all weights read once (~7.8 MB for stories15M) | all weights cross the link once per pass (704 MB for the 3B) |
| speed lever | fewer bytes (int8/int4, vocabulary pruning) | more tokens per pass (prefill, speculative decoding) |
| doc | docs/resident.md | docs/streaming.md, docs/speculative.md |

In both regimes the FPGA computes the whole forward pass - embeddings,
norms, RoPE, attention, softmax, FFN, the classifier and the greedy argmax -
and feeds its own token back; the host only sends the prompt (and, streamed,
the weights and the drafts) and receives token ids.

## Block diagram

```
          USB (BL616 bridge, 12.9 Mbaud UART)
             │                         ▲
             ▼                         │ tokens, ring credits, run markers
   ┌──────────────────┐        ┌──────────────┐
   │ host_if          │        │ tx_throttle  │  (1 byte / 1000 clk: the bridge's IN limit)
   │ command decoder  │────────┴──────────────┘
   │ base-3 unpack ───┼──► weight ring writer ─┐
   └───┬───────┬──────┘                        │
       │ IMEM  │ prompt, drafts                ▼
       ▼       ▼                     ┌─────────────────────┐      ┌───────────────┐
   ┌───────────────────────┐         │ SDRAM arbiter       │─────►│ sdram_stream  │──► 8 MB SDRAM
   │ CONTROLLER (ctrl.sv)  │         │ host vs. units,     │      │ full-page     │    (2M x 32)
   │ fetch / decode,       │         │ tagged read returns │◄─────│ bursts        │
   │ loops H L K, runs,    │         └──────▲──────▲───────┘      └───────────────┘
   │ draft acceptance      │                │      │
   └───┬────────┬────────┬─┘                │      │
       ▼        ▼        ▼                  │      │
     VPU       MXU ─────────────────────────┘      │
   (fp32     (int8 x int8/int4/ternary             │
   vectors)   matvec, argmax)        DMA ──────────┘
       │        │  ▲                 (SDRAM <-> SCRATCH / XBUF)
       ▼        ▼  │
     SCRATCH (8192 x fp32)    XBUF (8 KB of int8 activations)
```

One unit runs at a time: the controller issues an instruction to the VPU, MXU
or DMA and waits for it to finish. The link, not the units, is the
bottleneck for streamed models (docs/performance.md), so overlap would not
help them.

## Units

| unit | file | does |
|------|------|------|
| controller | `hw/rtl/control/ctrl.sv` | fetches 128-bit instructions from IMEM, computes addresses from POS/TOK/H/L/K, runs the loops, sizes each run's batch (prefill / drafts), merges per-position argmax results, accepts drafts, emits tokens |
| MXU | `hw/rtl/compute/mxu.sv`, `mxu_post.sv` | matrix x vector at one 32-bit weight word per clock: 4 int8, 8 int4 or 16 ternary MACs per cycle against the int8 vector in XBUF, exact int32 accumulation, then y = fmul(fmul(itof(acc), row scale), x scale); optional argmax instead of storing |
| ternary unpacker | `hw/rtl/compute/tern_unpack.sv` | host stream bytes (5 trits each) -> 2-bit ternary words for the MXU |
| VPU | `hw/rtl/vpu/vpu.sv`, `fp32_units.sv`, `fp32_tables.sv` | fp32 vector unit over SCRATCH: elementwise ops, reductions, exp / silu / rsqrt / reciprocal by table + interpolation, int8 quantization into XBUF |
| DMA | `hw/rtl/memory/dma.sv` | SDRAM <-> SCRATCH/XBUF: loads, stores, embedding dequantization (through the MXU's post stage), KV-cache writes |
| SDRAM controller | `hw/rtl/memory/sdram_stream.sv` | full-page bursts of 1..256 words; 278 MB/s at 72 MHz |
| host interface | `hw/rtl/io/host_if.sv` | parses host commands at any time (also during a run), writes SDRAM / IMEM / the prompt and draft memories, fills the weight ring, sends tokens and credits |
| UART | `hw/rtl/io/uart_fast.sv` | receiver with a fractional bit period (4.2 clocks per bit at 12.9 Mbaud), transmitter + throttle |
| clocking | `hw/rtl/board/pll.sv` | 27 MHz crystal -> 54 MHz (72 MHz for the fast chip; presets 54..108), power-on reset |

## Memories

| memory | size | in | used by |
|--------|------|----|---------|
| SCRATCH | 8192 x 32-bit fp32 words | block RAM | VPU (read/write), MXU (results), DMA |
| XBUF | 512 x 128-bit (8 KB) int8 activations, written in 32-bit lanes | block RAM | VPU QUANT8 (write), MXU and DMA (read) |
| IMEM | 1024 x 128-bit instructions, written in 32-bit lanes | block RAM | host (write), controller |
| prompt RAM | 1024 x 16-bit token ids | block RAM | host, controller |
| per-position state | best (key, index) x 16, drafts x 16 | LUT RAM (16-entry primitives) | controller (batches of up to 15 positions; 4-bit K) |
| SDRAM | 2M x 32-bit words | in-package | everything else: weights (resident) or the weight ring (streamed), KV cache, RoPE tables, per-position slots |

SDRAM layouts per regime: docs/memory.md.

## Numerics (the bit-exact contract)

- fp32 is IEEE-754 binary32 with round-to-nearest-even on every add and
  multiply and denormals flushed to zero (sign kept).
- int8 activations: per-vector absmax scale, round half to even, clamp to
  [-127, 127].
- MXU: acc = exact int32 sum of x_q[j] * w_q[j]; y = fmul(fmul(itof(acc),
  row_scale), x_scale), in exactly that order.
- exp, reciprocal and rsqrt are table + linear interpolation in fixed point
  (docs/vpu.md); the Python model `tllm/iss/vpu.py` defines them bit for bit.

Every unit's RTL must match the instruction-set simulator (`tllm/iss/`)
exactly; that is what makes "bit-exact against the reference" a meaningful
test on the board (docs/verification.md).

## Weight formats (32-bit words, little endian)

| fmt | code | weights/word | encoding |
|-----|------|--------------|----------|
| int8 | 0 | 4 | byte k = column 4w + k |
| int4 | 1 | 8 | nibble k = column 8w + k, two's complement (-8..7) |
| ternary | 2 | 16 | 2 bits each: 00 = 0, 01 = +1, 11 = -1 |

A matrix is stored row-major, each row padded to whole words; with `hdr` each
row starts with its fp32 scale. On the wire, ternary rows go base-3 packed (5
weights per byte, 1.6 bits/weight) and the FPGA unpacks them
(`tern_unpack.sv`).

## Resources

85.0% of the LUT positions (13,665 LUT4 + 3,954 ALU), 56% of the flip-flops,
34 of 46 block RAMs, 19 of 48 18x18 multipliers; 117 MHz post-route at a 68 MHz
target (bitstream tllm67). What was cut to get there: docs/ablations/area.md.
