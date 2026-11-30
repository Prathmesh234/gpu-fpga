# Resident models: llama2.c stories260K and stories15M

When the whole model fits in the 8 MB SDRAM, it is uploaded once and the chip
generates on its own: the host sends the prompt and receives token ids.
Speed is then bound by SDRAM bandwidth - every weight is read once per token
at one 32-bit word per clock.

## Flow

1. `tllm/compiler/llama2c.py` (`compile_model`) turns a llama2.c checkpoint
   into an SDRAM image and a program: per-row quantized weights (int8 or
   int4, fp32 row-scale headers), fp32 norm weights, the tied
   embedding/classifier, RoPE tables, room for the int8 KV cache
   (docs/memory.md has the layouts).
2. `scripts/run_resident.py` uploads the image in checksummed 128 KB `W`
   chunks, loads the program (`I`) and starts generation (`G`).
3. The program per token: embedding lookup (DMA DEQ of the token's row) ->
   per layer RMSNorm, q/k/v matvecs, RoPE, KV-cache writes, attention as two
   matvecs (q.K over the cached K rows, P.V over the transposed V), o_proj,
   residual add, RMSNorm, SwiGLU FFN, residual add -> final norm -> classifier
   with argmax. The controller feeds the sampled token back as the next TOK.

## Formats chosen (docs/ablations/llama2c_quantization.md)

| model | layers | classifier | KV cache | context | board |
|-------|--------|------------|----------|---------|-------|
| stories260K | int8 | int8 (512 ids) | int8 | 512 | 0.31 MB uploaded (0.55 MB with the KV cache); 273 KB read per token |
| stories15M | int4 | int4 (32,000 ids) | int8 | 128 | 7.86 MB uploaded (8.34 MB with the KV cache, 99.4% of SDRAM); 7.8 MB read per token |

int8 everywhere costs +0.4% perplexity; int4 costs much more on these small
models (+37% for stories15M round-to-nearest), so stories15M at int8 with a
classifier pruned to the 4096 most frequent TinyStories ids (`--vocab 4096`)
is the better trade: +0.45%, and it fits (docs/ablations/model_sizes.md).

## Results on the board

| model | result | 54 MHz | 67.5 MHz | 72 MHz |
|-------|--------|--------|----------|--------|
| stories260K | 40/40 tokens bit-exact vs the reference | 406 tok/s | 542 tok/s | 541 tok/s (the USB token round trip limits it) |
| stories15M | 100/100 (54 and 72 MHz), 40/40 (67.5 MHz) tokens bit-exact | 24.2 tok/s | 30.7 tok/s | 32.3 tok/s |

The cycles per token do not depend on the clock, so the speed scales with it
(x1.25 measured for the x1.25 clock).

stories260K: "Once upon a time, there was a little girl named Lily. She loved
to play outside in the park. One day, she saw a big, red ball."

Cycle breakdown (stories260K, from the chip's counters and RTL simulation):
MXU 63%, VPU 27%, DMA 4%, control 6% of 99k cycles per token.

## Reproduce

```sh
.venv/bin/python tllm/models/fetch.py tinyllamas tokenizer
make flash
.venv/bin/python scripts/run_resident.py cache/tinyllamas/stories260K/stories260K.bin \
    cache/tinyllamas/stories260K/tok512.bin "Once upon a time" 40 --check --vpu-ref
.venv/bin/python scripts/run_resident.py cache/tinyllamas/stories15M.bin cache/llama2c_tokenizer/tokenizer.bin \
    "Once upon a time" 100 --fmt i4 --cls i4 --seq 128
```
`--check --vpu-ref` also runs the instruction-set simulator with the
bit-exact VPU model and reports token agreement (must be 100%).
