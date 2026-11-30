# Streamed models: BitNet b1.58 from the Mac's RAM

The 1bitLLM BitNet b1.58 models - large (0.7B), xl (1.3B), 3B (3.3B) - are far
too big for the 8 MB SDRAM. No weight ever lives on the board: every weight
pass, the host streams the whole model through an SDRAM ring in exactly the
order the program consumes it, and the FPGA does all the arithmetic. The KV
cache, the RoPE tables and the activations stay on the board.

`tllm/compiler/bitnet.py` (`BitnetProgram`) compiles a model into a program,
a small resident image and the stream; `tllm/host/stream.py` encodes and
sends the stream; `scripts/run_streamed.py` runs it.

## What stays on the board

| region | contents |
|--------|----------|
| constants | 1.0 and other scalars |
| RoPE | per position: cos and signed sin, from the checkpoint's stored (fp16-rounded) `inv_freq` |
| KV cache | per (layer, head): K rows `[scale][head_dim int8]`, V transposed, V scales |
| position slots | batched programs: each position's residual and FFN intermediate |
| FFN spill | unbatched program: the `intermediate`-wide fp32 FFN vector (two-pass normalisation) |
| ring | the rest, a power of two, 256-aligned |

3B layout: docs/memory.md.

## The stream, per weight pass

```
embedding rows of the batch's tokens (fp32, D each)       raw
per layer:
  8 fp32 per-tensor scales (mean|W| of q k v o gate up down)  raw
  input_layernorm (D)                                       raw
  q, k, v rows (per head, or row chunks)                    ternary (base-3 on the wire)
  inner_attn_ln (D)                                         raw
  o_proj rows (in row chunks for batches)                   ternary
  post_attention_layernorm (D)                              raw
  per FFN chunk c: gate_c rows, up_c rows                   ternary
                   ffn_layernorm[c]                         raw
  per FFN chunk c: down_proj[:, c] (column chunk)           ternary
final norm (D), classifier rows (int4/int8 + fp32 row scale) raw, only in a run that emits tokens
```

The host encodes the stream once (`StreamPlan`: ternary segments base-3
packed, the rest raw) and replays it every pass, prepending the batch's
embedding rows.

## Numerics

- BitLinear = int8 activations (per-vector absmax) x ternary weights, exact
  int32 accumulation, dequantization `acc * mean|W| * absmax/127`: the MXU's
  ternary format with `rscale` = the tensor scale.
- RoPE: HF `rotate_half` pairs (j, j + hd/2); the compiler permutes q/k rows
  so they become adjacent pairs (2j, 2j+1), which is what the VPU's `bswap`
  rotation does. q.k is invariant under the shared permutation.
- `inner_attn_ln` and `post_attention_layernorm` are applied in streamed
  chunks of the norm weight, in place.
- FFN in two passes over C-row chunks. Pass 1: gate/up rows -> silu(g) * u ->
  times the `ffn_layernorm` chunk -> spill, keeping sum(g^2) and max|w g| per
  chunk. Pass 2: quantize each chunk with the global 127/max|w g| and run the
  matching `down_proj` column chunk into the residual. The RMSNorm factor r
  cancels inside the absmax quantization, so it only scales the
  dequantization: `max|w g| * r / 127`.
- KV cache int8 with per (position, head) scales; softmax probabilities
  quantized to int8 for the P.V matvec.
- Classifier: the tied embedding (full precision in the checkpoint) per row,
  int4 (`--cls absmax`, `mse`, `gptq-mse`), optionally int8 for the 4096
  lowest ids (`--cls-split 4096`) - docs/ablations/classifier.md.

## Cost per weight pass (link-bound, 1.29 MB/s)

| model | ternary weights | on the wire (base-3) | + classifier | time per pass |
|-------|-----------------|----------------------|--------------|---------------|
| large (0.7B) | 680 M | 136.7 MB | 24.7 MB int4 | 125 s (206 s at the old 0.784 MB/s) |
| 3B | 3.2 G | 646.3 MB | 51.2 MB int4, 57.9 MB split | 549 s (890 s before) |

A pass serves up to 15 positions (docs/speculative.md), so seconds per token =
seconds per pass / tokens per pass.

## Verified

- RTL: `make sim-streamed sim-prefill sim-spec sim-spec-split` stream a tiny
  random BitNet-shaped model (`tllm/testing.py`) through the whole chip - UART
  `T` commands, base-3 ternary, credits, batches, drafts - and compare every
  token with the reference.
- Board: BitNet-large and the 3B generate exactly the reference's tokens
  (`scripts/reference/run_bitnet.py ... --vpu ref`), docs/results.md.

## Reproduce

```sh
.venv/bin/python tllm/models/fetch.py bitnet-meta bitnet-large bitnet-xl bitnet-3b
make flash
.venv/bin/python scripts/run_streamed.py large "The capital of France is" 4 --kmax 8 --cls gptq-mse
.venv/bin/python scripts/run_streamed.py 3B "The capital of France is" 20 --kmax 8 --seq 32 \
    --chunk 576 --ochunk 800 --draft xl --cls gptq-mse --cls-split 4096
```
