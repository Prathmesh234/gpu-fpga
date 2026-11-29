# BitNet b1.58 on TLLM (streamed weights)

`ref/compile_bitnet.py` compiles the 1bitLLM BitNet b1.58 reproductions
(large 0.7B, xl 1.3B, 3B) for the streamed regime: no weight ever lives on
the board. Every token the host streams the whole model through the SDRAM
ring, in exactly the order the program consumes it; the FPGA does all the
arithmetic.

## What stays on the board

| region | contents |
|--------|----------|
| constants | 1.0 (scratch `ONE`) |
| RoPE | per position: C[hd], S'[hd] from the checkpoint's stored (fp16-rounded) `inv_freq` |
| KV cache | per (layer, head): K rows `[scale][hd int8]`, V transposed, V scales |
| FFN spill | `intermediate` fp32 words (two-pass FFN normalisation) |
| ring | the rest, power of two, 256-aligned |

## The stream, per position

```
embedding row (fp32, D)                                   raw
per layer:
  8 fp32 per-tensor scales (mean|W| of q k v o gate up down)  raw
  input_layernorm (D)                                       raw
  per head h: q_h rows, k_h rows, v_h rows                  ternary (base-3 on the wire)
  inner_attn_ln (D)                                         raw
  o_proj rows                                               ternary
  post_attention_layernorm (D)                              raw
  per FFN chunk c: gate_c rows, up_c rows                   ternary
                   ffn_layernorm[c]                         raw
  per FFN chunk c: down_proj[:, c] (column chunk)           ternary
final norm (D), lm_head rows (int4 + fp32 row scale)        raw, only where a token is sampled
```

## Numerics

- BitLinear = int8 activations (per-vector absmax) x ternary weights, exact
  int32 accumulation, dequant `acc * mean|W| * absmax/127`: the MXU's T2
  format with `rscale` = the tensor scale.
- RoPE: HF `rotate_half` pairs (j, j+hd/2); the host permutes q/k rows so
  they become adjacent pairs (2j, 2j+1), which is what the VPU's `bswap`
  rotation does. q.k is invariant under the shared permutation.
- Per-head QKV: each head's q/k/v rows arrive together, so only one head's
  q, k, v (3 x hd floats) is ever in scratch.
- `inner_attn_ln`, `post_attention_layernorm`: applied in streamed chunks of
  the norm weight (NC words), in place.
- FFN, two passes over C-row chunks. Pass 1: gate/up rows -> silu(g)*u ->
  times the `ffn_layernorm` weight chunk -> spill to SDRAM, keeping
  sum(g^2) and max|w*g| per chunk. Pass 2: quantise each chunk with the
  global 127/max|w*g| and run the matching `down_proj` column chunk,
  accumulating into the residual. The RMSNorm factor r cancels inside the
  absmax quantisation (q = round(r w g * 127 / (r max|w g|))), so it only
  scales the dequant: `max|w g| * r / 127`.
- KV cache int8 with per (position, head) scales, softmax probabilities
  quantised to int8 for the P.V matvec (same as the llama2.c path).
- lm_head: the tied embedding (full precision in the checkpoint) quantised
  per row: int4 (absmax, or GPTQ + clip search with `--cls gptq-mse`), with
  `--cls-split 4096` int8 rows for the 4096 lowest ids (models/head_eval.py).

## Cost per weight pass (link-bound: 1.29 MB/s; 784 KB/s before)

| model | ternary weights | on the wire (base-3) | + lm_head int4 | time/pass |
|-------|-----------------|----------------------|----------------|-----------|
| large (0.7B) | 680M | 136 MB | 25 MB | 125 s (was ~205 s) |
| 3B | 3.2B | 644 MB | 51 MB (57.8 split) | 541 s (546 s split; was ~890 s) |

A pass serves up to 8 positions: the prompt, or the current token plus
drafts (speculative verification); s/token = s/pass / tokens per pass.

Scratch: large 4409 words, 3B ~7.6K of 8192. KV for the 3B: 52 words per
(layer, head, position) -> 43k words per position: ~40 positions of context
next to a 1 MB ring.

## Verified

- BitNet large in the system reference (ref/run_bitnet_ref.py): 'The capital
  of France is the capital of the country,' — 5/6 greedy tokens equal to
  the numpy model with the same int4 lm_head (the 6th flips , / .).
- RTL: sim/tb_ring.sv streams a tiny random BitNet-shaped model through the
  whole chip (UART 'T' commands, base-3 ternary, credits) — see
  sim/gen_ring_test.py.
