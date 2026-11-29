# llama2.c models: the float reference and the arithmetic contract

The resident models (stories260K, stories15M; docs/resident.md) are Karpathy's
llama2.c TinyStories checkpoints. `tllm/models/llama2c.py` is a numpy
reference that reproduces llama2.c's `run.c` token for token, and
`tllm/models/quant.py` defines the integer datapath the chip implements - the
contract the compiler, the instruction-set simulator and the RTL all follow.
The quantization study built on it is docs/ablations/llama2c_quantization.md;
model sizes and the 8 MiB question are docs/ablations/model_sizes.md.

## The llama2.c reference (`tllm/models/llama2c.py`)

* **Checkpoint format** (llama2.c legacy / `export.py` v0): 7 x int32 header
  `dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len`
  (negative vocab = separate classifier), then float32 `token_embedding (V,dim)`,
  `rms_att (L,dim)`, `wq (L,dim,dim)`, `wk (L,kv_dim,dim)`, `wv (L,kv_dim,dim)`,
  `wo (L,dim,dim)`, `rms_ffn (L,dim)`, `w1 (L,hidden,dim)`, `w2 (L,dim,hidden)`,
  `w3 (L,hidden,dim)`, `rms_final (dim)`, `2*seq_len*head_size/2` unused floats
  (old RoPE tables), then `wcls (V,dim)` only if unshared. Matrices are
  (out, in). The loader asserts the file is consumed exactly.
* **Forward** = run.c `forward()`: RMSNorm `w * x / sqrt(mean(x^2) + 1e-5)`;
  RoPE on adjacent pairs `(x[2i], x[2i+1])` with
  `freq = 10000^-((i mod head_size)/head_size)` (float32, as run.c); GQA
  query head `h` uses kv head `h // (n_heads/n_kv_heads)`; scores `/ sqrt(head_size)`;
  SwiGLU `w2(silu(w1 x) * w3 x)`; final RMSNorm; classifier. The numpy version
  processes a block of T tokens against a KV cache, so T=1 is run.c's step and
  T=window is a prefill (used for perplexity).
* **Tokenizer** = run.c `encode()`/`decode()` ported line by line: BOS, the
  dummy-prefix `" "` token, UTF-8 codepoints with byte fallback (`byte+3`), then
  repeatedly merge the adjacent pair whose merged piece has the highest score
  (leftmost on ties); decode strips the leading space after BOS and maps
  `<0xHH>`; `decode()` also applies `safe_printf`'s unprintable-byte filter.

| model | dim | hidden | layers | heads | kv heads | vocab | seq_len | params |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| stories260K | 64 | 172 | 5 | 8 | 4 (GQA) | 512 (tok512) | 512 | 0.26 M |
| stories15M | 288 | 768 | 6 | 6 | 6 | 32000 | 256 | 15.2 M |
| stories42M | 512 | 1376 | 8 | 8 | 8 | 32000 | 1024 | 41.7 M |
| stories110M | 768 | 2048 | 12 | 12 | 12 | 32000 | 1024 | 109.5 M |

All four share the classifier with the embedding table (positive vocab in the header).

**Verification** (`verify_llama2c.py`, run.c built with `clang -O2` from
llama2.c `350e04f`), prompt "Once upon a time", temperature 0:

| model | run.c text == ours | greedy tokens identical | max abs logit diff (step / batched) | max abs logit |
|---|:-:|:-:|---:|---:|
| stories260K | yes (256 steps) | 256 / 256 | 3.1e-5 / 2.7e-5 | 22.0 |
| stories15M | yes | 256 / 256 | 3.8e-5 / 3.7e-5 | 27.5 |
| stories42M | yes | 256 / 256 | 3.9e-5 / 3.7e-5 | 27.0 |
| stories110M | yes | 256 / 256 | 3.8e-5 / 2.7e-5 | 32.0 |

(64-step runs give the same result.) The logit differences are float32
summation order (run.c sums sequentially, BLAS does not). The ported tokenizer
also equals sentencepiece (`tokenizer.model` / `tok512.model`) on the first
300 validation stories for both vocabularies, and run.c `encode()` on the prompt.

stories15M greedy output (ours == run.c):

> Once upon a time, there was a little girl named Lily. She loved to play outside
> in the sunshine. One day, she saw a big, red ball in the sky. It was the sun!
> She thought it was so pretty. Lily wanted to play with the ball, but it was too
> high up in the sky. She tried to jump and reach it, but she couldn't. ...

The stories260K output also matches the greedy sample in its `readme.md` word for word.

## The quantized datapath (`quant.py`): what the hardware must compute

* **Weights**, offline, symmetric, no zero point: `W ~= q * s`.
  int8: `q in [-127,127]`, `s = absmax/127`; int4: `q in [-7,7]`,
  `s = absmax/7` (-8 unused); ternary: `q in {-1,0,1}`, `s = mean|W|`
  (BitNet absmean). Scale granularity: per tensor, per output row, or per group
  of G consecutive inputs within a row (last group may be partial: stories260K
  has hidden_dim 172). **Scales are rounded to fp16 before `q` is computed**
  (that is what would be stored). Rounding is round-half-to-even (`np.rint`).
  The current board image (`llm/tllm/compiler/llama2c.py`) stores *fp32* row-scale
  headers instead. `WeightQuant(kind, scale_dtype="float32")` reproduces its
  integers and scales exactly (checked on stories15M int8 and int4 matrices).
  fp16 scales change 0.01-0.6% of the integers by one step, and ppl by about 0.1%
  (noise), so all tables here hold for either.
  The MXU currently has per-row scales only; the group-wise rows are what a
  per-group-scale extension would buy.
* **Activations**, dynamic, every matmul input, per token vector:
  `inv = 127 / max(absmax(x), 1e-5)` (fp32), `q_x = clip(rint(x * inv), -128, 127)`
  (always within +-127), `s_x = 1/inv`. q/k/v share one quantized input, as do w1/w3.
* **Matmul**: `acc = sum_k q_x[k] * q_w[n,k]`, an exact integer (int32 suffices:
  `|acc| <= 127*127*K`). Per-row / per-tensor: `y = (float32(acc) * s_w[n]) * s_x`.
  Group-wise: per-group exact partial sums `acc_g`, `y = s_x * sum_g s_w[n,g] * acc_g`
  (fp32 accumulation over groups). The reference computes the integer part
  exactly: fp32 BLAS on K-chunks short enough that every partial sum is an
  integer below 2^24, accumulated in float64. Checked against an int64
  reference (worst-case int8 x int8, K=4096).
* **KV cache int8** (`kv8`): K (after RoPE) and V stored as int8 with one fp32
  scale per (position, kv head) vector (absmax/127, same quantizer).
* **Integer attention** (`ia`): q quantized per (token, head) to int8, scores
  `s_q * s_k[t] * (q_int . k_int[t]) / sqrt(hs)` (int8 x int8 dot product),
  softmax in fp32, then `p[t] * s_v[t]` re-quantized per row to int8 so
  `att @ V` is also int8 x int8 with one scale.
* **Not quantized** (fp32 in the reference): RMSNorm weights and math, RoPE,
  softmax, SiLU, residual adds, the embedding lookup (a dequantized table row).

**Warning for golden-vector testing (surprise #1).** Every requantization is a
discontinuity: a 1e-7 float difference that lands one value on a .5 rounding
boundary flips an int8 LSB, and in a 64-wide model that shifts the next layer's
input by about 1e-3 relative. We saw exactly this in int8 stories260K. Run
token by token versus as a 64-token prefill, it agreed to 6e-6 without KV
quantization (no value happened to sit on a boundary). With an int8 KV cache, one
SwiGLU output (layer 3, position 3) landed within float noise of a boundary, and
from there the logits differed by up to 0.2. So bit-exact end-to-end comparison against hardware is not
achievable unless the hardware's fp ops (RMSNorm, softmax, SiLU, RoPE) are
bit-identical. Verify the integer matmul unit exactly per op (feed the
reference the hardware's own int8 inputs and compare int32 accumulators), and
compare end to end with tolerances and token agreement.

## Notes

- **Requantization makes the pipeline discontinuous** (section 2). Floating-point differences of 1e-7 flip int8 LSBs, and a flip in a 64-wide model shifts later logits by about 1% of their range. Golden vectors should be per op (int32 accumulators exact, given the same int8 inputs), not end to end bit-exact.
- **Top-1 agreement with fp32 is only about 97% even at int8**: TinyStories distributions have many near-ties, so greedy text from a quantized model diverges from fp32 after tens to hundreds of tokens while staying just as good. The hardware acceptance test must compare against the *quantized* reference (`llama2c.py` with the same `QuantConfig`), not against fp32 run.c.
- The llama2.c "val loss" numbers in its README are on its own split (shard 0 of `TinyStories_all_data`). On `TinyStories-valid.txt` our fp32 ppl is 3.61 (260K, tok512), 2.64 (15M), 2.30 (42M), 2.08 (110M).
- **The board image's scales are fp32, the reference's fp16 by default** (section 2): 0.01-0.6% of the integers differ by one step. Use `scale_dtype="float32"` to compare against `llm/ref` bit for bit.

## Reproduce

```sh
.venv/bin/python -m tllm.models.fetch tinyllamas tokenizer tinystories tinystories-train llama2c-src
.venv/bin/python studies/verify_llama2c --models stories260K stories15M stories42M stories110M --steps 256
.venv/bin/python tests/test_quant                                     # contract self-checks
.venv/bin/python -m tllm.models.llama2c stories15M -i "Once upon a time"       # greedy text (fp32)
.venv/bin/python -m tllm.models.llama2c stories15M --quant w8-kv8-ia --tokens  # golden ids, quantized
```

`verify_llama2c.py` builds run.c with clang into `cache/build/`; ~2 min on an M4.
