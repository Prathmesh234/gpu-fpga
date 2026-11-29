# Models, quantization and sizes (host side, Nov 2026)

Host-side model preparation for the Tang Nano 20K LLM accelerator: numpy golden
references, a quantization accuracy study that models the planned datapath
(int8 activations x {int8, int4, ternary} weights -> int32 accumulate ->
per-row / per-group dequant), and bytes-per-token / 8 MiB fit accounting.
Nothing here touches the board.

## TL;DR

* **The reference matches run.c exactly.** `llama2c.py` reproduces Karpathy's run.c token for
  token (256 greedy steps, all four TinyStories checkpoints, logits within 4e-5)
  and its tokenizer equals sentencepiece. `quant.py` defines the integer
  datapath; `test_quant.py` checks it against an int64 model.
* **int8 costs nothing**: int8/row weights + int8 per-token activations + int8 KV cache +
  integer attention cost **+0.4% ppl** (260K +0.4%, 15M +0.4%, 42M +0.4%, 110M +0.2%).
* **int4 costs a lot on the small models**: round-to-nearest int4/row is +23% (260K),
  +37% (15M), +16% (42M) and +6% (110M). The best int4 on the chip's per-row formats
  (GPTQ layers + int8 classifier) is +11% / +15% / +8.6% / +2.5%. Groups of 64,
  which the chip does not have, would make that +10.6% / +10.3% / +5.5% / +1.4%.
  The text stays fluent, but it is a different model.
* **Post-training ternary destroys non-BitNet models** (ppl 986 / 26,159).
* **8 MiB fit** (weights + int8 KV for 256 positions): stories260K at any
  format (0.40 MB at int8). **stories15M only with vocabulary pruning**: the
  classifier is 61% of its weights, and TinyStories uses only 13k of the 32k ids.
  Pruned to 4096 ids it fits entirely at int8 (8.21 MB of 8.39, with fp32 scale
  words). With the full vocabulary even all-int4 is 8.76 MB. Everything else
  must stream at 0.78 MB/s.
* **BitNet b1.58** (1bitLLM large/xl/3B, fp32 master weights; Microsoft 2B-4T,
  packed 2-bit) maps onto the datapath unchanged: per-tensor absmean ternary x
  per-token int8, exact int32 accumulation. Ternary bytes/token: 169.9 MB
  (large) to 805 MB (3B), so 4-20 minutes per token over the link. The exact
  numpy reference reproduces the published perplexity: the mean of our wikitext-2
  and C4 subsets is 12.78, equal to the README's 12.78. On the chip's formats the
  int8 KV cache costs +0.05%, and the lm_head costs +0.09% at int8 and +1.9% at
  int4/row. **These models need BOS at position 0** (an attention sink):
  tokens before the first BOS have 7x (large) to 65x (3B) the perplexity of tokens after one.

**Recommended format per model**

| model | runs | weights | classifier = embedding | KV cache | footprint or traffic | measured cost vs fp32 |
|---|---|---|---|---|---|---|
| stories260K | on board | int8/row | int8/row (512 rows) | int8, per (pos, head) | 0.40 MB stored, 0.27 MB read/token | ppl +0.4%, top-1 97.1% |
| **stories15M** | **on board** | int8/row | int8/row, **vocabulary pruned to the 4096 most frequent ids** | int8 | 8.21 MB stored of 8.39; 7.25 MB/token | ppl +0.45%; pruning makes 0.6% of validation tokens unreachable, argmax == full-vocab model on 99.8%, in-vocab ppl -0.15% |
| stories15M, full vocab | stream | int8/row | int8/row | int8 | 15.4 MB/token, 20 s/token | ppl +0.45% |
| stories42M | stream | int4/row GPTQ (or int8/row) | int8/row, pruned to 8192 | int8 | 17.1 MB/token, 22 s (int8: 29.7 MB, 38 s) | ppl +8.6% (int8: +0.4%) |
| stories110M | stream | int4/row GPTQ | int8/row, pruned to 8192 | int8 | 49.2 MB/token, 63 s (int8: 91.7 MB, 118 s) | ppl +2.5% (int8: +0.2%) |
| BitNet-large | stream | ternary/tensor (native, exact) | int4/row as on the chip (int8: +0.09%) | int8 | 195.0 MB/token, 250 s (int8 head: 219.6 MB, 282 s) | head int4/row +1.9%, KV int8 +0.05%, ternary layers exact |

Formats are the chip's (int8 activations per vector; int8/int4 per-row weights
with fp32 row scales; ternary per tensor; int8 KV per (position, head); BitNet
int4/row lm_head). Pruning at K=8192 for 42M/110M is the same vocabulary as the
15M study (same tokenizer and data). Measured on 42M, it changes in-vocab ppl by
-0.02%, makes 0.16% of tokens unreachable, and keeps 100% argmax agreement.
For the streamed models int8 is the "accuracy" choice and GPTQ int4 the "speed"
choice: it cuts traffic 1.7-1.9x for +2.5% (110M) to +8.6% (42M).

## Files

| file | what |
|---|---|
| `llm/models/fetch.py` | downloads everything into `llm/models/cache/` (gitignored), pinned revisions |
| `llm/models/quant.py` | **the arithmetic contract**: weight/activation quantizers, exact int matmul, dequant |
| `llm/models/llama2c.py` | llama2.c `.bin` loader, `tokenizer.bin` tokenizer, numpy forward (== run.c), quantized variants, KV cache, greedy generate; CLI |
| `llm/models/verify_llama2c.py` + `runc_dump.c` | builds run.c with clang and checks llama2c.py token-for-token and logit-for-logit |
| `llm/models/test_quant.py` | self-checks of the contract: qlinear vs an int64 model for every format, worst-case exactness, batched == token-by-token, GPTQ < RTN error |
| `llm/models/eval_ppl.py` | the accuracy study (perplexity, top-1 agreement, KL, greedy agreement); `--report` renders all tables |
| `llm/models/gptq.py` | GPTQ (same int4 format, better integer choices) used by the `*q*` variants |
| `llm/models/sizes.py` | parameter counts, bytes/token, 8 MiB fit, streaming time for every model x format |
| `llm/models/vocab_prune.py` | vocabulary-pruning study (classifier rows TinyStories never uses) |
| `llm/models/bitnet.py` | numpy reference for 1bitLLM BitNet b1.58 (large/xl/3B), exact ternary x int8 BitLinear; PPL on wikitext2/c4/TinyStories; CLI |

Results land in `llm/models/cache/results/` (`<model>.json`, `bitnet_large.jsonl`).

## 1. llama2.c reference (`llama2c.py`)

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

## 2. The quantized datapath (`quant.py`): what the hardware must compute

* **Weights**, offline, symmetric, no zero point: `W ~= q * s`.
  int8: `q in [-127,127]`, `s = absmax/127`; int4: `q in [-7,7]`,
  `s = absmax/7` (-8 unused); ternary: `q in {-1,0,1}`, `s = mean|W|`
  (BitNet absmean). Scale granularity: per tensor, per output row, or per group
  of G consecutive inputs within a row (last group may be partial: stories260K
  has hidden_dim 172). **Scales are rounded to fp16 before `q` is computed**
  (that is what would be stored). Rounding is round-half-to-even (`np.rint`).
  The current board image (`llm/ref/compile_llama.py`) stores *fp32* row-scale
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

## 3. Accuracy study (`eval_ppl.py`)

**Data.** `TinyStories-valid.txt` (roneneldan/TinyStories @ `f54c09f`), split on
`<|endoftext|>`, each story `.strip()`ed and encoded with BOS exactly like
llama2.c's pretokenization, then concatenated. The file starts with a truncated
fragment, which is dropped. The slice is the first 40,961 tokens: 160
non-overlapping windows of 256 inputs, i.e. **40,960 predicted tokens**. Window 256 is
stories15M's context and the planned KV length. stories260K uses its own
tok512 tokenizer, so its ppl is per tok512 token and not comparable to the others.

**Metrics.** `ppl`; **top-1** = fraction of the 40,960 positions where the
variant's argmax equals the fp32 argmax (teacher-forced on real text); **KL** =
mean KL(fp32 || variant) in nats/token; **greedy agree** = fp32 generates 256
tokens greedily from BOS (continuing past end-of-story BOS), then the fraction of
those 256 steps where the variant, given the fp32 prefix, picks the same
token; **identical prefix** = free-running variant output identical to fp32 for
this many tokens (a noisy, single-sample metric).

**Variants.** All quantized variants use int8 per-token activations before every
matmul. `w8` = int8/row, `w4` = int4/row, `w4gG` = int4 with groups of G,
`-c8`/`-c4` = classifier (= the tied embedding table) at int8/int4,
`q` = GPTQ, `m` = MSE-clipped scales, `t` = ternary absmean per tensor,
`kv8` = int8 KV cache, `ia` = integer attention. GPTQ (`gptq.py`) uses the
same storage format and per-row or per-group fp16 scales; only the integer values
differ. It is calibrated on 128 x 256 tokens from the first TinyStories *train*
shard, disjoint from the evaluation slice, with 1% dampening, blocks of 128,
and act-order for per-row scales.

### Summary: Δppl vs fp32 / top-1 agreement with fp32 (40,960 positions)

| variant | weights | stories260K Δppl / top-1 | stories15M Δppl / top-1 | stories42M Δppl / top-1 | stories110M Δppl / top-1 |
|---|---|---:|---:|---:|---:|
| fp32 | float32 reference (run.c) | +0.0% / 100.0% | +0.0% / 100.0% | +0.0% / 100.0% | +0.0% / 100.0% |
| a8 | fp32 weights, int8 activations | +0.1% / 98.3% | +0.3% / 97.5% | +0.4% / 97.7% | +0.1% / 98.7% |
| w8 | int8/row all weights | +0.2% / 97.9% | +0.4% / 97.3% | +0.4% / 97.5% | +0.1% / 98.7% |
| w8-kv8 | w8 + int8 KV cache | +0.4% / 97.1% | +0.5% / 97.3% | +0.4% / 97.4% | +0.1% / 98.6% |
| w8-kv8-ia | w8 + int8 KV + integer attention | +0.4% / 97.1% | +0.4% / 97.3% | +0.4% / 97.4% | +0.2% / 98.5% |
| w4 | int4/row all weights | +23.2% / 77.3% | +36.6% / 76.8% | +15.5% / 85.1% | +6.2% / 92.1% |
| w4m | int4/row all weights, MSE clip | +18.1% / 79.5% | +43.0% / 74.9% | +36.0% / 78.4% | +4.3% / 92.7% |
| w4g128 | int4/g128 all weights | +23.3% / 77.1% | +27.7% / 79.3% | +10.7% / 87.7% | +3.0% / 93.5% |
| w4g64 | int4/g64 all weights | +22.4% / 77.4% | +21.6% / 81.7% | +8.4% / 88.9% | +2.5% / 94.1% |
| w4g32 | int4/g32 all weights | +18.2% / 79.6% | +17.7% / 83.3% | +6.7% / 89.9% | +2.0% / 94.7% |
| w4-c8 | int4/row layers, int8/row cls | +17.4% / 80.9% | +23.8% / 80.9% | +12.4% / 86.8% | +3.1% / 93.4% |
| w4g64-c8 | int4/g64 layers, int8/row cls | +16.6% / 81.1% | +15.5% / 84.7% | +7.0% / 90.1% | +1.7% / 95.3% |
| w8-c4 | int8/row layers, int4/row cls | +4.8% / 88.5% | +8.1% / 88.0% | +2.6% / 93.4% | +2.8% / 95.2% |
| w8-c4g32 | int8/row layers, int4/g32 cls | +3.8% / 89.4% | +4.1% / 91.1% | +1.5% / 94.9% | +0.7% / 96.7% |
| w4q-c8 | int4/row GPTQ layers, int8/row cls | +11.0% / 84.6% | +15.2% / 84.4% | +8.6% / 89.1% | +2.5% / 94.0% |
| w4g64q-c8 | int4/g64 GPTQ layers, int8/row cls | +10.6% / 84.8% | +10.3% / 86.9% | +5.5% / 91.5% | +1.4% / 95.7% |
| w4g64q-c4g32q | int4/g64 GPTQ layers, int4/g32 GPTQ cls | +13.5% / 82.2% | +14.2% / 84.7% | +6.6% / 90.7% | +2.0% / 94.8% |
| w4g64q-c8-kv8-ia | w4g64q-c8 + int8 KV + integer attention | +11.0% / 84.5% | +10.3% / 87.0% | +5.5% / 91.5% | +1.5% / 95.6% |
| t-c8 | ternary absmean/tensor layers, int8/row cls | +27208.1% / 5.3% | +989742.7% / 0.5% | +162885.1% / 2.2% | +18080.0% / 9.6% |
| w4m-c8 | int4/row MSE layers, int8/row cls | +13.4% / 82.4% | +30.9% / 78.4% | +29.2% / 80.6% | — |
| w4m-kv8-ia | w4m + int8 KV + integer attention | +18.5% / 79.5% | +43.7% / 74.9% | +35.7% / 78.6% | — |

| model | fp32 ppl |
|---|---:|
| stories260K | 3.6113 |
| stories15M | 2.6428 |
| stories42M | 2.3006 |
| stories110M | 2.0793 |

### Per-model tables

#### stories260K (40960 tokens, window 256)

| variant | weights | ppl | Δppl | top-1 agree | KL nats/tok | greedy agree (256) | identical prefix |
|---|---|---:|---:|---:|---:|---:|---:|
| fp32 | float32 reference (run.c) | 3.6113 | +0.00% | 100.00% | 0.0000 | 100.0% | 256 |
| a8 | fp32 weights, int8 activations | 3.6154 | +0.11% | 98.30% | 0.0010 | 99.2% | 114 |
| w8 | int8/row all weights | 3.6176 | +0.17% | 97.92% | 0.0015 | 99.6% | 114 |
| w8-kv8 | w8 + int8 KV cache | 3.6243 | +0.36% | 97.08% | 0.0032 | 98.0% | 61 |
| w8-kv8-ia | w8 + int8 KV + integer attention | 3.6260 | +0.41% | 97.05% | 0.0034 | 98.0% | 110 |
| w4 | int4/row all weights | 4.4485 | +23.18% | 77.29% | 0.2011 | 83.2% | 25 |
| w4m | int4/row all weights, MSE clip | 4.2662 | +18.13% | 79.51% | 0.1664 | 88.3% | 20 |
| w4g128 | int4/g128 all weights | 4.4535 | +23.32% | 77.14% | 0.2035 | 84.4% | 8 |
| w4g64 | int4/g64 all weights | 4.4196 | +22.38% | 77.38% | 0.1972 | 82.8% | 8 |
| w4g32 | int4/g32 all weights | 4.2696 | +18.23% | 79.63% | 0.1624 | 87.5% | 8 |
| w4-c8 | int4/row layers, int8/row cls | 4.2388 | +17.37% | 80.94% | 0.1544 | 87.5% | 27 |
| w4g64-c8 | int4/g64 layers, int8/row cls | 4.2102 | +16.58% | 81.08% | 0.1493 | 87.5% | 38 |
| w8-c4 | int8/row layers, int4/row cls | 3.7855 | +4.82% | 88.46% | 0.0458 | 88.7% | 38 |
| w8-c4g32 | int8/row layers, int4/g32 cls | 3.7495 | +3.83% | 89.44% | 0.0366 | 89.1% | 20 |
| w4q-c8 | int4/row GPTQ layers, int8/row cls | 4.0084 | +11.00% | 84.63% | 0.1047 | 88.7% | 20 |
| w4g64q-c8 | int4/g64 GPTQ layers, int8/row cls | 3.9925 | +10.56% | 84.84% | 0.1007 | 89.1% | 34 |
| w4g64q-c4g32q | int4/g64 GPTQ layers, int4/g32 GPTQ cls | 4.0983 | +13.48% | 82.23% | 0.1281 | 88.3% | 34 |
| w4g64q-c8-kv8-ia | w4g64q-c8 + int8 KV + integer attention | 4.0091 | +11.01% | 84.51% | 0.1044 | 89.5% | 38 |
| t-c8 | ternary absmean/tensor layers, int8/row cls | 986.1823 | +27208.08% | 5.26% | 5.6262 | 8.2% | 0 |
| w4m-c8 | int4/row MSE layers, int8/row cls | 4.0948 | +13.39% | 82.42% | 0.1280 | 88.7% | 20 |
| w4m-kv8-ia | w4m + int8 KV + integer attention | 4.2800 | +18.52% | 79.46% | 0.1694 | 90.6% | 20 |

#### stories15M (40960 tokens, window 256)

| variant | weights | ppl | Δppl | top-1 agree | KL nats/tok | greedy agree (256) | identical prefix |
|---|---|---:|---:|---:|---:|---:|---:|
| fp32 | float32 reference (run.c) | 2.6428 | +0.00% | 100.00% | 0.0000 | 100.0% | 256 |
| a8 | fp32 weights, int8 activations | 2.6516 | +0.33% | 97.52% | 0.0030 | 98.0% | 54 |
| w8 | int8/row all weights | 2.6531 | +0.39% | 97.29% | 0.0038 | 98.0% | 45 |
| w8-kv8 | w8 + int8 KV cache | 2.6548 | +0.45% | 97.31% | 0.0040 | 98.4% | 205 |
| w8-kv8-ia | w8 + int8 KV + integer attention | 2.6524 | +0.37% | 97.29% | 0.0044 | 98.0% | 34 |
| w4 | int4/row all weights | 3.6108 | +36.63% | 76.81% | 0.3102 | 75.4% | 18 |
| w4m | int4/row all weights, MSE clip | 3.7803 | +43.04% | 74.91% | 0.3602 | 78.1% | 19 |
| w4g128 | int4/g128 all weights | 3.3748 | +27.70% | 79.31% | 0.2438 | 78.5% | 19 |
| w4g64 | int4/g64 all weights | 3.2133 | +21.59% | 81.69% | 0.1916 | 79.7% | 19 |
| w4g32 | int4/g32 all weights | 3.1094 | +17.66% | 83.32% | 0.1570 | 81.6% | 19 |
| w4-c8 | int4/row layers, int8/row cls | 3.2721 | +23.81% | 80.88% | 0.2127 | 83.6% | 18 |
| w4g64-c8 | int4/g64 layers, int8/row cls | 3.0517 | +15.47% | 84.74% | 0.1394 | 84.0% | 19 |
| w8-c4 | int8/row layers, int4/row cls | 2.8561 | +8.07% | 88.04% | 0.0786 | 87.5% | 29 |
| w8-c4g32 | int8/row layers, int4/g32 cls | 2.7522 | +4.14% | 91.11% | 0.0397 | 93.8% | 24 |
| w4q-c8 | int4/row GPTQ layers, int8/row cls | 3.0454 | +15.24% | 84.44% | 0.1388 | 85.9% | 18 |
| w4g64q-c8 | int4/g64 GPTQ layers, int8/row cls | 2.9160 | +10.34% | 86.89% | 0.0994 | 87.5% | 22 |
| w4g64q-c4g32q | int4/g64 GPTQ layers, int4/g32 GPTQ cls | 3.0178 | +14.19% | 84.66% | 0.1335 | 88.7% | 22 |
| w4g64q-c8-kv8-ia | w4g64q-c8 + int8 KV + integer attention | 2.9157 | +10.33% | 87.04% | 0.0996 | 89.8% | 22 |
| t-c8 | ternary absmean/tensor layers, int8/row cls | 26159.2743 | +989742.69% | 0.49% | 9.1560 | 0.8% | 0 |
| w4m-c8 | int4/row MSE layers, int8/row cls | 3.4588 | +30.88% | 78.43% | 0.2704 | 80.5% | 21 |
| w4m-kv8-ia | w4m + int8 KV + integer attention | 3.7985 | +43.73% | 74.92% | 0.3637 | 77.0% | 19 |

#### stories42M (40960 tokens, window 256)

| variant | weights | ppl | Δppl | top-1 agree | KL nats/tok | greedy agree (256) | identical prefix |
|---|---|---:|---:|---:|---:|---:|---:|
| fp32 | float32 reference (run.c) | 2.3006 | +0.00% | 100.00% | 0.0000 | 100.0% | 256 |
| a8 | fp32 weights, int8 activations | 2.3088 | +0.36% | 97.67% | 0.0034 | 97.3% | 51 |
| w8 | int8/row all weights | 2.3105 | +0.43% | 97.47% | 0.0039 | 98.8% | 51 |
| w8-kv8 | w8 + int8 KV cache | 2.3098 | +0.40% | 97.44% | 0.0040 | 98.0% | 51 |
| w8-kv8-ia | w8 + int8 KV + integer attention | 2.3103 | +0.42% | 97.39% | 0.0042 | 98.8% | 41 |
| w4 | int4/row all weights | 2.6581 | +15.54% | 85.10% | 0.1431 | 90.6% | 18 |
| w4m | int4/row all weights, MSE clip | 3.1279 | +35.96% | 78.40% | 0.3086 | 86.7% | 29 |
| w4g128 | int4/g128 all weights | 2.5456 | +10.65% | 87.69% | 0.0971 | 90.2% | 24 |
| w4g64 | int4/g64 all weights | 2.4949 | +8.45% | 88.90% | 0.0795 | 92.6% | 18 |
| w4g32 | int4/g32 all weights | 2.4546 | +6.70% | 89.93% | 0.0643 | 92.6% | 19 |
| w4-c8 | int4/row layers, int8/row cls | 2.5869 | +12.45% | 86.79% | 0.1159 | 89.5% | 18 |
| w4g64-c8 | int4/g64 layers, int8/row cls | 2.4613 | +6.99% | 90.07% | 0.0657 | 96.9% | 34 |
| w8-c4 | int8/row layers, int4/row cls | 2.3606 | +2.61% | 93.38% | 0.0255 | 96.1% | 63 |
| w8-c4g32 | int8/row layers, int4/g32 cls | 2.3357 | +1.53% | 94.92% | 0.0147 | 96.9% | 18 |
| w4q-c8 | int4/row GPTQ layers, int8/row cls | 2.4994 | +8.64% | 89.12% | 0.0813 | 91.4% | 33 |
| w4g64q-c8 | int4/g64 GPTQ layers, int8/row cls | 2.4265 | +5.47% | 91.53% | 0.0495 | 93.4% | 18 |
| w4g64q-c4g32q | int4/g64 GPTQ layers, int4/g32 GPTQ cls | 2.4527 | +6.61% | 90.71% | 0.0595 | 91.8% | 18 |
| w4g64q-c8-kv8-ia | w4g64q-c8 + int8 KV + integer attention | 2.4274 | +5.51% | 91.49% | 0.0498 | 92.6% | 18 |
| t-c8 | ternary absmean/tensor layers, int8/row cls | 3749.5579 | +162885.13% | 2.23% | 7.3750 | 1.2% | 2 |
| w4m-c8 | int4/row MSE layers, int8/row cls | 2.9726 | +29.21% | 80.58% | 0.2570 | 88.3% | 32 |
| w4m-kv8-ia | w4m + int8 KV + integer attention | 3.1221 | +35.71% | 78.56% | 0.3074 | 87.1% | 29 |

#### stories110M (40960 tokens, window 256)

| variant | weights | ppl | Δppl | top-1 agree | KL nats/tok | greedy agree (256) | identical prefix |
|---|---|---:|---:|---:|---:|---:|---:|
| fp32 | float32 reference (run.c) | 2.0793 | +0.00% | 100.00% | 0.0000 | 100.0% | 256 |
| a8 | fp32 weights, int8 activations | 2.0817 | +0.11% | 98.66% | 0.0011 | 98.0% | 72 |
| w8 | int8/row all weights | 2.0819 | +0.13% | 98.70% | 0.0012 | 98.8% | 33 |
| w8-kv8 | w8 + int8 KV cache | 2.0824 | +0.15% | 98.55% | 0.0012 | 98.0% | 33 |
| w8-kv8-ia | w8 + int8 KV + integer attention | 2.0828 | +0.17% | 98.53% | 0.0013 | 98.8% | 33 |
| w4 | int4/row all weights | 2.2090 | +6.24% | 92.13% | 0.0607 | 89.8% | 33 |
| w4m | int4/row all weights, MSE clip | 2.1694 | +4.33% | 92.65% | 0.0434 | 92.6% | 18 |
| w4g128 | int4/g128 all weights | 2.1420 | +3.01% | 93.52% | 0.0283 | 93.8% | 18 |
| w4g64 | int4/g64 all weights | 2.1316 | +2.52% | 94.09% | 0.0234 | 95.3% | 33 |
| w4g32 | int4/g32 all weights | 2.1208 | +1.99% | 94.75% | 0.0187 | 96.5% | 57 |
| w4-c8 | int4/row layers, int8/row cls | 2.1440 | +3.11% | 93.41% | 0.0313 | 91.8% | 18 |
| w4g64-c8 | int4/g64 layers, int8/row cls | 2.1149 | +1.71% | 95.34% | 0.0167 | 92.6% | 33 |
| w8-c4 | int8/row layers, int4/row cls | 2.1374 | +2.79% | 95.24% | 0.0270 | 91.8% | 29 |
| w8-c4g32 | int8/row layers, int4/g32 cls | 2.0949 | +0.75% | 96.70% | 0.0064 | 96.1% | 57 |
| w4q-c8 | int4/row GPTQ layers, int8/row cls | 2.1320 | +2.53% | 94.04% | 0.0252 | 92.6% | 18 |
| w4g64q-c8 | int4/g64 GPTQ layers, int8/row cls | 2.1078 | +1.37% | 95.68% | 0.0138 | 94.5% | 97 |
| w4g64q-c4g32q | int4/g64 GPTQ layers, int4/g32 GPTQ cls | 2.1204 | +1.98% | 94.80% | 0.0180 | 94.5% | 57 |
| w4g64q-c8-kv8-ia | w4g64q-c8 + int8 KV + integer attention | 2.1100 | +1.48% | 95.62% | 0.0138 | 93.4% | 99 |
| t-c8 | ternary absmean/tensor layers, int8/row cls | 378.0214 | +18079.95% | 9.56% | 5.1973 | 12.9% | 0 |

### Reading the tables

* **int8 is free at every size**: all-int8 (`w8`) costs +0.2-0.4%, and int8 KV
  plus integer attention add at most 0.1% more. Most of that small cost is the
  per-token activation quantizer (`a8` alone: +0.1 / +0.3 / +0.4%); int8/row
  weights add only about 0.05%.
* **int4 sensitivity falls with model size**. RTN int4/row is
  +23% / +37% / +16% / +6.2% for 260K / 15M / 42M / 110M, and groups help
  monotonically (42M: g128 +10.7%, g64 +8.5%, g32 +6.7%). For stories260K, groups
  of 64 or 128 are the same as per-row for the 64-wide matrices.
* **The classifier/embedding table is the most fragile tensor.** int8 layers with
  an int4/row classifier (`w8-c4`) cost +4.8% / +8.1% / +2.6% / +2.8%;
  int4/g32 for the classifier halves that (`w8-c4g32`).
* **GPTQ is worth about a third of the int4 damage** (15M: int4/g64 layers +
  int8 classifier goes from +15.5% to +10.3%). It changes only offline tooling,
  not the hardware format.
* **MSE-clipped scales are unreliable**: better than absmax for 260K and 110M
  (+18% vs +23%, +4.3% vs +6.2%), much worse for 15M and 42M (+43% vs +37%,
  +36% vs +16%). Weight-space error is the wrong objective; GPTQ is consistently better.
* **The chip's per-row formats**: GPTQ int4/row layers + int8 classifier
  (`w4q-c8`) is +11% / +15% / +8.6% / +2.5%. Per-group scales would buy another
  third (`w4g64q-c8`), at the cost of a scale multiply every G MACs.
* **Ternary post-training quantization is unusable** (ppl 986 / 26,159 / 3,750 / 378).

## 4. Sizes: bytes per token and the 8 MiB question (`sizes.py`)

Rules: bytes/token = all layer matrices + the classifier + one embedding row +
norms (fp16), including the scales as fp32 words, as in the chip's image (int8 1 B,
int4 0.5 B, ternary 2 bits). Storage = layers + embedding table (once when tied)
+ norms + an **int8 KV cache for 256 positions** plus an fp32 scale per
(position, head). `sizes.py --fp16-scales` gives the 2-byte-scale variant. Fits = storage <= 8 MiB =
8,388,608 B. Streaming time = bytes/token / 0.78 MB/s (the measured link).

### Parameter counts

| model | layers x dim | layer matmul params | classifier = embedding (V x dim) | cls share |
|---|---|---:|---:|---:|
| stories260K | 5 x 64 | 226,560 | 32,768 (512 x 64) | 13% |
| stories15M | 6 x 288 | 5,971,968 | 9,216,000 (32000 x 288) | 61% |
| stories42M | 8 x 512 | 25,296,896 | 16,384,000 (32000 x 512) | 39% |
| stories110M | 12 x 768 | 84,934,656 | 24,576,000 (32000 x 768) | 22% |
| bitnet_b1_58-large | 24 x 1536 | 679,477,248 | 49,155,072 (32002 x 1536) | 7% |
| bitnet_b1_58-xl | 24 x 2048 | 1,207,762,944 | 65,540,096 (32002 x 2048) | 5% |
| bitnet_b1_58-3B | 26 x 3200 | 3,221,504,000 | 102,406,400 (32002 x 3200) | 3% |
| bitnet-b1.58-2B-4T | 30 x 2560 | 2,084,044,800 | 328,335,360 (128256 x 2560) | 14% |

### llama2.c models: bytes/token and 8 MiB fit (int8 KV cache, 256 positions, fp32 scales)

| model | variant | layers MB | classifier MB | **bytes/token MB** | KV MB | storage MB | fits 8 MiB | stream s/tok |
|---|---|---:|---:|---:|---:|---:|:-:|---:|
| stories260K | fp32 | 0.906 | 0.131 | **1.039** | 0.123 | 1.162 | yes | 1.33 |
| stories260K | w8 | 0.239 | 0.035 | **0.275** | 0.123 | 0.398 | yes | 0.35 |
| stories260K | w4 / w4m | 0.125 | 0.018 | **0.145** | 0.123 | 0.268 | yes | 0.19 |
| stories260K | w4g128 | 0.127 | 0.018 | **0.146** | 0.123 | 0.269 | yes | 0.19 |
| stories260K | w4g64 | 0.128 | 0.018 | **0.148** | 0.123 | 0.271 | yes | 0.19 |
| stories260K | w4g32 | 0.142 | 0.020 | **0.164** | 0.123 | 0.287 | yes | 0.21 |
| stories260K | w4-c8 / w4m-c8 | 0.125 | 0.035 | **0.162** | 0.123 | 0.284 | yes | 0.21 |
| stories260K | w4g64-c8 | 0.128 | 0.035 | **0.164** | 0.123 | 0.287 | yes | 0.21 |
| stories260K | w8-c4 | 0.239 | 0.018 | **0.258** | 0.123 | 0.381 | yes | 0.33 |
| stories260K | w4-c4g32 | 0.125 | 0.020 | **0.147** | 0.123 | 0.270 | yes | 0.19 |
| stories260K | t-c8 | 0.057 | 0.035 | **0.093** | 0.123 | 0.216 | yes | 0.12 |
| stories15M | fp32 | 23.9 | 36.9 | **60.8** | 0.958 | 61.7 | no | 77.90 |
| stories15M | w8 | 6.043 | 9.344 | **15.4** | 0.958 | 16.4 | no | 19.74 |
| stories15M | w4 / w4m | 3.057 | 4.736 | **7.801** | 0.958 | 8.759 | no | 10.00 |
| stories15M | w4g128 | 3.221 | 4.992 | **8.221** | 0.958 | 9.179 | no | 10.54 |
| stories15M | w4g64 | 3.391 | 5.248 | **8.647** | 0.958 | 9.605 | no | 11.09 |
| stories15M | w4g32 | 3.732 | 5.760 | **9.500** | 0.958 | 10.5 | no | 12.18 |
| stories15M | w4-c8 / w4m-c8 | 3.057 | 9.344 | **12.4** | 0.958 | 13.4 | no | 15.91 |
| stories15M | w4g64-c8 | 3.391 | 9.344 | **12.7** | 0.958 | 13.7 | no | 16.34 |
| stories15M | w8-c4 | 6.043 | 4.736 | **10.8** | 0.958 | 11.7 | no | 13.83 |
| stories15M | w4-c4g32 | 3.057 | 5.760 | **8.825** | 0.958 | 9.783 | no | 11.31 |
| stories15M | t-c8 | 1.493 | 9.344 | **10.8** | 0.958 | 11.8 | no | 13.90 |
| stories42M | fp32 | 101.2 | 65.5 | **166.7** | 2.228 | 169.0 | no | 213.77 |
| stories42M | w8 | 25.5 | 16.5 | **42.0** | 2.228 | 44.2 | no | 53.84 |
| stories42M | w4 / w4m | 12.8 | 8.320 | **21.2** | 2.228 | 23.4 | no | 27.12 |
| stories42M | w4g128 | 13.4 | 8.704 | **22.2** | 2.228 | 24.4 | no | 28.42 |
| stories42M | w4g64 | 14.2 | 9.216 | **23.5** | 2.228 | 25.7 | no | 30.09 |
| stories42M | w4g32 | 15.8 | 10.2 | **26.1** | 2.228 | 28.3 | no | 33.42 |
| stories42M | w4-c8 / w4m-c8 | 12.8 | 16.5 | **29.3** | 2.228 | 31.6 | no | 37.63 |
| stories42M | w4g64-c8 | 14.2 | 16.5 | **30.8** | 2.228 | 33.0 | no | 39.45 |
| stories42M | w8-c4 | 25.5 | 8.320 | **33.8** | 2.228 | 36.0 | no | 43.34 |
| stories42M | w4-c4g32 | 12.8 | 10.2 | **23.1** | 2.228 | 25.3 | no | 29.58 |
| stories42M | t-c8 | 6.324 | 16.5 | **22.9** | 2.228 | 25.1 | no | 29.30 |
| stories110M | fp32 | 339.7 | 98.3 | **438.1** | 5.014 | 443.1 | no | 561.65 |
| stories110M | w8 | 85.3 | 24.7 | **110.1** | 5.014 | 115.1 | no | 141.10 |
| stories110M | w4 / w4m | 42.8 | 12.4 | **55.3** | 5.014 | 60.3 | no | 70.90 |
| stories110M | w4g128 | 45.1 | 13.1 | **58.2** | 5.014 | 63.2 | no | 74.64 |
| stories110M | w4g64 | 47.8 | 13.8 | **61.6** | 5.014 | 66.7 | no | 79.02 |
| stories110M | w4g32 | 53.1 | 15.4 | **68.5** | 5.014 | 73.5 | no | 87.80 |
| stories110M | w4-c8 / w4m-c8 | 42.8 | 24.7 | **67.6** | 5.014 | 72.6 | no | 86.66 |
| stories110M | w4g64-c8 | 47.8 | 24.7 | **72.5** | 5.014 | 77.5 | no | 92.97 |
| stories110M | w8-c4 | 85.3 | 12.4 | **97.8** | 5.014 | 102.8 | no | 125.35 |
| stories110M | w4-c4g32 | 42.8 | 15.4 | **58.2** | 5.014 | 63.3 | no | 74.68 |
| stories110M | t-c8 | 21.2 | 24.7 | **46.0** | 5.014 | 51.0 | no | 58.95 |

### BitNet models (ternary layer weights; 2-bit packing, 1.6-bit in brackets)

| model | variant | ternary layers MB | head MB | **bytes/token MB** | KV MB (256) | stream s/tok |
|---|---|---:|---:|---:|---:|---:|
| bitnet_b1_58-large | ternary + fp16 head | 169.9 (135.9) | 98.3 | **268.6** (234.6) | 19.7 | 344 (301) |
| bitnet_b1_58-large | ternary + int8 head | 169.9 (135.9) | 49.3 | **219.6** (185.6) | 19.7 | 282 (238) |
| bitnet_b1_58-large | ternary + int4/row head (chip) | 169.9 (135.9) | 24.7 | **195.0** (161.0) | 19.7 | 250 (206) |
| bitnet_b1_58-xl | ternary + fp16 head | 301.9 (241.6) | 131.1 | **433.6** (373.2) | 26.7 | 556 (478) |
| bitnet_b1_58-xl | ternary + int8 head | 301.9 (241.6) | 65.7 | **368.2** (307.8) | 26.7 | 472 (395) |
| bitnet_b1_58-xl | ternary + int4/row head (chip) | 301.9 (241.6) | 32.9 | **335.4** (275.0) | 26.7 | 430 (353) |
| bitnet_b1_58-3B | ternary + fp16 head | 805.4 (644.3) | 204.8 | **1011.2** (850.1) | 44.3 | 1296 (1090) |
| bitnet_b1_58-3B | ternary + int8 head | 805.4 (644.3) | 102.5 | **908.9** (747.8) | 44.3 | 1165 (959) |
| bitnet_b1_58-3B | ternary + int4/row head (chip) | 805.4 (644.3) | 51.3 | **857.7** (696.6) | 44.3 | 1100 (893) |
| bitnet-b1.58-2B-4T | ternary + fp16 head | 521.0 (416.8) | 656.7 | **1178.6** (1074.4) | 10.1 | 1511 (1377) |
| bitnet-b1.58-2B-4T | ternary + int8 head | 521.0 (416.8) | 328.8 | **850.7** (746.5) | 10.1 | 1091 (957) |
| bitnet-b1.58-2B-4T | ternary + int4/row head (chip) | 521.0 (416.8) | 164.7 | **686.6** (582.4) | 10.1 | 880 (747) |

Reading the table: **only stories260K fits** with the full vocabulary.
stories15M is 8.76 MB at int4 everywhere, over the 8.39 MB budget, because its
32000 x 288 classifier is 61% of the weights. Everything else is streamed, and
then bytes/token sets the speed: 0.78 MB/s means stories15M at int8 takes
about 20 s/token and stories110M at int4 about 70 s/token. The fp32 scale words
add 2.8% to int4/row (K=288) and 1.4% to int8/row. Per-group fp32 scales would add
6.25% (g128) to 25% (g32) to int4, half that with fp16 scales.

### Vocabulary pruning (surprise #2: the classifier is most of stories15M)

The 32000-token Llama-2 vocabulary is mostly unused by TinyStories. The first
train shard (530k stories, 129 M tokens) touches only **13,232** distinct ids,
and the whole validation set only 8,246. Keeping the K most frequent ids
(by train count) for the classifier rows and the tied embedding rows shrinks
the dominant tensor 4-8x. The kept rows quantize exactly as before, since
scales are per row. On the 40,960-position slice (`vocab_prune.py stories15M
--variant w8`, int8 weights):

| kept ids K | train coverage | valid OOV | ppl full softmax | ppl pruned softmax | top-1 = full | w8+c8 MB (fits) | w8+c4 MB (fits) | w4+c8 MB (fits) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 96.5123% | 3.6915% | 2.5680 | 2.5312 | 98.12% | 7.61 (yes) | 7.31 (yes) | 4.62 (yes) |
| 3072 | 98.7143% | 1.4398% | 2.6224 | 2.6086 | 99.38% | 7.91 (yes) | 7.46 (yes) | 4.92 (yes) |
| 4096 | 99.5256% | 0.6132% | 2.6402 | 2.6362 | 99.78% | 8.21 (yes) | 7.62 (yes) | 5.22 (yes) |
| 5000 | 99.7775% | 0.3577% | 2.6458 | 2.6441 | 99.91% | 8.47 (no) | 7.75 (yes) | 5.48 (yes) |
| 6144 | 99.9052% | 0.2304% | 2.6480 | 2.6474 | 100.00% | 8.80 (no) | 7.92 (yes) | 5.82 (yes) |
| 8192 | 99.9763% | 0.1612% | 2.6517 | 2.6514 | 100.00% | 9.40 (no) | 8.22 (yes) | 6.42 (yes) |
| 12288 | 99.9993% | 0.1372% | 2.6523 | 2.6522 | 100.00% | 10.60 (no) | 8.83 (no) | 7.61 (yes) |
| 16384 | 100.0000% | 0.0208% | 2.6523 | 2.6522 | 100.00% | 11.79 (no) | 9.43 (no) | 8.81 (no) |
| 32000 | 100.0000% | 0.0000% | 2.6531 | 2.6531 | 100.00% | 16.35 (no) | 11.75 (no) | 13.37 (no) |

Both ppl columns are over the in-vocabulary targets only, which is why they fall
as K shrinks. Compare them with each other: renormalizing the softmax over the
kept ids never hurts the kept tokens. The cost of pruning is the OOV column.
`valid OOV` is over the full 5.07 M-token validation set. Pruned tokens can
never be generated, but in greedy decoding the argmax is never a pruned token
for K >= 6144 (100.00%) and only 0.2% of positions differ at K=4096.
Prompts must use kept tokens; the host can re-encode or reject. **With K=4096
every weight can stay int8 and stories15M fits (8.21 MB; K up to about 4500 fits),**
whereas with the full vocabulary not even all-int4 fits (8.76 MB). The size
columns use the chip's per-row formats with fp32 scale words; `c4` is the
int4/row classifier (+8% ppl for 15M, table above). The same check on stories42M
(`vocab_prune.py stories42M --variant w4g64q-c8`) gives the same coverage, and
at K=8192 ppl 2.4244 pruned versus 2.4265 full with 100% argmax agreement.
For the streamed models, pruning therefore cuts the classifier's bytes/token
by 4x for free.

## 5. BitNet b1.58 (`bitnet.py`)

### Repos and file formats

| repo (pinned) | files | weights on disk | params |
|---|---|---|---:|
| `1bitLLM/bitnet_b1_58-large` @ `85d0471` | `model.safetensors` | 2.92 GB, **fp32 master weights** (290 tensors) | 728.8 M |
| `1bitLLM/bitnet_b1_58-xl` @ `f99799f` | 2 safetensors shards | 5.09 GB fp32 | 1273.6 M |
| `1bitLLM/bitnet_b1_58-3B` @ `af89e31` | 3 safetensors shards | 13.30 GB fp32 | 3324.4 M |
| `microsoft/bitnet-b1.58-2B-4T` @ `04c3b9a` | `model.safetensors` | 1.18 GB: **packed** U8 ternary (521.0 MB, 210 tensors) + BF16 (embedding 656.7 MB, norms, 1 scale/tensor) | 2412.8 M |

The 1bitLLM repos ship their own modeling code (`modeling_bitnet.py`,
`utils_quant.py`, `tokenization_bitnet.py`; read here, never executed). Their
checkpoints hold full-precision master weights, and ternarization happens at
every forward. There is no `lm_head.weight`: it is tied to `embed_tokens`.

### Architectures

| | large | xl | 3B | 2B-4T |
|---|---|---|---|---|
| hidden / layers | 1536 / 24 | 2048 / 24 | 3200 / 26 | 2560 / 30 |
| heads / kv heads / head_dim | 16 / 16 / 96 | 32 / 32 / 64 | 32 / 32 / **100** | 20 / **5** (GQA) / 128 |
| ffn (intermediate) | 4096 | **5460** | 8640 | 6912 |
| vocab / tokenizer | 32002: Llama-2 SentencePiece (`tokenizer.model` byte-identical to llama2.c's) + `<pad>`, `</line>` | same | same | 128256: Llama-3 BPE |
| FFN activation | SwiGLU (`silu(gate) * up`) | SwiGLU | SwiGLU | **ReLU²** GLU (`relu(gate)^2 * up`) |
| norms (RMSNorm, eps 1e-5, weight only) | input, post-attn, final + **subln**: `inner_attn_ln` (width hidden, before o_proj) and `ffn_layernorm` (width ffn, before down_proj) | same | same | same placement: `attn_sub_norm`, `ffn_sub_norm` |
| RoPE | HF rotate_half, theta 1e4, `inv_freq` **stored fp16-rounded** | same | same | theta 5e5 |
| context | 2048 | 2048 | 2048 | 4096 |
| embeddings | tied, lm_head full precision | tied | tied | tied (bf16) |
| weights | absmean ternary **per tensor**, computed from fp32 master weights at each forward | same | same | offline ternary, packed 2 bits, one bf16 `weight_scale` per tensor |
| activations | per-token absmax int8 before **every** BitLinear (incl. o_proj and down_proj inputs) | same | same | same |

BitLinear (utils_quant.py), exactly what `bitnet.py` computes with an exact
int32 accumulator:

    s_w = 1 / max(mean|W|, 1e-5)       q_w = clip(round(W * s_w), -1, 1)      (per tensor)
    s_x = 127 / max(max|x|, 1e-5)      q_x = clip(round(x * s_x), -128, 127)  (per token)
    y   = (q_x @ q_w^T) / (s_x * s_w)

This is the planned FPGA datapath as is: int8 x ternary products with
`|acc| <= 127*K < 2^24` (also exact in fp32), then one multiply by
`mean|W| * max|x|/127`. Attention (q.k, softmax, att.V) is not quantized in the
model, and neither are the embedding or lm_head. The authors' eval runs fp16 weights and
activations, so their numbers include fp16 rounding that the exact reference does not have.

**2B-4T packing** (transformers 5.24.1 `integrations/bitnet.py`, read):
tensor `(out/4, in)` uint8; packed row r, bits 2i+1..2i holds unpacked row
`i*out/4 + r`; value = code - 1 (codes 0/1/2 = -1/0/+1, 3 unused). The config
selects `AutoBitLinear` (offline): `y = linear(ActQuant(x), W_ternary) *
weight_scale`, so **weight_scale multiplies** (layer-0 values 0.96-2.30). The
same file's other class, `BitLinear`, *divides* by `weight_scale`. A
2B-4T reference must follow the AutoBitLinear convention; check it with a greedy
decode first. On a sampled packed row, 65% of the trits are 0.

### Exact ternary bytes per token

| model | ternary weights | 2-bit packed | 5 trits/byte (1.6 b) | head fp16 / int8 | KV int8 per position | bytes/token, 2-bit + int8 head | at 0.78 MB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| large | 679,477,248 | 169,869,312 B | 135,895,450 B | 98.3 / 49.2 MB | 72 KiB | 219.5 MB | 281 s |
| xl | 1,207,762,944 | 301,940,736 B | 241,552,589 B | 131.1 / 65.6 MB | 96 KiB | 368.1 MB | 472 s |
| 3B | 3,221,504,000 | 805,376,000 B | 644,300,800 B | 204.8 / 102.5 MB | 162.5 KiB | 908.8 MB | 1165 s |
| 2B-4T | 2,084,044,800 | 521,011,200 B (= its file) | 416,808,960 B | 656.7 / 328.6 MB | 37.5 KiB | 850.5 MB | 1090 s |

(2-bit column plus fp16 per-tensor scales; full breakdown in section 4.) The
weights are 37% zeros in bitnet_b1_58-large (q/k 43%, others 35%; per-tensor
absmean 0.04-0.09). The trit entropy is still about 1.58 bits, so zeros help
MAC skipping, not bandwidth. **None of these fit on the board or stream
usefully:** the cheapest, large, is about 4-5 minutes per token over the link.

### Numpy reference results

`bitnet.py` reads the fp32 master weights, ternarizes each projection exactly
as `utils_quant.weight_quant` does, and runs every BitLinear as int8 x ternary
with exact integer accumulation. Tokenization is sentencepiece on the repo's
`tokenizer.model`; it is identical to the repo's `tokenizer.json` on all 2,891
wikitext-2 test lines and 2,000 C4 docs. Packing follows the authors'
`eval_utils.get_test_dataset`: each line is tokenized plus EOS, then greedily packed
into `[BOS, ...]` docs of at most 2048 tokens.

Greedy decoding from "The capital of France is":
large *"Paris. It is the largest city in the country and the second largest in
Europe. It is also the most populous city in the world."*; 3B *"Paris. It is
the largest city in France and the capital of the country. It is the most
populous city in"*. The 3B loads in 45 s with the streaming per-tensor loader,
holding about 3.6 GB: int8 ternary plus an fp32 embedding.

| model | eval | tokens | ppl |
|---|---|---:|---:|
| large | wikitext-2 test, first 40 packed docs | 77,097 | **13.97** |
| large | C4 validation shard 0, first 40 packed docs | 68,596 | **11.59** |
| large | mean of the two (what the authors' `eval_ppl.py` prints as "Avg PPL") | | **12.78** |
| large | README "BitNet b1.58 700M (reproduced)" PPL (fp16, full sets) | | 12.78 |
| large | TinyStories slice (the same 40,960 tokens as section 3) | 40,960 | 14.50 |
| 3B | wikitext-2 test, first 8 packed docs | 15,216 | **9.44** |
| large | the same 8 docs | 15,216 | 12.70 |
| large | TinyStories slice with BOS prepended to each window | 41,120 | 8.03 |
| 3B | TinyStories, first 40 windows with BOS prepended | 10,280 | **6.44** |
| large | the same 40 windows with BOS prepended | 10,280 | 8.32 |

The mean of our two 40-doc subsets equals the README's 12.78 to the printed
precision. Part of that is luck with the subsets, but it confirms the
architecture, the quantizer and the stored fp16 RoPE table. On equal slices 3B
beats large on both wikitext-2 and TinyStories.

**BOS at position 0 is mandatory (attention sink).** Our TinyStories windows
start mid-story without BOS, which is fine for the llama2.c models (trained on
random chunks) but not for these. Per-position loss on 8 windows, without BOS:

| target tokens | n | large ppl | 3B ppl |
|---|---:|---:|---:|
| before the first story boundary in the window (no BOS seen yet) | 823 | 40.3 | **323.7** |
| <= 8 tokens after a mid-window BOS | 88 | 9.6 | 8.9 |
| the rest (after a BOS) | 1127 | 5.75 | 4.95 |
| the BOS itself as target | 10 | 2.7e11 | 4.1e7 |

Once a BOS has been seen, 3B is better than large. Before it, 3B is 8x worse.
Replacing the separators with EOS (their packing) is worse still: large 16.9,
3B 98 on the same windows. For the board, every context must start with BOS,
and a sliding or reset KV window must keep BOS at position 0.

Hardware-relevant variants (large, TinyStories slice, 40,960 tokens):

| variant | ppl | Δ |
|---|---:|---:|
| reference (exact BitLinear, fp32 lm_head) | 14.501 | |
| int8 KV cache (per position/head) | 14.508 | +0.05% |
| lm_head int8/row (int8 activations into it; embedding lookup stays fp32) | 14.515 | +0.09% |
| lm_head int4/row (the chip's format) | 14.773 | +1.87% |
| lm_head int4/g64 | 14.643 | +0.98% |
| master weights rounded to fp16 before ternarization (as the authors' fp16 eval) | 14.501 | 0 (identical) |

So the board can keep the KV cache and the classifier in int8 at no cost. The
chip's int4/row head costs +1.9% and saves 24.6 MB/token (219.6 to 195.0 MB,
282 to 250 s/token). The ternary layers are exact by construction. The
"fp32" checkpoint holds upcast fp16 values (every tensor round-trips through
fp16 exactly), so it is really a 1.46 GB fp16 model stored as 2.9 GB. The
authors' fp16 evaluation therefore sees the very same ternary weights.

## 6. Reproduce

```sh
# python 3.14 venv at llm/.venv with numpy, safetensors, huggingface_hub, sentencepiece;
# extra for wikitext parquet (and the tokenizer.json cross-check):
llm/.venv/bin/pip install pyarrow tokenizers

# data (pinned revisions; everything under llm/models/cache/)
llm/.venv/bin/python llm/models/fetch.py tinyllamas tokenizer tinystories tinystories-train llama2c-src
llm/.venv/bin/python llm/models/fetch.py bitnet-meta bitnet-large wikitext c4
llm/.venv/bin/python llm/models/fetch.py bitnet-3b            # 13.3 GB, optional

# 1. reference vs run.c (builds llm/models/cache/build/{run,runc_dump} with clang)
llm/.venv/bin/python llm/models/verify_llama2c.py --models stories260K stories15M stories42M stories110M --steps 256
llm/.venv/bin/python llm/models/test_quant.py                                     # contract self-checks
llm/.venv/bin/python llm/models/llama2c.py stories15M -i "Once upon a time"       # greedy text (fp32)
llm/.venv/bin/python llm/models/llama2c.py stories15M --quant w8-kv8-ia --tokens  # golden ids, quantized

# 2. accuracy study (results merge into llm/models/cache/results/<model>.json)
llm/.venv/bin/python llm/models/eval_ppl.py stories260K stories15M stories42M stories110M
llm/.venv/bin/python llm/models/eval_ppl.py stories15M --variants w4m-c8 w4m-kv8-ia   # optional MSE rows
llm/.venv/bin/python llm/models/eval_ppl.py --report

# 3. sizes and vocabulary pruning
llm/.venv/bin/python llm/models/sizes.py
llm/.venv/bin/python llm/models/vocab_prune.py stories15M --variant w8
llm/.venv/bin/python llm/models/vocab_prune.py stories42M --variant w4g64q-c8

# 4. BitNet
llm/.venv/bin/python llm/models/bitnet.py large --generate "The capital of France is"
llm/.venv/bin/python llm/models/bitnet.py large --ppl tinystories --ts-windows 160
llm/.venv/bin/python llm/models/bitnet.py large --ppl wikitext2 --max-seqs 40
llm/.venv/bin/python llm/models/bitnet.py large --ppl c4 --max-seqs 40
llm/.venv/bin/python llm/models/bitnet.py large --ppl tinystories --ts-windows 160 --lm-head int4   # chip head; also int8, int4g64, --kv8, --master-dtype float16
llm/.venv/bin/python llm/models/bitnet.py large --ppl tinystories --ts-windows 160 --ts-bos        # BOS-prefixed windows
llm/.venv/bin/python llm/models/bitnet.py large --stats                       # ternary zero fractions / scales
llm/.venv/bin/python llm/models/bitnet.py 3B --generate "The capital of France is" --steps 24 \
    --ppl tinystories wikitext2 --ts-windows 40 --max-seqs 8                  # --max-seqs caps every dataset
llm/.venv/bin/python llm/models/bitnet.py 3B --ppl tinystories --ts-windows 40 --ts-bos   # ~3.6 GB resident
```

Runtimes on the M4 (numpy + Accelerate, shared with other jobs): verify ~2 min;
eval_ppl ~2 min (260K), ~16 min (15M), ~30 min (42M), ~62 min (110M, 19 variants);
BitNet-large ~25 s load, ~1 s per 256-token window, ~20-35 s per 2048-token doc.

## 7. Surprises and notes

1. **Requantization makes the pipeline discontinuous** (section 2). Floating-point
   differences of 1e-7 flip int8 LSBs, and a flip in a 64-wide model shifts
   later logits by about 1% of their range. Golden vectors should be per op (int32
   accumulators exact, given the same int8 inputs), not end to end bit-exact.
2. **The classifier is the model** for the small checkpoints: 61% of stories15M,
   39% of 42M. TinyStories touches only 13k of the 32k Llama-2 tokens, so pruning
   to 4096 rows is almost free and is what makes stories15M fit at int8.
3. **int4 round-to-nearest is a cliff for these tiny models**: +37% ppl for
   stories15M at int4/row, while int8 is +0.4%. The text stays fluent (the w4 sample
   is a different but coherent story), so it is a different model, not a broken
   one. Groups help (g128 +28%, g64 +22%, g32 +18%) and GPTQ helps more
   (int4/g64 GPTQ layers + int8 classifier +10%). Most of the int4 damage is in
   the layers, but the **tied embedding/classifier is the hardest single tensor**.
   Its rows are heavy-tailed: relative error is 0.36 at int4/row versus 0.13 for
   layer matrices, and 0.020 at int8 versus 0.007.
4. **MSE-optimal clipping is a coin flip**: it hurt int4 on stories15M (+43% vs +37%)
   and stories42M (+36% vs +16%) but helped 260K and 110M. Minimizing
   weight-space error clips outliers that sometimes matter; the activation-aware
   objective (GPTQ) helps every model.
5. **Post-training ternary is useless** on models not trained for it: ppl 986
   (260K) and 26,159 (15M); the 15M greedy output is "danger danger danger ...".
   Ternary needs QAT models like BitNet.
6. **int8 is near lossless everywhere**: weights, activations, the KV cache and
   integer attention together cost +0.4% ppl on 260K/15M, about the same
   as int8 activations alone.
7. **Top-1 agreement with fp32 is only about 97% even at int8**: TinyStories
   distributions have many near-ties, so greedy text from a quantized model
   diverges from fp32 after tens to hundreds of tokens while staying just as good.
   The hardware acceptance test must compare against the *quantized* reference
   (`llama2c.py` with the same `QuantConfig`), not against fp32 run.c.
8. **Only stories260K fits on the board with the full vocabulary.** stories15M
   at int4 everywhere is 8.76 MB against 8.39 MB (fp32 scale words); with
   vocabulary pruning it fits at int8.
9. **BitNet's RoPE table is fp16-rounded**: `rotary_emb.inv_freq` is a persistent
   buffer holding 1/theta^(2j/d) rounded to fp16 (rel. error up to 4e-4), and
   that is what HF loads and what the model was trained with. Use the stored
   table, not freshly computed frequencies.
10. **BitNet-large is much worse than the tiny models on TinyStories** (ppl
    14.5 vs 2.64 for stories15M on the same tokens and tokenizer), and costs
    about 220 MB/token versus 15 MB. For a TinyStories demo the specialized
    models win outright; BitNet matters only for general text.
11. **The 2B-4T weight_scale convention depends on the class**:
    transformers' `AutoBitLinear` (what the 2B-4T config selects) multiplies by
    `weight_scale`, while `BitLinear` in the same file divides by it.
12. **Awkward shapes**: stories260K hidden 172 (groups of 32/64/128 need a
    partial last group); BitNet-xl ffn 5460 (not a multiple of 64); BitNet-3B
    head_dim 100; 2B-4T GQA 20/5 heads.
13. **The ternary weights are 37% zeros** (q/k 43%) in bitnet_b1_58-large,
    so zero-skipping could save about a third of the MACs, but not bandwidth
    (entropy about 1.58 bits/weight).
14. The llama2.c "val loss" numbers in its README are on its own split (shard
    0 of `TinyStories_all_data`). On `TinyStories-valid.txt` our fp32 ppl is
    3.61 (260K, tok512), 2.64 (15M), 2.30 (42M), 2.08 (110M).
15. **The 1bitLLM "fp32" checkpoints are fp16 inside.** Every tensor checked in
    large and 3B round-trips through fp16 exactly, so the downloads are twice
    the size they need to be, and the fp16 vs fp32 master question is moot.
16. **The exact integer reference reproduces the published BitNet number**:
    the mean of the wikitext-2 and C4 subsets (13.97, 11.59) is 12.78, the README's
    "reproduced" ppl for the 700M model, which is the average the authors'
    `eval_ppl.py` prints.
17. **The board image's scales are fp32, the reference's fp16 by default**
    (section 2): 0.01-0.6% of the integers differ by one step. Use
    `scale_dtype="float32"` to compare against `llm/ref` bit for bit.
18. **BitNet needs BOS at position 0** (section 5): without it, 3B's perplexity on
    the first story fragment of a window is 324 versus 5 after a BOS. The llama2.c models
    do not care. Any KV-window management on the board must keep BOS.
