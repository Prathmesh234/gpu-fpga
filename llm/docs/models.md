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
  integer attention cost **+0.4% ppl** (stories260K, stories15M; __W8_42_110__).
* **int4 costs a lot on these tiny models**: round-to-nearest int4/row is +23% (260K),
  +37% (15M), __W4_42_110__. The best int4 tried (GPTQ, groups of 64, int8
  classifier) is __W4Q_ALL__. The text stays fluent, but it is a different model.
* **Post-training ternary destroys non-BitNet models** (ppl 986 / 26,159).
* **8 MiB fit** (weights + int8 KV for 256 positions): stories260K at any
  format (0.37 MB at int8). **stories15M only with vocabulary pruning**: the
  classifier is 61% of its weights, and TinyStories uses only 13k of the 32k ids.
  Pruned to 4096 ids it fits entirely at int8 (8.12 MB of 8.39). With the full
  vocabulary even all-int4 is 8.62 MB. Everything else must stream at 0.78 MB/s.
* **BitNet b1.58** (1bitLLM large/xl/3B, fp32 master weights; Microsoft 2B-4T,
  packed 2-bit) maps onto the datapath unchanged: per-tensor absmean ternary x
  per-token int8, exact int32 accumulation. Ternary bytes/token: 169.9 MB
  (large) to 805 MB (3B), so 4-20 minutes per token over the link. __BITNET_TLDR__

**Recommended format per model**

__RECO__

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

#### Summary: Δppl vs fp32 / top-1 agreement with fp32 (40,960 positions)

__ACCURACY__

#### Reading the tables

* **int8 is free at every size**: all-int8 (`w8`) costs +0.2-0.4%, and int8 KV
  plus integer attention add at most 0.1% more. Most of that small cost is the
  per-token activation quantizer (`a8` alone: +0.1 / +0.3 / +0.4%); int8/row
  weights add only about 0.05%.
* **int4 sensitivity falls with model size**. RTN int4/row is
  +23% / +37% / +16% / __W4R110__ for 260K / 15M / 42M / 110M, and groups help
  monotonically (42M: g128 +10.7%, g64 +8.5%, g32 +6.7%). For stories260K, groups
  of 64 or 128 are the same as per-row for the 64-wide matrices.
* **The classifier/embedding table is the most fragile tensor.** int8 layers with
  an int4/row classifier (`w8-c4`) cost +4.8% / +8.1% / +2.6% / __WC4110__;
  int4/g32 for the classifier halves that (`w8-c4g32`).
* **GPTQ is worth about a third of the int4 damage** (15M: int4/g64 layers +
  int8 classifier goes from +15.5% to +10.3%). It changes only offline tooling,
  not the hardware format.
* **MSE-clipped scales are worse than plain absmax** for 15M and 42M (+43% and +36%
  at int4/row). Do not use weight-space MSE clipping.
* **Ternary post-training quantization is unusable** (ppl 986 / 26,159 / 3,750 / __T110PPL__).

## 4. Sizes: bytes per token and the 8 MiB question (`sizes.py`)

Rules: bytes/token = all layer matrices + the classifier + one embedding row +
norms, including fp16 scales (int8 1 B, int4 0.5 B, ternary 2 bits). Storage =
layers + embedding table (once when tied) + norms + an **int8 KV cache for 256
positions** (plus fp16 per-(position, head) scales). Fits = storage <= 8 MiB =
8,388,608 B. Streaming time = bytes/token / 0.78 MB/s (the measured link).

#### Parameter counts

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

#### llama2.c models: bytes/token and 8 MiB fit (int8 KV cache, 256 positions)

| model | variant | layers MB | classifier MB | **bytes/token MB** | KV MB | storage MB | fits 8 MiB | stream s/tok |
|---|---|---:|---:|---:|---:|---:|:-:|---:|
| stories260K | fp32 | 0.906 | 0.131 | **1.039** | 0.102 | 1.141 | yes | 1.33 |
| stories260K | w8 | 0.233 | 0.034 | **0.268** | 0.102 | 0.370 | yes | 0.34 |
| stories260K | w4 / w4m | 0.119 | 0.017 | **0.138** | 0.102 | 0.240 | yes | 0.18 |
| stories260K | w4g128 | 0.120 | 0.017 | **0.139** | 0.102 | 0.241 | yes | 0.18 |
| stories260K | w4g64 | 0.121 | 0.017 | **0.139** | 0.102 | 0.242 | yes | 0.18 |
| stories260K | w4g32 | 0.128 | 0.018 | **0.148** | 0.102 | 0.250 | yes | 0.19 |
| stories260K | w4-c8 / w4m-c8 | 0.119 | 0.034 | **0.155** | 0.102 | 0.257 | yes | 0.20 |
| stories260K | w4g64-c8 | 0.121 | 0.034 | **0.156** | 0.102 | 0.258 | yes | 0.20 |
| stories260K | w8-c4 | 0.233 | 0.017 | **0.251** | 0.102 | 0.354 | yes | 0.32 |
| stories260K | w4-c4g32 | 0.119 | 0.018 | **0.139** | 0.102 | 0.242 | yes | 0.18 |
| stories260K | t-c8 | 0.057 | 0.034 | **0.092** | 0.102 | 0.194 | yes | 0.12 |
| stories15M | fp32 | 23.9 | 36.9 | **60.8** | 0.922 | 61.7 | no | 77.90 |
| stories15M | w8 | 6.008 | 9.280 | **15.3** | 0.922 | 16.2 | no | 19.61 |
| stories15M | w4 / w4m | 3.022 | 4.672 | **7.701** | 0.922 | 8.623 | no | 9.87 |
| stories15M | w4g128 | 3.103 | 4.800 | **7.911** | 0.922 | 8.833 | no | 10.14 |
| stories15M | w4g64 | 3.189 | 4.928 | **8.124** | 0.922 | 9.046 | no | 10.42 |
| stories15M | w4g32 | 3.359 | 5.184 | **8.551** | 0.922 | 9.472 | no | 10.96 |
| stories15M | w4-c8 / w4m-c8 | 3.022 | 9.280 | **12.3** | 0.922 | 13.2 | no | 15.78 |
| stories15M | w4g64-c8 | 3.189 | 9.280 | **12.5** | 0.922 | 13.4 | no | 16.00 |
| stories15M | w8-c4 | 6.008 | 4.672 | **10.7** | 0.922 | 11.6 | no | 13.70 |
| stories15M | w4-c4g32 | 3.022 | 5.184 | **8.213** | 0.922 | 9.135 | no | 10.53 |
| stories15M | t-c8 | 1.493 | 9.280 | **10.8** | 0.922 | 11.7 | no | 13.82 |
| stories42M | fp32 | 101.2 | 65.5 | **166.7** | 2.163 | 168.9 | no | 213.77 |
| stories42M | w8 | 25.4 | 16.4 | **41.8** | 2.163 | 44.0 | no | 53.65 |
| stories42M | w4 / w4m | 12.7 | 8.256 | **21.0** | 2.163 | 23.2 | no | 26.93 |
| stories42M | w4g128 | 13.0 | 8.448 | **21.5** | 2.163 | 23.7 | no | 27.58 |
| stories42M | w4g64 | 13.4 | 8.704 | **22.2** | 2.163 | 24.3 | no | 28.42 |
| stories42M | w4g32 | 14.2 | 9.216 | **23.5** | 2.163 | 25.6 | no | 30.08 |
| stories42M | w4-c8 / w4m-c8 | 12.7 | 16.4 | **29.2** | 2.163 | 31.4 | no | 37.44 |
| stories42M | w4g64-c8 | 13.4 | 16.4 | **29.9** | 2.163 | 32.1 | no | 38.34 |
| stories42M | w8-c4 | 25.4 | 8.256 | **33.7** | 2.163 | 35.8 | no | 43.15 |
| stories42M | w4-c4g32 | 12.7 | 9.216 | **22.0** | 2.163 | 24.1 | no | 28.16 |
| stories42M | t-c8 | 6.324 | 16.4 | **22.8** | 2.163 | 25.0 | no | 29.22 |
| stories110M | fp32 | 339.7 | 98.3 | **438.1** | 4.866 | 442.9 | no | 561.65 |
| stories110M | w8 | 85.1 | 24.6 | **109.8** | 4.866 | 114.7 | no | 140.77 |
| stories110M | w4 / w4m | 42.7 | 12.4 | **55.0** | 4.866 | 59.9 | no | 70.58 |
| stories110M | w4g128 | 43.8 | 12.7 | **56.5** | 4.866 | 61.4 | no | 72.44 |
| stories110M | w4g64 | 45.1 | 13.1 | **58.2** | 4.866 | 63.1 | no | 74.64 |
| stories110M | w4g32 | 47.8 | 13.8 | **61.6** | 4.866 | 66.5 | no | 79.02 |
| stories110M | w4-c8 / w4m-c8 | 42.7 | 24.6 | **67.3** | 4.866 | 72.2 | no | 86.33 |
| stories110M | w4g64-c8 | 45.1 | 24.6 | **69.8** | 4.866 | 74.7 | no | 89.49 |
| stories110M | w8-c4 | 85.1 | 12.4 | **97.5** | 4.866 | 102.4 | no | 125.02 |
| stories110M | w4-c4g32 | 42.7 | 13.8 | **56.5** | 4.866 | 61.4 | no | 72.46 |
| stories110M | t-c8 | 21.2 | 24.6 | **45.9** | 4.866 | 50.8 | no | 58.86 |

#### BitNet models (ternary layer weights; 2-bit packing, 1.6-bit in brackets)

| model | variant | ternary layers MB | head MB | **bytes/token MB** | KV MB (256) | stream s/tok |
|---|---|---:|---:|---:|---:|---:|
| bitnet_b1_58-large | ternary + fp16 head | 169.9 (135.9) | 98.3 | **268.6** (234.6) | 19.3 | 344 (301) |
| bitnet_b1_58-large | ternary + int8 head | 169.9 (135.9) | 49.2 | **219.5** (185.5) | 19.3 | 281 (238) |
| bitnet_b1_58-large | ternary + int4/g64 head | 169.9 (135.9) | 26.1 | **196.4** (162.4) | 19.3 | 252 (208) |
| bitnet_b1_58-xl | ternary + fp16 head | 301.9 (241.6) | 131.1 | **433.6** (373.2) | 26.0 | 556 (478) |
| bitnet_b1_58-xl | ternary + int8 head | 301.9 (241.6) | 65.6 | **368.1** (307.7) | 26.0 | 472 (395) |
| bitnet_b1_58-xl | ternary + int4/g64 head | 301.9 (241.6) | 34.8 | **337.3** (276.9) | 26.0 | 432 (355) |
| bitnet_b1_58-3B | ternary + fp16 head | 805.4 (644.3) | 204.8 | **1011.2** (850.1) | 43.5 | 1296 (1090) |
| bitnet_b1_58-3B | ternary + int8 head | 805.4 (644.3) | 102.5 | **908.8** (747.7) | 43.5 | 1165 (959) |
| bitnet_b1_58-3B | ternary + int4/g64 head | 805.4 (644.3) | 54.4 | **860.7** (699.7) | 43.5 | 1104 (897) |
| bitnet-b1.58-2B-4T | ternary + fp16 head | 521.0 (416.8) | 656.7 | **1178.6** (1074.4) | 9.984 | 1511 (1377) |
| bitnet-b1.58-2B-4T | ternary + int8 head | 521.0 (416.8) | 328.6 | **850.5** (746.3) | 9.984 | 1090 (957) |
| bitnet-b1.58-2B-4T | ternary + int4/g64 head | 521.0 (416.8) | 174.4 | **696.3** (592.1) | 9.984 | 893 (759) |

Reading the table: **only stories260K fits** with the full vocabulary.
stories15M is 8.62 MB at int4 everywhere, over the 8.39 MB budget, because its
32000 x 288 classifier is 61% of the weights. Everything else is streamed, and
then bytes/token sets the speed: 0.78 MB/s means stories15M at int8 takes
about 20 s/token and stories110M at int4 about 70 s/token. The fp16 scales add
1.4% (int4/row, K=288), 3.1% (g128), 6.25% (g64) and 12.5% (g32) to the int4 bytes.

### Vocabulary pruning (surprise #2: the classifier is most of stories15M)

The 32000-token Llama-2 vocabulary is mostly unused by TinyStories. The first
train shard (530k stories, 129 M tokens) touches only **13,232** distinct ids,
and the whole validation set only 8,246. Keeping the K most frequent ids
(by train count) for the classifier rows and the tied embedding rows shrinks
the dominant tensor 4-8x. The kept rows quantize exactly as before, since
scales are per row. On the 40,960-position slice (`vocab_prune.py stories15M
--variant w8`, int8 weights):

| kept ids K | train coverage | valid OOV | ppl full softmax | ppl pruned softmax | top-1 = full | w8+c8 MB (fits) | w8+c4g32 MB (fits) | w4+c8 MB (fits) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 96.5123% | 3.6915% | 2.5680 | 2.5312 | 98.12% | 7.53 (yes) | 7.27 (yes) | 4.54 (yes) |
| 3072 | 98.7143% | 1.4398% | 2.6224 | 2.6086 | 99.38% | 7.83 (yes) | 7.43 (yes) | 4.84 (yes) |
| 4096 | 99.5256% | 0.6132% | 2.6402 | 2.6362 | 99.78% | 8.12 (yes) | 7.60 (yes) | 5.14 (yes) |
| 5000 | 99.7775% | 0.3577% | 2.6458 | 2.6441 | 99.91% | 8.39 (yes) | 7.75 (yes) | 5.40 (yes) |
| 6144 | 99.9052% | 0.2304% | 2.6480 | 2.6474 | 100.00% | 8.72 (no) | 7.93 (yes) | 5.73 (yes) |
| 8192 | 99.9763% | 0.1612% | 2.6517 | 2.6514 | 100.00% | 9.31 (no) | 8.26 (yes) | 6.33 (yes) |
| 12288 | 99.9993% | 0.1372% | 2.6523 | 2.6522 | 100.00% | 10.50 (no) | 8.93 (no) | 7.51 (yes) |
| 16384 | 100.0000% | 0.0208% | 2.6523 | 2.6522 | 100.00% | 11.69 (no) | 9.59 (no) | 8.70 (no) |
| 32000 | 100.0000% | 0.0000% | 2.6531 | 2.6531 | 100.00% | 16.22 (no) | 12.12 (no) | 13.23 (no) |

Both ppl columns are over the in-vocabulary targets only, which is why they fall
as K shrinks. Compare them with each other: renormalizing the softmax over the
kept ids never hurts the kept tokens. The cost of pruning is the OOV column.
`valid OOV` is over the full 5.07 M-token validation set. Pruned tokens can
never be generated, but in greedy decoding the argmax is never a pruned token
for K >= 6144 (100.00%) and only 0.2% of positions differ at K=4096.
Prompts must use kept tokens; the host can re-encode or reject. **With K=4096
every weight can stay int8 and stories15M fits (8.12 MB),** whereas with the
full vocabulary not even all-int4 fits (8.62 MB). The same check on stories42M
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

Greedy, "The capital of France is" -> *"Paris. It is the largest city in the
country and the second largest in Europe. It is also the most populous city in
the world."* (32 tokens; BitNet-large).

| model | eval | tokens | ppl |
|---|---|---:|---:|
| large | wikitext-2 test, first 40 packed docs | 77,097 | **13.97** |
| large | C4 validation shard 0, first 40 packed docs | 68,596 | **11.59** |
| large | mean of the two (what the authors' `eval_ppl.py` prints as "Avg PPL") | | **12.78** |
| large | README "BitNet b1.58 700M (reproduced)" PPL (fp16, full sets) | | 12.78 |
| large | TinyStories slice (the same 40,960 tokens as section 3) | 40,960 | 14.50 |
__BITNET_3B_ROWS__

The mean of our two 40-doc subsets equals the README's 12.78 to the printed
precision. Part of that is luck with the subsets, but it confirms the
architecture, the quantizer and the stored fp16 RoPE table.

Hardware-relevant variants (large, TinyStories slice, 40,960 tokens):

| variant | ppl | Δ |
|---|---:|---:|
| reference (exact BitLinear, fp32 lm_head) | 14.501 | |
| int8 KV cache (per position/head) | 14.508 | +0.05% |
| lm_head int8/row (int8 activations into it; embedding lookup stays fp32) | 14.515 | +0.09% |
| lm_head int4/g64 | 14.643 | +0.98% |
| master weights rounded to fp16 before ternarization (as the authors' fp16 eval) | 14.501 | 0 (identical) |

So the board can keep the KV cache and the classifier in int8 at no cost
(int4/g64 head: +1%). The ternary layers are exact by construction. The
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
llm/.venv/bin/python llm/models/llama2c.py stories15M -i "Once upon a time"     # greedy text

# 2. accuracy study (results merge into llm/models/cache/results/<model>.json)
llm/.venv/bin/python llm/models/eval_ppl.py stories260K stories15M stories42M stories110M
llm/.venv/bin/python llm/models/eval_ppl.py --report

# 3. sizes and vocabulary pruning
llm/.venv/bin/python llm/models/sizes.py
llm/.venv/bin/python llm/models/vocab_prune.py stories15M --variant w8

# 4. BitNet
llm/.venv/bin/python llm/models/bitnet.py large --generate "The capital of France is"
llm/.venv/bin/python llm/models/bitnet.py large --ppl tinystories --ts-windows 160
llm/.venv/bin/python llm/models/bitnet.py large --ppl wikitext2 --max-seqs 40
llm/.venv/bin/python llm/models/bitnet.py large --ppl c4 --max-seqs 40
llm/.venv/bin/python llm/models/bitnet.py large --ppl tinystories --ts-windows 160 --lm-head int8   # also --kv8, --lm-head int4g64, --master-dtype float16
```

Runtimes on the M4 (numpy + Accelerate, shared with other jobs): verify ~2 min;
eval_ppl ~2 min (260K), ~16 min (15M), ~35 min (42M), __T110__ (110M);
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
4. **MSE-optimal clipping hurt int4** on stories15M (+43% vs +37%), though it
   helped stories260K. Minimizing weight-space error clips the outliers that
   matter, so the activation-aware objective (GPTQ) is the one to use.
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
   at int4 everywhere is 8.62 MB against 8.39 MB; with vocabulary pruning it fits at int8.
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
    3.61 (260K, tok512), 2.64 (15M), __PPL42__ (42M), __PPL110__ (110M).
