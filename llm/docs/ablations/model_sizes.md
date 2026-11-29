# Ablation: model sizes - what fits in 8 MiB, what must stream

**Question.** For each model and weight format: how many bytes does one token
read, does the model (plus an int8 KV cache) fit in the board's 8 MiB SDRAM,
and how long would streaming it over the host link take?

**Answer.** Only stories260K fits with its full vocabulary; stories15M fits at
int8 once its classifier is pruned to the 4096 most frequent TinyStories ids
(its classifier is 61% of the model); everything larger streams. Note: the
streaming times below assume the old 0.78 MB/s link; at today's 1.29 MB/s
divide them by 1.65 (docs/host_link.md).

## Sizes: bytes per token and the 8 MiB question (`sizes.py`)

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

## Notes

- **The classifier is the model** for the small checkpoints: 61% of stories15M, 39% of 42M. TinyStories touches only 13k of the 32k Llama-2 tokens, so pruning to 4096 rows is almost free and is what makes stories15M fit at int8.
- **Only stories260K fits on the board with the full vocabulary.** stories15M at int4 everywhere is 8.76 MB against 8.39 MB (fp32 scale words); with vocabulary pruning it fits at int8.
- **BitNet-large is much worse than the tiny models on TinyStories** (ppl 14.5 vs 2.64 for stories15M on the same tokens and tokenizer), and costs about 220 MB/token versus 15 MB. For a TinyStories demo the specialized models win outright; BitNet matters only for general text.

## Reproduce

```sh
.venv/bin/python studies/model_sizes.py
.venv/bin/python studies/vocab_prune stories15M --variant w8
.venv/bin/python studies/vocab_prune stories42M --variant w4g64q-c8
```

