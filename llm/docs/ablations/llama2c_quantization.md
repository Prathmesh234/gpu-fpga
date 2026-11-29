# Ablation: quantization of the llama2.c models

**Question.** Which weight / activation / KV-cache formats can the chip use
for the llama2.c TinyStories models without changing the model? Every variant
is evaluated in the exact integer arithmetic the chip implements
(docs/models/llama2c.md), on 40,960 TinyStories validation positions.

**Answer.**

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

## Accuracy study (`eval_ppl.py`)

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

## Notes

- **int4 round-to-nearest is a cliff for these tiny models**: +37% ppl for stories15M at int4/row, while int8 is +0.4%. The text stays fluent (the w4 sample is a different but coherent story), so it is a different model, not a broken one. Groups help (g128 +28%, g64 +22%, g32 +18%) and GPTQ helps more (int4/g64 GPTQ layers + int8 classifier +10%). Most of the int4 damage is in the layers, but the **tied embedding/classifier is the hardest single tensor**. Its rows are heavy-tailed: relative error is 0.36 at int4/row versus 0.13 for layer matrices, and 0.020 at int8 versus 0.007.
- **MSE-optimal clipping is a coin flip**: it hurt int4 on stories15M (+43% vs +37%) and stories42M (+36% vs +16%) but helped 260K and 110M. Minimizing weight-space error clips outliers that sometimes matter; the activation-aware objective (GPTQ) helps every model.
- **Post-training ternary is useless** on models not trained for it: ppl 986 (260K) and 26,159 (15M); the 15M greedy output is "danger danger danger ...". Ternary needs QAT models like BitNet.
- **int8 is near lossless everywhere**: weights, activations, the KV cache and integer attention together cost +0.4% ppl on 260K/15M, about the same as int8 activations alone.

## Reproduce

```sh
.venv/bin/python -m tllm.models.eval_ppl stories260K stories15M stories42M stories110M
.venv/bin/python -m tllm.models.eval_ppl stories15M --variants w4m-c8 w4m-kv8-ia   # optional MSE rows
.venv/bin/python -m tllm.models.eval_ppl --report
```

Results merge into `cache/results/<model>.json`. Runtimes (M4): ~2 min
(260K), ~16 min (15M), ~30 min (42M), ~62 min (110M, 19 variants).
