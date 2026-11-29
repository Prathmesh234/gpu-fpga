# Ablation: the classifier (lm_head) format

**Question.** The classifier is the second-largest thing on the wire: the 3B
streams its 32,002 x 3,200 classifier every weight pass (51.2 MB at int4, 7%
of the pass). Which format keeps the chip's greedy choices closest to the
full-precision model for the fewest bytes?

**Answer.** For the 3B: **int8 rows for the 4,096 lowest token ids + GPTQ
int4 for the rest** - WikiText-2 perplexity +0.56% and the same argmax as
fp32 at 96.3% of positions, for 57.8 MB per pass (+0.9% time). The old default
(int4, absmax per row) costs +1.23% and agrees only 92.2% of the time; full
int8 is +0.09% / 98.5% but costs 51 MB (+7.3% time) more per pass. This is
what the board runs (`--cls gptq-mse --cls-split 4096`, 20/20 tokens bit-exact
against the reference, docs/results.md).

## Method

`studies/classifier_quant.py` runs the float model's transformer body once per
document, caches the final normed hidden states (`build/head_eval_*.npz`) and
scores each classifier variant on them - computed exactly as the MXU does:
int8 activations (per-vector absmax, round-half-even) times integer weights,
exact integer accumulation, times the row scale and the activation scale.

- **ppl** on held-out text (TinyStories validation windows with BOS first;
  WikiText-2 test, 512-token documents).
- **top1 = fp32**: how often the variant's argmax equals the fp32
  classifier's. This is what greedy decoding cares about: a disagreement is a
  step where the chip would emit a different token than the full-precision model.
- **Paris - the**: logit margin after "The capital of France is" (a near-tie
  for BitNet-large, so it is a sensitive probe).
- **3B MB/pass**: classifier bytes per weight pass for the 3B.

Variants (`tllm/models/classifier.py` holds the quantizers):

| variant | how |
|---------|-----|
| int8 / int4 absmax | round to nearest, row scale = absmax / qmax (the chip's old default) |
| int4 mse-clip | per-row search of the clip ratio a in {1.00, 0.98, ..., 0.50} minimising ‖W - s q‖² |
| int4 act-weighted clip | the same search, error weighted by E[x_j²] of the classifier's inputs |
| int4 GPTQ | column-by-column rounding with error feedback through the inverse input Hessian (calibration activations) |
| int4 GPTQ + mse-clip | GPTQ on the mse-clip scales |
| int8 ids < F + int4 | the F lowest token ids (BPE merge order ≈ frequency) as int8 rows, the rest int4 |

GPTQ calibration never sees the scored text: TinyStories *train* windows for
BitNet-large, C4 validation documents for the 3B.

## BitNet-large (0.7B): 32,896 TinyStories tokens, calibration 16,384 TinyStories-train tokens

| classifier | ppl | d ppl | top1 = fp32 | 3B MB/pass | Paris - the | first token |
|------------|-----|-------|-------------|------------|-------------|-------------|
| fp32 | 8.0198 | — | 100% | — | +0.082 | Paris |
| int8 absmax | 8.0279 | +0.10% | 98.38% | 102.4 | +0.023 | Paris |
| int4 absmax (old default) | 8.1871 | +2.09% | 91.06% | 51.2 | **-0.169** | **the** |
| int4 mse-clip | 8.0617 | +0.52% | 92.27% | 51.2 | +0.500 | Paris |
| int4 act-weighted clip | 8.0993 | +0.99% | 92.75% | 51.2 | +0.057 | Paris |
| int4 GPTQ | 8.0648 | +0.56% | 95.22% | 51.2 | +0.034 | Paris |
| int4 GPTQ + mse-clip | 8.0479 | **+0.35%** | **96.48%** | 51.2 | +0.025 | Paris |
| int8 ids < 4096 + int4 mse | 8.0944 | +0.93% | 95.26% | 57.8 | +0.023 | Paris |
| int8 ids < 8192 + int4 mse | 8.0601 | +0.50% | 96.25% | 64.3 | +0.023 | Paris |

(The act-weighted row comes from a first run calibrated on TinyStories
validation windows 129-160; the others from the run above.)

## BitNet 3B: TinyStories 16,448 tokens, WikiText-2 25,013 tokens, calibration 11,906 C4 tokens

| classifier | 3B MB/pass | Paris - the | TinyStories ppl | d ppl | top1 | WikiText-2 ppl | d ppl | top1 |
|------------|------------|-------------|-----------------|-------|------|----------------|-------|------|
| fp32 | — | +1.190 | 6.3923 | — | 100% | 12.9143 | — | 100% |
| int8 absmax | 102.4 | +1.074 | 6.3972 | +0.08% | 98.66% | 12.9252 | +0.09% | 98.51% |
| int4 absmax (old default) | 51.2 | +0.827 | 6.4854 | +1.46% | 93.43% | 13.0729 | +1.23% | 92.18% |
| int4 mse-clip | 51.2 | +1.273 | 6.4820 | +1.40% | 94.87% | 13.0417 | +0.99% | 94.12% |
| int4 GPTQ | 51.2 | +0.322 | 6.4706 | +1.23% | 94.19% | 13.0274 | +0.88% | 93.09% |
| int4 GPTQ + mse-clip | 51.2 | +1.136 | 6.4369 | +0.70% | 95.42% | 13.0351 | +0.94% | 94.78% |
| int8 ids < 4096 + int4 mse | 57.8 | +1.074 | 6.4481 | +0.87% | 96.27% | 12.9869 | +0.56% | 95.90% |
| **int8 ids < 4096 + int4 GPTQ** | **57.8** | +1.074 | 6.4245 | **+0.50%** | **97.14%** | 12.9870 | **+0.56%** | **96.31%** |

## Observations

- **Per-row absmax int4 is the worst choice and was the default.** The
  classifier's rows are heavy-tailed (a few large weights set the scale), so
  most weights land on a handful of int4 levels. Any smarter scale helps.
- **Clip search alone is a coin flip** across models (good for large, small
  for the 3B); GPTQ helps both; GPTQ on the clipped scales is the best pure
  int4. The same pattern showed on the llama2.c models
  (docs/ablations/llama2c_quantization.md).
- **Argmax agreement is the stricter metric.** All int4 variants are within
  ~1% perplexity, but they disagree with fp32's greedy token at 3-8% of
  positions, which changes the generated text within a sentence or two.
  Keeping the 4,096 most frequent rows at int8 removes most disagreements,
  because the competing top candidates are usually frequent tokens.
- **Token ids are a free frequency proxy.** After the 259 special and byte
  tokens, LLaMA's BPE ids follow merge order, so "ids < F" needs no row
  permutation and no index remapping on the chip: the classifier is just
  streamed as two sections (int8 rows 0..F-1, then int4 rows F..V-1), and each
  section's argmax carries its first row id as an offset
  (`BitnetProgram(cls_split=F)`, docs/isa.md MXU `rstride` in ring mode).

## Reproduce

```sh
.venv/bin/python studies/classifier_quant.py large                       # ~6 min (M4)
.venv/bin/python studies/classifier_quant.py 3B --eval tinystories wikitext2 \
    --docs 64 --calib c4 --ncalib 64                                     # ~25 min, ~8 GB RAM
make sim-spec-split                                                      # the split classifier in RTL
```
