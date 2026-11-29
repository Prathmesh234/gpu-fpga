# BitNet b1.58: the float reference

The streamed models (docs/streaming.md) are 1bitLLM's BitNet b1.58 large
(0.7B), xl (1.3B) and 3B (3.3B). `tllm/models/bitnet.py` is an exact numpy
reference: per-tensor absmean ternary weights times per-token int8
activations with exact int32 accumulation, the same arithmetic the chip uses.
Studies on top of it: classifier formats (docs/ablations/classifier.md),
draft models (docs/ablations/draft_models.md), weight entropy
(docs/ablations/weight_entropy.md).

**Summary.**

* **BitNet b1.58** (1bitLLM large/xl/3B, fp32 master weights; Microsoft 2B-4T,
  packed 2-bit) maps onto the datapath unchanged: per-tensor absmean ternary x
  per-token int8, exact int32 accumulation. Ternary bytes/token: 169.9 MB
  (large) to 805 MB (3B), so 4-20 minutes per token over the link. The exact
  numpy reference reproduces the published perplexity: the mean of our wikitext-2
  and C4 subsets is 12.78, equal to the README's 12.78. On the chip's formats the
  int8 KV cache costs +0.05%, and the lm_head costs +0.09% at int8 and +1.9% at
  int4/row. **These models need BOS at position 0** (an attention sink):
  tokens before the first BOS have 7x (large) to 65x (3B) the perplexity of tokens after one.

## Checkpoints, architectures and reference results (`tllm/models/bitnet.py`)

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

## Notes

- **BitNet's RoPE table is fp16-rounded**: `rotary_emb.inv_freq` is a persistent buffer holding 1/theta^(2j/d) rounded to fp16 (rel. error up to 4e-4), and that is what HF loads and what the model was trained with. Use the stored table, not freshly computed frequencies.
- **The 2B-4T weight_scale convention depends on the class**: transformers' `AutoBitLinear` (what the 2B-4T config selects) multiplies by `weight_scale`, while `BitLinear` in the same file divides by it.
- **Awkward shapes**: stories260K hidden 172 (groups of 32/64/128 need a partial last group); BitNet-xl ffn 5460 (not a multiple of 64); BitNet-3B head_dim 100; 2B-4T GQA 20/5 heads.
- **The ternary weights are 37% zeros** (q/k 43%) in bitnet_b1_58-large, so zero-skipping could save about a third of the MACs, but not bandwidth (entropy about 1.58 bits/weight).
- **The 1bitLLM "fp32" checkpoints are fp16 inside.** Every tensor checked in large and 3B round-trips through fp16 exactly, so the downloads are twice the size they need to be, and the fp16 vs fp32 master question is moot.
- **The exact integer reference reproduces the published BitNet number**: the mean of the wikitext-2 and C4 subsets (13.97, 11.59) is 12.78, the README's "reproduced" ppl for the 700M model, which is the average the authors' `eval_ppl.py` prints.
- **BitNet needs BOS at position 0** (section 5): without it, 3B's perplexity on the first story fragment of a window is 324 versus 5 after a BOS. The llama2.c models do not care. Any KV-window management on the board must keep BOS.

## Reproduce

```sh
.venv/bin/python -m tllm.models.fetch bitnet-meta bitnet-large wikitext c4
.venv/bin/python -m tllm.models.fetch bitnet-3b            # 13.3 GB, optional
.venv/bin/python -m tllm.models.bitnet large --generate "The capital of France is"
.venv/bin/python -m tllm.models.bitnet large --ppl tinystories --ts-windows 160
.venv/bin/python -m tllm.models.bitnet large --ppl wikitext2 --max-seqs 40
.venv/bin/python -m tllm.models.bitnet large --ppl c4 --max-seqs 40
.venv/bin/python -m tllm.models.bitnet large --ppl tinystories --ts-windows 160 --lm-head int4   # also int8, int4g64, --kv8
.venv/bin/python -m tllm.models.bitnet large --ppl tinystories --ts-windows 160 --ts-bos        # BOS-prefixed windows
.venv/bin/python -m tllm.models.bitnet large --stats                       # ternary zero fractions / scales
.venv/bin/python -m tllm.models.bitnet 3B --ppl tinystories --ts-windows 40 --ts-bos   # ~3.6 GB resident
```

BitNet-large: ~25 s load, ~1 s per 256-token window, ~20-35 s per 2048-token
document (numpy + Accelerate on an M4).
