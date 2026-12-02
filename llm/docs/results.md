# Results on the board

All runs on the Tang Nano 20K, at 54 MHz unless noted (resident models also
on the 72 MHz chip; streamed models are link-bound and run the same at any
clock). The
FPGA computes the whole forward pass (embeddings, norms, RoPE, attention,
softmax, FFN, classifier, greedy argmax); the host sends the prompt and, for
streamed models, the weights and drafts.
"Bit-exact" = every generated token equals the instruction-set simulator's
(`tllm/iss/`, with the bit-exact VPU model) on the same program.

## Summary

| model | params | where the weights live | result | speed |
|-------|--------|------------------------|--------|-------|
| stories260K | 0.26 M | SDRAM, int8 | 40/40 tokens bit-exact | **541 tok/s** at 67.5 and 72 MHz (the USB token round trip limits it; 406 at 54 MHz) |
| stories15M | 15 M | SDRAM, int4, 128 context | 100/100 at 54 and 72 MHz, 40/40 at 67.5 MHz, bit-exact | **32.3 tok/s at 72 MHz** (30.7 at 67.5, 24.2 at 54) |
| tiny BitNet-shaped test model | — | streamed | bit-exact at kmax 1, 3, 4 with and without drafts | link-bound |
| BitNet b1.58 large | 0.7 B | streamed from host RAM | bit-exact vs the reference | 125 s per weight pass |
| **BitNet b1.58 3B** | **3.3 B** | streamed from host RAM | **20/20 and 25/25 tokens bit-exact** | **137 s/token** (factual prompt), 242 s/token (story); now **74.5** and **178 s/token** (below) |
| **BitNet b1.58 3B, long context** | **3.3 B** | streamed, KV cache in host RAM | **60/60 tokens bit-exact, to position 65** (the on-board cache stops at 32) | **86 s/token** (batches of 12, xl + lookup drafts); 123 s/token with batches of 8 |

## BitNet b1.58 3B (current configuration)

```sh
.venv/bin/python scripts/run_streamed.py 3B "The capital of France is" 20 --kmax 8 --seq 32 \
    --chunk 576 --ochunk 800 --draft xl --cls gptq-mse --cls-split 4096
```

Bitstream tllm54h (12.9 Mbaud link, drafts in the prompt-finishing run). Each
pass streams the model once - 646.3 MB base-3 ternary + 57.9 MB classifier
(int8 for ids < 4096, GPTQ int4 for the rest) = 704 MB at 1.29 MB/s = 549 s -
and verifies the current token plus up to 7 drafts from BitNet-xl on the host.

| prompt | output | passes | time |
|--------|--------|--------|------|
| "The capital of France is" | " Paris. It is the largest city in France and the second largest city in Europe. It is the" | 5 (2, 8, 2, 4, 4 tokens) | 2746 s = **137 s/token** |
| "Once upon a time" | ", there was a little girl who lived in a little house in the woods. She had a pet dog named Pig." | 11 (2.3 tokens per pass) | 6040 s = 242 s/token |

Both are exactly the reference's tokens (`scripts/reference/run_bitnet.py ...
--lmchunk 512 --cls-quant gptq-mse --cls-split 4096 --vpu ref`, ~5 min on the
host). Pass-by-pass: docs/ablations/tokens_per_pass.md.

## BitNet b1.58 3B past 32 positions (long context)

The same model and options with `--hostkv --seq 256` and 60 tokens: the KV
cache lives in the Mac's RAM, read back after each pass and streamed with the
weights (docs/long_context.md). 60/60 tokens equal the simulator's, 13 passes,
7381 s = 123 s/token, on the 54 MHz chip:

> The capital of France is Paris. It is the largest city in France and the
> second largest city in Europe. It is the capital of the country and the
> largest city in the European Union. It is the capital of the country and the
> largest city in the European Union. It is the capital of the country and the
> largest city

The story with a **tree of drafts** (`--kmax 15 --tree`, aligned so the
output stays exactly plain decoding's, docs/speculative.md): the same 25
tokens in **8 passes instead of 11, 4446 s = 178 s/token** (5, 3, 3, 3, 1,
5, 2, 3 tokens per pass - exactly what `studies/tree_replay.py` predicted).

With batches of up to 12 and drafts from xl, replaced by prompt lookup
where the two agree (`--kmax 12 --lookup`, the 54 MHz chip), the same 60
tokens took **9 passes, 5148 s = 86 s/token** - all 60 equal to the
simulator's again (docs/ablations/tokens_per_pass.md). With the K/V read
back during the next pass (`Y`, docs/long_context.md): the same 60 tokens
and passes in **5014 s = 84 s/token**. With a tree of drafts whose main
chain is the prompt-lookup continuation where the draft model agrees
(`--kmax 15 --tree --lookup`, aligned): the same 60 tokens in **8 passes,
4470 s = 74.5 s/token**.

## History of the 3B

| date (Nov 29, 2026) | change | 3B per token |
|------|--------|--------------|
| morning | first run: link 784 KB/s, int4 classifier, prefill kmax 8 | 890 s ("The capital of France is Paris. It", 3 tokens in 2668 s) |
| | link at the bridge's real 12.9 Mbaud | 549 s per pass |
| | + speculative verification with BitNet-xl drafts, drafts in the prompt-finishing run, GPTQ + split classifier | **137 s** |
| evening | the KV cache in the host's RAM (docs/long_context.md): 60 tokens to position 66 instead of ~25 | **123 s** (more 8-token passes on the longer, repetitive text) |
| night | batches of up to 12 positions (16-entry per-position state) and prompt lookup where it agrees with xl: 9 passes instead of 13 for the same 60 tokens | **86 s** |
| Nov 30 | the K/V read back during the next pass (`Y`), replies at 67.5 KB/s | **84 s** |
| | a tree of drafts per pass (aligned, bit-exact), kmax 15 - the story | **178 s** (story; was 242) |
| Dec 1 | the tree with prompt lookup as its main chain - the 60-token answer | **74.5 s** |

## BitNet-large (0.7B)

| configuration | output | tokens = reference | time |
|---------------|--------|--------------------|------|
| 0.784 MB/s, kmax 1 | "The capital of France is the capital of the country," | first 4 checked, equal | 174 s per prompt position, 206 s per token |
| 0.784 MB/s, kmax 8 prefill | the same first token after **206 s instead of 1078 s** (5.2x) | yes | |
| 0.784 MB/s, kmax 4, prompt-lookup drafts | "... the capital of the country, the capital of the world" | | 11 tokens in 9 passes instead of 12 |
| 1.29 MB/s, kmax 8, GPTQ classifier | " the capital of the" | 4/4 | **125 s per pass** |

The fp32 model prefers " Paris" by only 0.08 logits here; the chip's int8
arithmetic picks " the" (docs/ablations/classifier.md).

## Regression results

| test | tllm54h (54 MHz) | tllm67 (67.5 MHz) | tllm54 (54 MHz, multiplier fix, 16-entry state) | current: tllm54 / tllm_fast (54 / 72 MHz, scalar registers in LUT RAM, 67.5 KB/s replies, background reads) |
|------|------------------|-------------------|-------------------------------------------------|------------------------------------------------------------------------------------------|
| stories260K, 40 tokens, `--check --vpu-ref` | 40/40 bit-exact, 406 tok/s | 40/40 bit-exact, 542 tok/s | 40/40 bit-exact, 406 tok/s | 40/40 bit-exact, 406 / 542 tok/s |
| stories15M int4, `--check --vpu-ref` | 100/100, 24.2 tok/s | 40/40, 30.7 tok/s | (72 MHz chip: 100/100, 32.3 tok/s) | 72 MHz: 100/100, **32.3 tok/s** |
| tiny streamed model, kmax 1 / kmax 3 | bit-exact | bit-exact | bit-exact | bit-exact |
| speculative smoke: no / half-right / oracle drafts | bit-exact; 17 / 7 / 5 passes for 16 tokens | the same | the same; batches of 12 with oracle drafts: **2 passes** | the same |
| ring readback (raw and base-3) | - | 1000 + 1000 words exact | exact | exact |
| long context (tiny model to position 63) | - | - | bit-exact; soak 10/10 | bit-exact; soak 10/10 on both, the K/V read back during the next run (`Y`); between runs (`R`): 0.4 s instead of 0.7 |
| unit ops (`scripts/board/unit_ops.py`) | 28/28 | 28/28 on 5 seeds; scalar stress 80/80 | 28/28 | 28/28 |
| utilisation | 84.8% of LUT positions, 114 MHz post-route | 85.0%, 117 MHz post-route | 84.9%, 119 MHz post-route | 79.8% / 79.6%, 122 MHz post-route |

## Clock: 54, 67.5 and 72 MHz

The chip takes the same number of cycles per token at any clock, so resident
models speed up with it: stories15M 24.2 tok/s at 54 MHz, 30.7 at 67.5 and
32.3 at 72 (the SDRAM's limit); stories260K stops at ~541 tok/s above 54 MHz,
where the USB round trip per token dominates. Streamed models are link-bound
and do not change. Above 54 MHz most placements fail on the board although
nextpnr passes them - 12 of 17 tried - so a faster bitstream is used only
after `make qualify` (the board suite, then 10 long-context soak runs). The
current 72 MHz chip is the placement of the current netlist that passed it
(docs/bringup.md).

## Resident models

stories260K: "Once upon a time, there was a little girl named Lily. She loved to
play outside in the park. One day, she saw a big, red ball."

stories15M: "Once upon a time, there was a little girl named Lily. She loved to
play with her toys and sing songs. One day, she heard her mommy and daddy
talking about a fun day they were going to have a marriage. Lily didn't know
what a marriage was, but she knew it sounded fun. ..."

Bring-up notes (SDRAM capture edges, the 72 MHz problem, link quirks):
docs/bringup.md.
