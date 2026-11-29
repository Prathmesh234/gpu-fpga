# Results on the board (Tang Nano 20K)

All runs: the whole forward pass on the FPGA (weights, matvecs, norms,
attention, softmax, sampling); the host sends the prompt and, for streamed
models, the weights. "bit-exact" = every generated token equals the
instruction-level reference (`ref/tllm_ref.py` with the bit-exact VPU model).

| model | params | weights | clock | result | speed |
|-------|--------|---------|-------|--------|-------|
| stories260K | 0.26M | int8, resident in SDRAM | 54 MHz | 40/40 tokens bit-exact | 406 tok/s |
| stories15M  | 15M   | int4, resident (7.9 MB, 128 ctx) | 54 MHz | 100/100 tokens bit-exact | 24.2 tok/s |
| tiny BitNet-shaped (test) | — | ternary, streamed | 54 MHz | 10/10 tokens bit-exact | link-bound |
| BitNet b1.58 large | 0.7B | ternary, streamed from host RAM (base-3, 137 MB + 25 MB lm_head per token) | 54 MHz | "The capital of France is the capital of": generated tokens = bit-exact reference | 174 s per prompt position, 206 s per generated token (link-bound: 784 KB/s) |

| BitNet b1.58 3B (first run) | 3.3B | ternary, streamed from host RAM (646 MB base-3 + 51 MB int4 lm_head per pass) | 54 MHz | "The capital of France is Paris. It" (3 tokens, 2668 s) | prompt (6 positions) in one 889 s pass; then 890 s per generated token (link-bound, as predicted) |
| **BitNet b1.58 3B** | **3.3B** | ternary, streamed (646 MB base-3 + 57.9 MB classifier: int8 ids < 4096, GPTQ int4 rest), 12.9 Mbaud, BitNet-xl drafts on the host, kmax 8 | 54 MHz | **"The capital of France is Paris. It is the largest city in France and the second largest city in Europe. It is the"** - 20/20 tokens = bit-exact reference | **20 tokens in 5 weight passes, 2746 s: 137 s/token** (549 s per pass; 2, 8, 2, 4, 4 tokens per pass) |

**12.9 Mbaud link** (docs/link.md; bitstream tllm54f): stories260K 40/40
bit-exact (upload 1.2 MB/s), tiny streamed model bit-exact at kmax 1 and 3
(0.25 s / 0.20 s instead of 0.40 / 0.33 s). BitNet-large, 6-token prompt,
kmax 8, GPTQ classifier: **125 s per weight pass** (was 206 s), tokens
[278, 7483, 310, 278] = the bit-exact reference (`ref/run_bitnet_ref.py
--kmax 8 --cls-quant gptq-mse --vpu ref`, 68 s on the host).

**The 3B run in detail** (bitstream tllm54h; `host/tllm_stream.py 3B "The
capital of France is" 20 --kmax 8 --seq 32 --chunk 576 --ochunk 800 --draft
xl --cls gptq-mse --cls-split 4096`): each pass streams the whole model once
(704 MB at 1.29 MB/s = 549 s) and verifies the current token plus up to 7
drafts that BitNet-xl (1.3B, float, on the host) proposed; the chip accepts
the drafts that equal its own argmax and adds its next token.

| pass | positions | drafts (xl) | chip emitted |
|------|-----------|-------------|--------------|
| 1 | 0-7 (prompt + 2 drafts) | " Paris" "," | " Paris" "." |
| 2 | 7-14 | " It is the largest city in France" | all 7 + " and" |
| 3 | 15-22 | " the capital of the French Republic." | " the" + " second" |
| 4 | 17-24 | " largest city in the European Union." | " largest city in" + " Europe" |
| 5 | 21-28 | ". It is also the capital of" | ". It is" + " the" |

The tokens equal `ref/run_bitnet_ref.py 3B ... --lmchunk 512 --cls-quant
gptq-mse --cls-split 4096 --vpu ref` (plain greedy decoding in the
bit-exact system reference, 321 s on the host).

**Bitstream tllm54h** (12.9M link, drafts in the prompt-finishing run,
4-bit batch arithmetic; 113 MHz post-route at 54 MHz, 84.8% of LUT
positions): stories260K 40/40 bit-exact (406 tok/s), streamed smoke kmax 1/3
bit-exact, speculative smoke bit-exact with no drafts 17 passes, half-right
drafts 7, oracle drafts **5** (was 6: the prompt-finishing run now carries
drafts and emits 3 tokens).

**Prefill** (prompt positions share one weight pass, docs/perf.md lever 1):
BitNet-large, 6-token prompt "The capital of France is": first generated
token after **206 s with kmax 8** (one pass over the weights) instead of
1078 s position by position (5.2x), same token (" the"). Full run:
"The capital of France is the capital of the country," (6 tokens, 1235 s;
the first 4 checked against the bit-exact reference).

**Speculative verification** (drafts checked in one weight pass, the chip
accepts the prefix that matches its own argmax; output identical to plain
decoding): tiny streamed model, 16 tokens with kmax 4 -

| drafts | weight passes | ring words streamed |
|--------|---------------|---------------------|
| none   | 17 | 109,712 |
| half right (2 of 3) | 7 | 45,872 |
| oracle | 6 | 39,200 |

all bit-exact on the board.

BitNet-large on the board, kmax 4, drafts from prompt lookup (n-gram match
in the text so far): "The capital of France is the capital of the country,
the capital of the world" - 11 tokens in **9 weight passes instead of 12**
(2 prefill passes; run 4 accepted " of", run 9 accepted " of the" and added
" world"). ~206 s per pass when the Mac stayed awake (the wall time, 22820 s,
includes hours of idle sleep - long runs now go under `caffeinate`).

**Classifier format** (`models/head_eval.py`: integer variants computed
exactly as the MXU does; "top1" = how often the argmax equals the fp32
classifier's, i.e. greedy decoding agrees with the full-precision model at
that step; GPTQ calibrated on C4, scored on held-out text):

| BitNet 3B classifier | MB/pass | TinyStories d ppl | top1 | WikiText-2 d ppl | top1 |
|----------------------|---------|-------------------|------|------------------|------|
| int8 absmax | 102.4 | +0.08% | 98.7% | +0.09% | 98.5% |
| int4 absmax (old default) | 51.2 | +1.46% | 93.4% | +1.23% | 92.2% |
| int4 GPTQ + clip search | 51.2 | +0.70% | 95.4% | +0.94% | 94.8% |
| **int8 ids < 4096 + int4 GPTQ** | **57.8** | **+0.50%** | **97.1%** | **+0.56%** | **96.3%** |

The split keeps int8 rows for the 4096 lowest token ids (the most frequent
BPE pieces) and is most of int8's fidelity for 13% of its extra bytes (+0.9%
time per pass). On BitNet-large (TinyStories) the int4 absmax head costs
+2.09% ppl and 91.1% agreement and flips "The capital of France is" from
" Paris" (fp32 margin only +0.08) to " the"; GPTQ + clip search +0.35% / 96.5%.

**Draft model for the 3B** (`models/draft_eval.py`, teacher-forced on
held-out text: alpha = P(draft's greedy token = the 3B's); tokens per weight
pass simulated from the per-position agreement, prefix acceptance):

| draft | set | alpha | kmax 2 | kmax 4 | kmax 8 |
|-------|-----|-------|--------|--------|--------|
| BitNet-large (0.7B) | TinyStories | 0.761 | 1.76 | 2.77 | 3.68 |
| BitNet-large (0.7B) | WikiText-2  | 0.724 | 1.72 | 2.64 | 3.41 |
| BitNet-xl (1.3B)    | TinyStories | 0.791 | 1.79 | 2.91 | 4.04 |
| BitNet-xl (1.3B)    | WikiText-2  | 0.746 | 1.75 | 2.73 | 3.63 |

The draft runs on the host and only proposes; the FPGA's 3B computes every
emitted token (output identical to plain greedy decoding on the chip).

**Weight entropy** (3B, all 3.22 G ternary weights): 35-44% zeros; 1.576
bit/weight per trit, 1.566 for the 5-trit groups the base-3 bytes hold,
1.570 conditioned on the previous weight. Base-3 packing spends 1.600, so an
entropy coder could save at most 2.1% of the wire bytes - not worth a
hardware decoder.

stories260K: "Once upon a time, there was a little girl named Lily. She loved to
play outside in the park. One day, she saw a big, red ball."

stories15M: "Once upon a time, there was a little girl named Lily. She loved to
play with her toys and sing songs. One day, she heard her mommy and daddy
talking about a fun day they were going to have a marriage. Lily didn't know
what a marriage was, but she knew it sounded fun. ..."

## Bring-up notes

- SDRAM read capture depends on the clock: 72 MHz rising edge at CL+1
  (RD_LAT 3); 54 MHz falling edge (RD_LAT 3, CAP_NEG 1). Rising edge at 54
  MHz with RD_LAT 2 or 3 fails (the valid window falls between the edges).
- nextpnr prints two "Max frequency" lines; the second (post-route) is the
  real one. The 54 MHz build closes at 105 MHz, the 72 MHz build at 117 MHz
  (DSP paths are not timed by nextpnr).
- A 72 MHz bitstream gave wrong text: it was synthesized from a ctrl.sv
  that used a signal before declaring it - iverilog rejects that, yosys
  silently accepted it. Rebuilt after the fix.
