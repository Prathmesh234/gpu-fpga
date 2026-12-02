# Ablation: tokens per weight pass (prefill and speculative decoding)

**Question.** A streamed model costs one full weight pass (the whole model
over the link) per run of the program. The chip can process up to 8
positions per pass (docs/speculative.md). How many tokens per pass do
prefill and speculative decoding actually deliver on the board?

**Answer.** Prefill: the whole prompt (up to 8 tokens) in one pass, 5.2x
faster to the first token on BitNet-large. Speculative decoding: 4.0 tokens
per pass for the 3B with BitNet-xl drafts (20 tokens in 5 passes). Every
board run is bit-exact against plain greedy decoding in the reference.

## Prefill: the prompt in one pass

BitNet-large, prompt "The capital of France is" (6 tokens incl. BOS):

| | passes to the first token | time |
|---|---|---|
| position by position (kmax 1) | 6 | 1078 s |
| prefill, kmax 8 | **1** | **206 s** (5.2x) |

(0.784 MB/s link at the time; the same token " the" both ways.)

## Speculative decoding, tiny model in RTL and on the board

Tiny BitNet-shaped test model (`tllm/testing.py`), 16 tokens, kmax 4
(`scripts/board/spec_smoke.py`), every run bit-exact vs the reference:

| drafts | weight passes | ring words streamed |
|--------|---------------|---------------------|
| none | 17 | 109,712 |
| half right (2 of 3) | 7 | 46,064 |
| oracle (the true continuation) | **5** | 32,720 |

Before drafts were allowed in the prompt-finishing run, oracle drafts needed
6 passes: that run now verifies drafts too and emits 3 tokens.

## BitNet-large, prompt lookup (no draft model)

kmax 4, drafts = the continuation of an earlier occurrence of the last
tokens: "The capital of France is the capital of the country, the capital
of the world" - 11 tokens in **9 passes instead of 12** (pass 4 accepted
" of", pass 9 accepted " of the" and added " world").

## BitNet 3B, BitNet-xl drafts, kmax 8

`scripts/run_streamed.py 3B "The capital of France is" 20 --kmax 8 --seq 32
--chunk 576 --ochunk 800 --draft xl --cls gptq-mse --cls-split 4096`:
20 tokens in **5 passes** (549 s each, 2746 s total, 137 s/token), all equal
to the reference.

| pass | positions | drafts from xl | chip emitted |
|------|-----------|----------------|--------------|
| 1 | 0-7 (prompt + 2 drafts) | " Paris" "," | " Paris" + "." |
| 2 | 7-14 | " It is the largest city in France" | all 7 + " and" |
| 3 | 15-22 | " the capital of the French Republic." | " the" + " second" |
| 4 | 17-24 | " largest city in the European Union." | " largest city in" + " Europe" |
| 5 | 21-28 | ". It is also the capital of" | ". It is" + " the" |

Tokens per pass: 2, 8, 2, 4, 4 (mean 4.0; the teacher-forced estimate was
3.6-4.0, docs/ablations/draft_models.md).

Same configuration, prompt "Once upon a time": ", there was a little girl who
lived in a little house in the woods. She had a pet dog named Pig." - 25
tokens in **11 passes** (6040 s, 242 s/token), all equal to the reference.
Tokens per pass: 4, 1, 1, 2, 3, 3, 1, 5, 1, 1, 3 (mean 2.3). The draft model
guessed differently at most "free" choices (" young" for " little", " was"
for " lived", " a" for " the", the dog's name), and near the end of the
32-position context fewer drafts fit (passes 10-11 carried 6 and 5).

**Teacher-forced agreement overestimates free generation on stories.** On
TinyStories validation text the draft and the 3B agree 79% of the time
(predicting 4.0 tokens per pass), but generating its own story the 3B makes
choices the draft does not share. Factual continuations, where the likely
next tokens are few, reach the estimate; creative text gets about 2.3.

## Reproduce

```sh
make sim-prefill sim-spec sim-spec-split          # RTL: bit-exact vs the reference
make board-test                                   # includes spec_smoke none/half/oracle
.venv/bin/python scripts/run_streamed.py large "The capital of France is" 10 --kmax 4 --spec
.venv/bin/python scripts/run_streamed.py 3B "The capital of France is" 20 --kmax 8 --seq 32 \
    --chunk 576 --ochunk 800 --draft xl --cls gptq-mse --cls-split 4096      # ~46 min
.venv/bin/python scripts/reference/run_bitnet.py 3B "The capital of France is" 20 --seq 32 --kmax 8 \
    --chunk 576 --ochunk 800 --lmchunk 512 --cls-quant gptq-mse --cls-split 4096 --vpu ref --no-float
```

## BitNet 3B, 60 tokens with the KV cache on the host

The run in docs/long_context.md, `--hostkv --seq 256`, otherwise as above;
seconds = streaming + K/V readback:

| pass | positions | drafts from xl | chip emitted | seconds |
|------|-----------|----------------|--------------|---------|
| 1 | 0-7 | " Paris," | " Paris." (2) | 550 + 22 |
| 2 | 7-14 | " It is the largest city in France" | all 7 + " and" (8) | 549 + 26 |
| 3 | 15-22 | " the capital of the French Republic." | " the second" (2) | 550 + 6 |
| 4 | 17-24 | " largest city in the European Union." | " largest city in Europe" (4) | 551 + 13 |
| 5 | 21-28 | ". It is also the capital of" | ". It is the" (4) | 551 + 13 |
| 6 | 25-32 | " capital of the French Republic and the" | " capital of the country" (4) | 552 + 13 |
| 7 | 29-36 | " and the largest city in the European" | all 7 + " Union" (8) | 552 + 26 |
| 8 | 37-44 | ". It is also the seat of" | ". It is the" (4) | 553 + 13 |
| 9 | 41-48 | " seat of the French government and the" | " capital" (1) | 554 + 3 |
| 10 | 42-49 | " of the French Republic and the capital" | " of the country" (3) | 557 + 10 |
| 11 | 45-52 | " and the largest city in the European" | all 7 + " Union" (8) | 554 + 26 |
| 12 | 53-60 | ". It is the capital of the" | all 7 + " country" (8) | 556 + 26 |
| 13 | 61-68 | " and the largest city in the European" | 8 (4 needed for 60) | 556 + 0 |

4.6 tokens per pass over the run. Four of the 13 passes accepted all 7
drafts and hit the kmax 8 cap - on text this repetitive a larger batch would
pay off; the story prompt (2.3 per pass) never reached it.

## BitNet 3B, the same 60 tokens with batches of up to 12

`--kmax 12 --lookup` (BitNet-xl drafts, replaced by prompt lookup where the
two agree on the first token), host-held KV, the 54 MHz chip; seconds =
streaming + K/V readback. Exactly the passes `studies/draft_replay.py`
predicted.

| pass | positions | chip emitted | seconds |
|------|-----------|--------------|---------|
| 1 | 0-11 | " Paris." (2) | 553 + 22 |
| 2 | 7-18 | " It is the largest city in France and the second" (10) | 549 + 32 |
| 3 | 17-28 | " largest city in Europe" (4) | 550 + 13 |
| 4 | 21-32 | ". It is the" (4) | 551 + 13 |
| 5 | 25-36 | " capital of the country" (4) | 551 + 13 |
| 6 | 29-40 | all 11 + 1 (12) | 552 + 39 |
| 7 | 41-52 | " capital" (1) | 553 + 3 |
| 8 | 42-53 | all 11 + 1 (12) | 561 + 39 |
| 9 | 54-65 | all 11 + 1 (12; 11 needed) | 555 + 0 |

60 tokens in 9 passes (6.7 per pass) instead of 13, 5148 s instead of 7381 s.

The same run with the K/V read back during the next pass (`Y`, the chip with
the background read engine, 54 MHz): the same tokens in the same passes,
**5014 s**. Seconds = the pass (its stream and, before it, the draft model);
the previous pass's readback ran inside it and the stream never waited:

| pass | chip emitted | seconds | readback inside it |
|------|--------------|---------|--------------------|
| 1 | 2 | 551 | - |
| 2 | 10 | 557 | 28 s |
| 3 | 4 | 559 | 43 s |
| 4 | 4 | 555 | 16 s |
| 5 | 4 | 557 | 15 s |
| 6 | 12 | 557 | 16 s |
| 7 | 1 | 559 | 58 s |
| 8 | 12 | 559 | 3 s |
| 9 | 12 | 560 | 58 s |
Reading back up to 12 positions costs up to 39 s (7% of a pass) - the
host-held cache's price for big batches.

## BitNet 3B, the story with a tree of drafts

`scripts/run_streamed.py 3B "Once upon a time" 25 --kmax 15 --seq 256 --chunk 576
--ochunk 800 --draft xl --cls gptq-mse --cls-split 4096 --hostkv --tree` (the 54
MHz chip with tree mode): each pass verifies the current token and a 14-node
tree, laid out so the output stays plain decoding's (docs/speculative.md).

| pass | positions | chip confirmed | seconds |
|------|-----------|----------------|---------|
| 1 | 0-14 | 5 (the prompt's 5 slots + a 10-node tree) | 551 |
| 2 | 9-23 | 3 | 555 |
| 3 | 12-26 | 3 | 556 |
| 4 | 15-29 | 3 | 556 |
| 5 | 18-32 | 1 | 557 |
| 6 | 19-33 | 5 | 557 |
| 7 | 24-38 | 2 | 557 |
| 8 | 26-40 | 3 | 557 |

25 tokens in 8 passes (3.1 per pass) instead of 11 with a chain: 4446 s, 178
s/token, the same tokens.

## BitNet 3B, the 60-token answer with a tree and prompt lookup

The same command as the 60-token runs with `--kmax 15 --tree --lookup`: the
prompt-lookup continuation is the tree's main chain where the draft model's
first choice agrees, the model's alternatives around it (aligned).

| pass | chip confirmed | seconds |
|------|----------------|---------|
| 1 | 2 | 549 |
| 2 | 10 | 576 (drafting slowed by a study running beside it) |
| 3 | 4 | 562 |
| 4 | 7 | 554 |
| 5 | 1 | 555 |
| 6 | 9 | 556 |
| 7 | 15 | 558 |
| 8 | 15 (12 needed) | 561 |

60 tokens in 8 passes (7.5 per pass), 4470 s = 74.5 s/token, exactly the
replay's passes and the same tokens as every earlier run.
