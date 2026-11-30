# Ablation: which draft model for speculative decoding of the 3B?

**Question.** Each weight pass of the 3B costs 549 s of link time whether it
verifies one position or eight (docs/speculative.md). A small model on the
host proposes drafts; the chip keeps the ones its own 3B agrees with. Which
draft model buys the most tokens per pass?

**Answer.** BitNet-xl (1.3B): 3.6-4.0 tokens per pass at kmax 8 (WikiText-2 /
TinyStories), ~10% more than BitNet-large (3.4-3.7). Both cost the host about
1 s per drafted token in numpy, negligible next to a 549 s pass. On the board
the 3B with xl drafts produced 20 tokens in 5 passes (4.0 per pass,
docs/ablations/tokens_per_pass.md), as predicted.

## Method

`studies/draft_models.py`, teacher-forced on held-out text: at every
position the draft model's greedy next token is compared with the 3B's
(both conditioned on the same reference prefix). alpha = P(same token).
Tokens per pass is then simulated exactly as the chip accepts drafts: from
each start position, the run of consecutive agreements (at most kmax - 1)
plus the one token the chip always contributes. This uses the measured
per-position agreements, not a geometric model.

The drafts only guess. Every emitted token is the chip's own argmax, so the
output is identical to plain greedy decoding on the chip (docs/speculative.md).

## Results (3B target, fp32 classifiers, 64 documents per set)

| draft | set | alpha | kmax 2 | kmax 4 | kmax 8 |
|-------|-----|-------|--------|--------|--------|
| BitNet-large (0.7B) | TinyStories (16,448 positions) | 0.761 | 1.76 | 2.77 | 3.68 |
| BitNet-large (0.7B) | WikiText-2 (25,013 positions)  | 0.724 | 1.72 | 2.64 | 3.41 |
| BitNet-xl (1.3B)    | TinyStories | 0.791 | 1.79 | 2.91 | **4.04** |
| BitNet-xl (1.3B)    | WikiText-2  | 0.746 | 1.75 | 2.73 | **3.63** |

For reference, the 3B's own greedy token equals the next text token 57.2%
(TinyStories) and 48.0% (WikiText-2) of the time: the drafts agree with the
3B far more often than either agrees with the text.

## Observations

- **kmax: the geometric estimate was too pessimistic.** With alpha ≈ 0.75 a
  geometric chain gives only ~10% from kmax 8 to 16 ((1 - a^K) / (1 - a):
  3.6 -> 3.9). Real acceptance is bursty - whole phrases agree at once - and
  replaying the board's actual outputs (below) gives 13 -> 10 passes (-23%)
  for a 60-token factual answer and 11 -> 10 for a story at kmax 12, nothing
  more at 16. The chip now allows kmax up to 15.
- **Prompt lookup** (drafting by matching the last tokens against earlier
  text, no model) is free but only helps repetitive text: BitNet-large made
  11 tokens in 9 passes with it, against 12 without drafts.
- A bigger draft (e.g. the 3B itself on the host) would be the oracle and
  would make the chip's work pointless; the draft must stay small.

## Replay on the 3B's real outputs: kmax and drafting policy

`studies/draft_replay.py` replays the host's drafting against the tokens the
3B produced on the board (its greedy choices) and counts the weight passes;
with kmax 8 and BitNet-xl it reproduces the board's 13 and 11 passes.

| text | kmax | BitNet-xl | prompt lookup, else xl | xl, lookup where they agree |
|------|------|-----------|------------------------|-----------------------------|
| factual, 60 tokens | 8 | 13 | 16 | 12 |
| | 12 | 10 | 14 | **9** |
| | 16 | 10 | - | - |
| story, 25 tokens | 8 | 11 | 12 | 11 |
| | 12 | 10 | 11 | **10** |

- Prompt lookup alone is worse even on repetitive text: the 3B does not
  repeat a phrase verbatim the first time, and a wrong lookup draft displaces
  a right xl draft.
- Using lookup only where it agrees with xl's first token and offers at least
  two tokens (`tllm.host.stream.with_lookup`, `run_streamed.py --lookup`)
  never did worse than xl and saved a pass on the factual text.

## Reproduce

```sh
.venv/bin/python tllm/models/fetch.py bitnet-large bitnet-xl bitnet-3b
.venv/bin/python studies/classifier_quant.py 3B --eval tinystories wikitext2 --docs 64 --calib c4  # caches 3B states
.venv/bin/python studies/draft_models.py --target 3B --drafts large xl --docs 64               # ~10 min
.venv/bin/python studies/draft_replay.py --kmax 8 12 16                                          # ~15 min
```
