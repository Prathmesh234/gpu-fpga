# Ablation: a tree of drafts instead of a chain?

**Question.** A weight pass of the 3B verifies a batch of up to 15
positions: the current token and, today, a *chain* of drafts - the draft
model's greedy continuation. Where the draft model is unsure, a *tree* could
spend some slots on alternatives (its second choice, a branch after that),
and the chip would keep the longest path that matches its own greedy tokens.
Would a tree of the same size need fewer passes?

**Answer.** Yes, if the tree is grown on *sharpened* probabilities. Grown
best-first by the draft model's path probability (top-4 children per node,
as in EAGLE-2), a 14-node tree needs **7 passes instead of 10** for the
25-token story, but **12 instead of 10** for the 60-token factual answer,
whose long fully-accepted runs (10-15 tokens in one pass) a bushy tree
cannot reach: the draft model under-rates how often its first choice agrees
with the 3B, so the tree branches too early. With the probabilities
sharpened (temperature 0.5) the tree keeps the chain's depth where drafting
works - **10 passes, as the chain** - and still needs **7 instead of 10** on
the story: 17 passes for both texts instead of 20, 30% fewer where drafts
fail. The draft model does the same work as for a chain (one step per node).

## Method

`studies/tree_replay.py` replays drafting against the tokens the 3B produced
on the board (the cases of `studies/draft_replay.py`). Only those greedy
tokens are needed: a path is accepted exactly when its tokens are a prefix
of the true continuation, so nothing about the 3B off that path matters. The
tree is grown one node at a time; each node runs BitNet-xl once with a tree
attention mask (the past, its ancestors, itself) and RoPE at its depth.
Branching factor 1 is the chain - it reproduces `draft_replay.py`'s BitNet-xl
pass counts exactly (10 for the factual text at kmax 12).

## Results (BitNet-xl drafts, weight passes; tokens per pass in brackets)

| text | kmax | chain | tree, top-4 children | tree, sharpened (temp 0.5) | chain + 3 second choices as leaves |
|------|------|-------|----------------------|----------------------------|------------------------------------|
| factual, 60 tokens | 12 | 10 [2, 10, 4, 4, 4, 12, 1, 3, 12, 8] | 12 [3, 3, 6, 4, 4, 4, 3, 4, 5, 4, 10, 10] | | |
| factual, 60 tokens | 15 | 10 [2, 10, 4, 4, 4, 12, 1, 3, 15, 5] | 12 [4, 5, 3, 4, 4, 4, 3, 5, 5, 4, 11, 8] | **10** [6, 6, 4, 5, 3, 4, 9, 3, 15, 5] | 10 [3, 9, 4, 4, 4, 2, 10, 4, 12, 8] |
| story, 25 tokens | 12 | 10 [5, 1, 2, 3, 3, 1, 5, 1, 1, 3] | 8 [4, 3, 4, 3, 3, 3, 2, 3] | | |
| story, 25 tokens | 15 | 10 [5, 1, 2, 3, 3, 1, 5, 1, 1, 3] | **7** [5, 4, 4, 2, 5, 3, 2] | **7** [5, 6, 3, 3, 3, 2, 3] | 8 [5, 2, 2, 2, 4, 5, 2, 3] |

- The chain's passes that yield a single token (the first draft wrong: four
  of ten on the story) are what a tree fixes - its smallest pass yields 2.
- A chain longer than 12 gains nothing on either text, so at kmax 15 the
  last three slots are nearly free for alternatives - but spending them only
  on second choices as leaves (no draft-model work at all) recovers less
  than a tree (8 passes on the story, not 7).
- Prompt lookup (`with_lookup`) saves the chain one more pass on the factual
  text (9); in a tree it would be one more branch.

## What the chip would need

Each run already has its own program (long-context mode), so a tree costs
little hardware: the slots' RoPE rows from a per-run table, the tree's
attention mask as one VPU add per (slot, head) before the softmax, and a
mode in which the chip reports every slot's argmax and takes each run's
start position from the host, which then walks the tree.

## Reproduce

```sh
.venv/bin/python studies/tree_replay.py --kmax 12 15 --branch 1 4                         # ~1 h
.venv/bin/python studies/tree_replay.py --kmax 15 --branch 4 --temp 0.5 --siblings 3      # ~30 min
```
