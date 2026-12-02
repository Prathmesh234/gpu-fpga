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
On the chip only trees laid out with slot = depth (mod 8) keep the output
exactly plain decoding's (the VPU's 8 interleaved partial sums, see
Implementation); in that layout a node at depth d sits in slot d or d + 8,
so an alternative at depth d takes the slot the chain would use for depth
d + 8, and it costs one of those passes: **8 instead of 10** on the story, still 10 on the factual
text.

## Ten texts

`--more` adds eight prompts (physics, food, history, advice, code, Q&A, a
list, a story) whose continuations the float 3B generates (40 greedy tokens
each) - a stand-in for the chip's own greedy tokens, fine for comparing
policies. kmax 15, BitNet-xl:

| text | chain | aligned tree | aligned tree + lookup |
|------|-------|--------------|-----------------------|
| factual (board), 60 tokens | 10 (9 with lookup) | 10 | **8** |
| story (board), 25 tokens | 10 | **8** | **8** |
| "The theory of relativity states that" | 9 | **7** | **7** |
| "My favorite food is" (repeats itself) | 5 | 5 | 5 |
| "In 1492, Columbus" | 7 | 7 | 7 |
| "The best way to learn programming is" | 7 | **6** | **6** |
| "def fibonacci(n):" | 9 | **8** | 9 |
| "Q: What is the boiling point of water?" | 8 | 8 | 8 |
| "The three primary colors are" | 11 | **10** | 11 |
| "Once upon a time there was a dragon who" | 10 | 9 | **8** |
| **all, 405 tokens** | **86** (4.71 per pass) | **78** (5.19 per pass) | **77** (5.26 per pass) |

The aligned tree never needs more passes than the chain and needs 9% fewer
over the ten texts. Prompt lookup grown first as the tree's main chain
(`grow(lookup=4, align=8)`) wins the board's factual answer outright - 8
passes, against the chain's 10 and 9 with lookup - and two passes overall,
at the price of one each on two texts where its long continuation was wrong.

### More slots?

kmax is 15 because the controller indexes slots with 4 bits; SDRAM would
hold ~25 slots for the 3B (with a 256K-word ring), and the MXU would still
finish within the stream. Replayed with aligned trees and lookup (three
lanes per depth from 17 slots on), on the eight texts both widths finished:
58 passes at kmax 15, **60 at kmax 20, 53 at kmax 25** - the factual
answer even needs 11 passes at kmax 20 against 8 at 15, as the bigger
budget changes which branches the growth picks. At most ~9% for 5-bit slot
indices and a halved ring: not built.

## On the board

The 3B, "Once upon a time", 25 tokens, `--kmax 15 --seq 256 --hostkv --tree`
(BitNet-xl, aligned trees, the 54 MHz chip): **8 passes, 4446 s = 178
s/token**, tokens per pass 5, 3, 3, 3, 1, 5, 2, 3 - exactly the replay's -
and the same 25 tokens as the chain-drafted run (11 passes, 242 s/token), as
bit-exactness requires.

The 60-token answer with prompt lookup as the tree's main chain
(`--tree --lookup`): **8 passes, 4470 s = 74.5 s/token** (2, 10, 4, 7, 1, 9,
15, 15 tokens - the replay's), against 9 passes and 84 s/token for the chain
with lookup; the same 60 tokens.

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

| text | kmax | chain | tree, top-4 children | tree, sharpened (temp 0.5) | the same, aligned (bit-exact) | chain + 3 second choices as leaves |
|------|------|-------|----------------------|----------------------------|-------------------------------|------------------------------------|
| factual, 60 tokens | 12 | 10 [2, 10, 4, 4, 4, 12, 1, 3, 12, 8] | 12 [3, 3, 6, 4, 4, 4, 3, 4, 5, 4, 10, 10] | | | |
| factual, 60 tokens | 15 | 10 [2, 10, 4, 4, 4, 12, 1, 3, 15, 5] | 12 [4, 5, 3, 4, 4, 4, 3, 5, 5, 4, 11, 8] | **10** [6, 6, 4, 5, 3, 4, 9, 3, 15, 5] | **10** [2, 10, 4, 7, 1, 9, 4, 3, 15, 5] | 10 [3, 9, 4, 4, 4, 2, 10, 4, 12, 8] |
| story, 25 tokens | 12 | 10 [5, 1, 2, 3, 3, 1, 5, 1, 1, 3] | 8 [4, 3, 4, 3, 3, 3, 2, 3] | | | |
| story, 25 tokens | 15 | 10 [5, 1, 2, 3, 3, 1, 5, 1, 1, 3] | **7** [5, 4, 4, 2, 5, 3, 2] | **7** [5, 6, 3, 3, 3, 2, 3] | **8** [5, 3, 3, 3, 1, 5, 2, 3] | 8 [5, 2, 2, 2, 4, 5, 2, 3] |

The aligned tree (depth d in slot d or d + 8, so the chip's output stays
exactly plain decoding's; a chain still uses all 14 slots, an alternative
at depth d costs the chain its slot d + 8) gives up one pass on the
story against the unconstrained tree: 18 passes for both texts instead of
the chain's 20 and the free tree's 17.

- The chain's passes that yield a single token (the first draft wrong: four
  of ten on the story) are what a tree fixes - its smallest pass yields 2.
- A chain longer than 12 gains nothing on either text, so at kmax 15 the
  last three slots are nearly free for alternatives - but spending them only
  on second choices as leaves (no draft-model work at all) recovers less
  than a tree (8 passes on the story, not 7).
- Prompt lookup (`with_lookup`) saves the chain one more pass on the factual
  text (9); in a tree it would be one more branch.

## Implementation

Built (docs/speculative.md, "Tree verification"): each run already has its
own program in long-context mode, so the slots' RoPE rows come from a per-run
tree table the host writes, the tree's attention mask is one DMA and one VPU
add per (slot, head) before the softmax, and in tree mode (`V 7`) the chip
reports every slot's prediction and takes each run's position from the host,
which walks the tree. The chip equals the simulator for every tree (`make
sim-tree`, the board); it equals *plain decoding* bit for bit only for trees
laid out with slot = depth (mod 8), because the VPU sums in 8 interleaved
partial sums - depth d in slot d or d + 8, at most two nodes per depth
(`tllm.host.tree.aligned_layout`). What that constraint costs in passes is
measured below.

## Reproduce

```sh
.venv/bin/python studies/tree_replay.py --kmax 12 15 --branch 1 4                         # ~1 h
.venv/bin/python studies/tree_replay.py --kmax 15 --branch 4 --temp 0.5 --siblings 3      # ~30 min
```
