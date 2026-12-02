# Several positions per weight pass: prefill and speculative decoding

For a streamed model every run of the program costs one full pass of the
weights over the link - 549 s for the 3B - no matter how much the chip
computes with them. The chip is idle 95% of a pass (docs/performance.md), so
the way to go faster is to make each pass serve more positions. TLLM does it
in three ways, all with the same mechanism: a **batch** of up to 15 positions
per run.

## The mechanism: batches and LOOPK

A batched program (`BitnetProgram(kmax=K)`) starts with `SETK K`. For every
weight chunk it reads from the ring, it loops over the batch's positions with
`LOOPK rw=1`: each iteration rewinds the ring to the chunk's start, so all
positions use the same streamed words, and the credit is held until the loop
exits (docs/memory.md). Per-position vectors (the residual stream, the FFN
intermediate) live in per-position SDRAM slots (`base_k`, `ks_sd`); the KV
cache gets one row per position as usual. The classifier is streamed in row
chunks, each chunk's argmax merged into the per-position best (key, index)
the controller keeps in LUT RAM.

## 1. Prefill

Inside the prompt a run covers min(kmax, prompt tokens left) positions. Only
the last prompt position needs the classifier (`LOOPK pred=1`, SKIP_PROMPT on
earlier batches). BitNet-large's 6-token prompt: one pass (206 s) instead of
six (1078 s).

## 2. Speculative verification

In generation a run covers the current token plus up to KMAX-1 (at most 14) **drafts** - guesses
of the following tokens. The chip computes its own argmax at every position of
the batch, then at END:

- draft[0] is accepted if it equals the chip's argmax after the current
  token; draft[1] if it equals the argmax after draft[0]; and so on - the
  longest matching prefix;
- the chip emits the accepted drafts and then its own argmax after them;
- the next run continues at the newest token (the KV rows of rejected drafts
  are simply overwritten later).

**Why the output is unchanged.** Every emitted token is the chip's own argmax
given the tokens before it, exactly what plain greedy decoding would emit; the
drafts only decide how many of those tokens one pass can confirm. A wrong
draft costs nothing but the positions it occupied. Every board run is checked
against plain greedy decoding in the reference.

## 3. Drafts in the run that ends the prompt

The run that finishes the prompt usually has room left (the 3B's 6-token
prompt in a kmax-8 batch leaves 2 positions). In speculative mode that run
also carries drafts after the prompt's last token: `SETK` waits for the
host's `D` (state S_WAITK), sizes the batch as prompt tokens left + drafts,
and acceptance reads the predictions from offset `aoff = PLEN-1-POS` instead
of 0. Without drafts every expression reduces to the plain behaviour. With
oracle drafts this saved one pass of five on the tiny test model.

## 4. Tree verification

A chain wastes the pass when its first guess is wrong: the pass yields one
token, however good the rest was. A **tree** spends some slots on
alternatives - the draft model's second choice after the current token, a
branch after that - and the chip keeps the longest path its own predictions
confirm (docs/ablations/tree_drafts.md: 7 passes instead of 10 for a story,
the chain's 10 for factual text, replayed on the 3B's board outputs).

Each batch slot is one node; its parent sits in an earlier slot. Long-context
mode already compiles a program per run, so the tree costs little hardware:

- **RoPE at the node's depth, attention to its ancestors only.** Before the
  run the host writes a *tree table* (`W`): per slot its RoPE row (position P
  + depth) and a 16-entry mask over the batch, 0 for the slot itself and its
  ancestors, -1e9 elsewhere. The run's program loads the slot's row with
  position-stride addressing and adds the mask to the attention scores before
  the softmax (`BitnetProgram(tree=True)`, `tree_rows`). The VPU's exp turns
  -1e9 into exactly 0, so a masked slot adds exact zeros.
- **Bit-exact only when aligned.** The VPU sums the softmax's exponentials in
  8 interleaved partial sums (element i into sum i mod 8). A node computed in
  slot s instead of at its depth d moves its ancestors' terms into other
  partial sums than plain decoding would, and the last bit can differ: the
  first board run of an unaligned tree matched every token but differed from
  plain decoding in one K scale by 1 ulp - exactly what the reference
  simulator computes for that tree. So the host lays trees out with slot =
  depth (mod 8): depth d in slot d (the main chain, which can still use all
  14 slots) or in slot d + 8 (a second node at that depth, any parent one
  level up - it takes the slot the chain would use for depth d + 8), and
  placeholders in unused slots (`tllm.host.tree.aligned_layout`,
  `grow(align=8)`). Then every token
  and K/V word is plain decoding's, in the reference simulator
  (`tests/test_tree.py`) and on the board (`hostkv_smoke.py tree`).
- **The host decides.** In tree mode (`V 7`) the chip does not compare drafts:
  it reports its prediction at every slot from the current token on, then
  0xFFFE, and starts each run at the position the host sends (`P pos`; `P
  0xFFFF` ends generation). The host walks the tree (`tllm.host.tree.walk`),
  keeps the confirmed path and reads the K/V of the path's slots back to
  their positions.
- **The drafts.** `tllm.host.tree.TreeDrafter` grows the tree best-first by
  the draft model's path probability, sharpened (temperature 0.5) so the tree
  stays as deep as a chain where the draft model is right, keeping only
  nodes the aligned layout can place; each node is one draft-model step with
  the tree's attention mask, the same work as a chain.

## Where the drafts come from

| source | how | cost |
|--------|-----|------|
| prompt lookup (`--spec`) | find the last 1-4 tokens earlier in the text, propose what followed them (`lookup_drafts`) | free; helps only repetitive text |
| a host draft model (`--draft xl`) | a smaller BitNet (xl 1.3B or large 0.7B) in float on the Mac proposes its greedy continuation (`DraftModel`); its KV cache is resynchronised to the accepted text each run | ~1 s per drafted token on the CPU, under 2% of a pass |

The draft model only guesses; the FPGA's 3B decides every token. Choice of
draft model: docs/ablations/draft_models.md.

## Protocol

`V 1` enables speculative mode. For every token-emitting run the host sends
`D n tokens...` (n may be 0) before that run's weights; after the run the
chip sends the emitted tokens and 0xFFFE. The host waits for 0xFFFE before
choosing the next drafts (docs/host_link.md). `V 3` makes prefill runs wait
and end with 0xFFFE too; long-context mode uses it to swap programs and read
K/V between runs (docs/long_context.md).

## Results

| model | drafts | result |
|-------|--------|--------|
| tiny test model, 16 tokens, kmax 4 | none / half right / oracle | 17 / 7 / 5 passes, all bit-exact |
| BitNet-large, kmax 4 | prompt lookup | 11 tokens in 9 passes instead of 12 |
| BitNet 3B, kmax 8, "The capital of France is" | BitNet-xl | **20 tokens in 5 passes, 137 s/token**, 20/20 = reference |
| BitNet 3B, kmax 8, "Once upon a time" | BitNet-xl | 25 tokens in 11 passes (2.3 per pass, 242 s/token) |
| BitNet 3B, kmax 15, "Once upon a time", K/V on the host | BitNet-xl, a tree (aligned) | **the same 25 tokens in 8 passes (3.1 per pass), 178 s/token** |
| BitNet 3B, kmax 15, "The capital of France is", K/V on the host | BitNet-xl, a tree with prompt lookup as its main chain | **60 tokens in 8 passes (7.5 per pass), 74.5 s/token** |

Story text has more free choices (adjectives, names) where the draft model
guesses differently from the 3B; factual text drafts better. Pass-by-pass
breakdowns: docs/ablations/tokens_per_pass.md.

## Code

- chip: `hw/rtl/control/ctrl.sv` (SETK, LOOPK, S_WAITK / S_WAITD, S_ACC /
  S_EMIT / S_NEXT; tree mode: every slot's prediction, `pos` from `P`),
  `hw/rtl/io/host_if.sv` (`V`, `D`, `P`, the draft RAM)
- reference: `tllm/iss/machine.py` (`run(..., drafts=...)`, `run(..., tree=...)`)
- compiler: `tllm/compiler/bitnet.py` (`_program_prefill`, chunked classifier,
  `tree=True` and `tree_rows`)
- host: `tllm/host/stream.py` (`lookup_drafts`, `DraftModel`, `run_hostkv(tree=...)`),
  `tllm/host/tree.py`, `scripts/run_streamed.py`
- tests: `make sim-prefill sim-spec sim-spec-split sim-tree`, `tests/test_tree.py`,
  `scripts/board/spec_smoke.py`, `scripts/board/hostkv_smoke.py tree`
