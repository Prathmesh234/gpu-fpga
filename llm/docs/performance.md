# Performance model

Two measured bandwidths decide everything:

- **SDRAM**: one 32-bit word per clock - 216 MB/s at 54 MHz, 288 MB/s on the 72 MHz chip
  (278 MB/s measured at 72 MHz, docs/ablations/sdram_clock.md);
- **host -> FPGA link**: 1.29 MB/s (12.9 Mbaud, docs/ablations/link_rates.md).

The MXU consumes one weight word per clock, so for a resident model compute
and memory are the same number: weight words per token / clock rate, plus the
VPU's work (~25% for small models).

## Per model

| model | regime | bytes per token or pass | bound | measured |
|-------|--------|-------------------------|-------|----------|
| stories260K int8 | resident | 273 KB/token | SDRAM + VPU; above 54 MHz the USB token round trip | 541 tok/s (406 at 54 MHz) |
| stories15M int4 | resident | 7.8 MB/token | SDRAM | 32.3 tok/s at 72 MHz (24.2 at 54 MHz) |
| BitNet-large | streamed | 161.4 MB/pass | link | 125 s per pass |
| BitNet 3B | streamed | 704.2 MB/pass | link | 549 s per pass; 84 s/token on a 60-token answer (kmax 12, xl drafts + lookup, K/V on the host) |

## Where the time goes in a 3B pass

| component | time per pass | share |
|-----------|---------------|-------|
| link: 704 MB at 1.29 MB/s | 546 s | 99.5% |
| MXU: 3.2 G weights / 16 per word / 54 MHz, x up to 12 positions | ~44 s at kmax 12 (overlapped with streaming) | hidden |
| VPU, DMA, control | a few seconds | hidden |
| host: draft model (xl, 7 drafts) + round trip | ~7 s | ~1% |

The chip waits for the link more than 95% of every pass, which is why more
positions per pass (docs/speculative.md) is almost free and faster units
would not help the 3B at all.

## Levers for the 3B

| lever | status | effect |
|-------|--------|--------|
| prefill: the prompt in one pass | done | first token in 1 pass instead of one per prompt token |
| speculative verification + drafts in the prompt-finishing run | done | 2.3-4.0 tokens per pass |
| a host draft model (BitNet-xl) | done | ~10% more tokens per pass than BitNet-large |
| link at the bridge's real 12.9 Mbaud | done | 1.65x (890 -> 549 s per pass) |
| fewer bits per weight | measured, not worth it | an entropy coder would save at most 2.1% (docs/ablations/weight_entropy.md) |
| classifier format | done | the best accuracy for +0.9% bytes (docs/ablations/classifier.md) |
| **a faster weight store: microSD** | reader built and verified in simulation, host tooling written and tested without a card (docs/microsd.md); needs a card in the board's empty slot | SD 4-bit mode up to ~20 MB/s: 10-15x the link, ~35-55 s per 3B pass |
| a second channel over the bridge's JTAG interface | measured, not tried | the bridge runs JTAG at 6 MHz at most (0.75 MB/s raw; a bitstream load moves 0.33 MB/s); user logic could only receive it with `gowin_pack --jtag_as_gpio`, which leaves the FPGA unprogrammable until power-off - at best ~1.5x the link, and needs someone at the board to recover |
| larger batches (kmax up to 15) | done | kmax 12 + prompt lookup where it agrees with xl: 9 passes instead of 13 for a 60-token answer (86 instead of 123 s/token); a story gains ~10% (docs/ablations/draft_models.md) |
| longer context than 32 | **done** (docs/long_context.md): the 3B 60/60 tokens bit-exact to position 66 at 123 s/token | the KV cache in the Mac's RAM: ~3.2 s of readback per final position over the 54 KB/s return path, plus 0.18 MB of past K/V per past position per pass (+2.5% at position 100, +6% at 250) |
| K/V readback in the background (`Y`) | done (docs/long_context.md) | the readback (3-58 s a pass) runs during the next pass: 84 instead of 86 s/token; essential once a card shortens the pass |
| a tree of drafts instead of a chain | done (docs/speculative.md): bit-exact when laid out with slot = depth (mod 8) | replayed: 8 passes instead of 10 for a 25-token story, the chain's 10 for a factual answer (docs/ablations/tree_drafts.md) |
| wider batches (5-bit slot index, ~25 slots) | measured, not built (docs/ablations/tree_drafts.md) | at most ~9% fewer passes in the replay, for a halved weight ring |
| faster prefill of long prompts | not built | a prompt takes one pass per 15 tokens (100 tokens: 7 passes, ~65 min before the first token). Prefill positions are final at once, so their K/V could be read back layer by layer during the run: a slot then needs 2 layers of KV store instead of 26 (25K instead of 65K words) and SDRAM would hold ~40 - with a 6-bit slot index, a 100-token prompt in 3 passes |
| drafting from the 3B's own hidden state (EAGLE-style head on the host) | not built | the chip could send each slot's final hidden state back (3.2 KB, 0.05 s); a small head trained on the 3B's features drafts far better than a separate small model in the literature - but it needs training (the float 3B's features on a corpus, an optimizer on the Mac) |

## Levers for the resident models

- 72 MHz instead of 54 MHz (+33%): bit-exact on placements that pass `make
  qualify` (stories15M 32.3 tok/s). Most placements above 54 MHz fail on the
  board although nextpnr passes them, so each is qualified (docs/bringup.md).
- A phase-shifted SDRAM clock for 90-108 MHz (+25-50% bandwidth).
- stories15M at int8 with a 4096-id classifier: better accuracy (+0.45% ppl
  instead of +37%) at about the same bytes per token.
