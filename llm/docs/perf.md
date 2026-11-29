# Performance model

Two measured bandwidths decide everything (docs/link.md, docs/sdram.md):

- SDRAM streaming: 278 MB/s at 72 MHz (one 32-bit word per clock, 97% of peak)
- host -> FPGA link: 0.784 MB/s

Per token the chip reads every weight once. The MXU consumes one weight
word per clock, so for SDRAM-resident models compute and memory are the
same number: words of weights per token / 72 M words/s. VPU work adds
~25% for small models (measured in RTL simulation on stories260K: 793k
cycles for 8 positions = 99k cycles/position, of which MXU 63%, VPU 27%,
DMA 4%, control 6%).

| model | weights/token | bound | expected |
|-------|---------------|-------|----------|
| stories260K int8 | 273 KB | SDRAM + VPU | ~1.4 ms/token, ~700 tok/s (RTL sim: 99k cycles/token at 72 MHz) |
| stories15M int4  | 7.8 MB  | SDRAM | ~28 ms MXU + VPU -> ~30 tok/s |
| BitNet b1.58 large | 161 MB on the wire | link | ~205 s/token |
| BitNet b1.58 3B  | 695 MB on the wire | link | ~890 s/token |

The host round trip (1-6 ms) is paid once per generation, not per token:
the chip feeds its own sampled token back.

## Levers, in order of payoff for the 3B

1. **More tokens per weight pass** - done. Prompt prefill (on the board:
   BitNet-large's 6-token prompt in 206 s instead of 1078 s, the 3B's in one
   889 s pass) and speculative verification (on the board, bit-exact: 2.4-2.8x
   fewer passes with good drafts). Per-position state lives in SDRAM slots;
   every weight chunk is re-read from the ring once per position.
2. **A faster weight store.** A microSD card in SD 4-bit mode (~20 MB/s)
   would be ~25x the USB link; the slot is empty today (docs/link.md).
3. **Fewer bits on the wire.** Already base-3 (1.6 bit/weight); entropy of
   absmean-ternary weights is ~1.58 bit, so little is left there.
   The int4 lm_head is 7% of the 3B's bytes.
4. **SDRAM clock.** 90-108 MHz works except for a write/command timing
   margin (docs/sdram.md); +25-50% for resident models.
