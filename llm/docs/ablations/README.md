# Ablations and studies

Every number that shaped a design decision, with the script that produces it.
Each page states the question, the answer, the method, the full results, and
the commands to reproduce them.

| study | question | answer | page |
|-------|----------|--------|------|
| link rates | how fast can the USB bridge go? | its real rates differ from the requested ones; built for the measured 12.905 Mbaud the link is lossless at 1290 KB/s (was 784); back to the Mac the bridge forwards ~80 KB/s whatever the host does, 67.5 KB/s is lossless | [link_rates.md](link_rates.md) |
| SDRAM clock | how fast can the SDRAM run, where to capture reads? | 72 MHz clean (278 MB/s); above it write-side bit errors; 54 MHz needs falling-edge capture | [sdram_clock.md](sdram_clock.md) |
| llama2.c quantization | which formats for the resident TinyStories models? | int8 everywhere costs +0.4% ppl; int4 +6-37% (GPTQ halves it); ternary post-training is useless | [llama2c_quantization.md](llama2c_quantization.md) |
| model sizes | what fits in 8 MiB, what must stream? | stories260K fits; stories15M fits at int8 with its vocabulary pruned to 4096 ids; everything else streams | [model_sizes.md](model_sizes.md) |
| classifier format | which lm_head format for the streamed models? | int8 rows for the 4096 most frequent ids + GPTQ int4: 3B +0.56% ppl, 96.3% argmax = fp32, +0.9% bytes | [classifier.md](classifier.md) |
| draft models | which host model should propose drafts for the 3B, and how many? | BitNet-xl: 3.6-4.0 tokens per pass at kmax 8; replayed on the board's outputs, kmax 12 + agreeing prompt lookup needs 9 passes instead of 13 for 60 tokens | [draft_models.md](draft_models.md) |
| tree drafts | would a tree of drafts (alternatives where the draft model is unsure) beat a chain? | yes, grown on sharpened probabilities: the chain's 10 passes on factual text, 7 instead of 10 on a story (kmax 15, replayed on the board's outputs) | [tree_drafts.md](tree_drafts.md) |
| tokens per pass | what do prefill and speculation deliver on the board? | prompt in one pass (5.2x to first token); 3B 20 tokens in 5 passes | [tokens_per_pass.md](tokens_per_pass.md) |
| weight entropy | could entropy coding shrink the ternary stream? | no: 1.566 bit/weight vs 1.600 sent - at most 2.1% | [weight_entropy.md](weight_entropy.md) |
| area | what fits in the GW2AR-18, what was cut? | placement fails at ~87-88% of LUT positions; the scalar registers in LUT RAM freed 6% of the device: now 79.4%, room for the microSD reader | [area.md](area.md) |

Where the scripts live: `studies/` (offline, host only), `scripts/bringup/`
(board measurements), `hw/bringup/` (the FPGA designs those use).
