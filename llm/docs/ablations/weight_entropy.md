# Ablation: could an entropy coder shrink the weight stream?

**Question.** The 3B's ternary weights are 93% of the bytes streamed each
weight pass. They go base-3 packed: 5 trits per byte, 1.6 bits per weight.
If the weights were far from uniform (many zeros, or correlated neighbours),
an entropy coder could send fewer bits.

**Answer.** No. The 3B's 3.22 G ternary weights carry 1.566 bits per weight
even counting the 5-trit groups jointly, against the 1.600 base-3 packing
spends: the best possible coder would save 2.1% of the wire bytes. A
hardware entropy decoder (Huffman/ANS on the FPGA) is not worth its area.

## Results (BitNet b1.58 3B, all 26 layers)

| projection | zeros | H1 (per trit) | H5/5 (5-trit groups) | H(next \| prev) |
|------------|-------|---------------|----------------------|-----------------|
| q    | 43.10% | 1.5527 | 1.5128 | 1.5285 |
| k    | 43.58% | 1.5491 | 1.5016 | 1.5184 |
| v    | 39.60% | 1.5663 | 1.5518 | 1.5579 |
| o    | 38.52% | 1.5740 | 1.5612 | 1.5676 |
| gate | 35.31% | 1.5832 | 1.5827 | 1.5830 |
| up   | 35.50% | 1.5828 | 1.5818 | 1.5824 |
| down | 35.25% | 1.5836 | 1.5836 | 1.5836 |
| **all** | | **1.5757** | **1.5659** | **1.5698** |

bits per weight; base-3 packing = 1.600, log2(3) = 1.585.

## Observations

- Absmean ternarization puts 35-44% of weights at zero and splits the rest
  evenly between +1 and -1, which is close to the maximum-entropy split.
- q and k have the most structure (43% zeros, and the 5-trit groups are
  0.04 bit/weight below the per-trit entropy), but they are only ~22% of the
  3B's ternary weights.
- Zero-skipping would save MACs, not bandwidth - and the chip is link-bound,
  so it would not change the pass time (docs/performance.md).

## Reproduce

```sh
.venv/bin/python studies/weight_entropy.py 3B          # ~5 min, one tensor in RAM at a time
```
