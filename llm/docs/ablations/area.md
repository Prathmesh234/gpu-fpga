# Ablation: fitting the chip into the GW2AR-18 (area)

**Question.** The GW2AR-18 has 20,736 LUT4s, 15,552 flip-flops, 46 block RAMs
and 48 18x18 multipliers. Each feature costs logic; when does the design stop
placing, and what was cut to keep it in?

**Answer.** nextpnr-himbaechel stops finding a legal placement at about
87-88% of the LUT positions (LUT4s and ALU carry cells share them). The chip
went through three such walls; it now sits at **84.8%** (13,651 LUT4 + 3,930
ALU) with drafts in the prompt-finishing run, the 12.9 Mbaud link and the
split classifier - and still closes at 114 MHz post-route against its 54 MHz
target.

## Current utilisation (bitstream tllm54h)

| resource | used | of | % |
|----------|------|----|---|
| LUT4 | 13,651 | 20,736 | 65% |
| ALU (carry chains, share LUT positions) | 3,930 | 15,552 | 25% |
| LUT4 + ALU | 17,581 | 20,736 | 84.8% |
| MUX2_LUT5 | 1,235 | 10,368 | 11% |
| DFF | 8,680 | 15,552 | 55% |
| BSRAM (18 Kbit) | 34 | 46 | 73% |
| RAM16SDP4 (LUT RAM) | 28 | 648 | 4% |
| MULT18X18 | 19 | 48 | 39% |
| MULT9X9 | 12 | 96 | 12% |

Post-route Fmax 114.3 MHz (target 54 MHz; DSP paths are not timed).

## The three walls

| when | symptom | cut | after |
|------|---------|-----|-------|
| first full chip (resident + streamed) | ~95% of slices, P&R fails | MXU fp32 accumulate removed (residual adds moved to the VPU); DMA dequantization routed through the MXU's post stage instead of its own fp32 units; controller scalar-register reads reduced to 2 ports; host_if `/5` divider removed; 64-bit reply register; IMEM written in 32-bit lanes | ~79% |
| speculative verification | 87% of LUT positions, "Unable to find legal placement" | per-position best (key, index) x 8 and the 8 drafts moved from registers + muxes into LUT RAM (16 RAM16SDP4), one state-selected read port each | 86.7% |
| drafts in the prompt-finishing run | 87.8% | `kmax`/`batch`/`K` arithmetic narrowed to 4 bits (the chip keeps state for 8 positions; the compiler asserts kmax <= 8), the new acceptance compare in 5 bits, VPU and DMA busy counters dropped (diagnostics; the 3B's passes overflowed them) | 84.8% |

The controller alone after the last cut: 2.60k LUT + 680 ALU, the same LUTs
and 14% fewer ALU cells than before the feature (2.60k + 793). (A first
measurement of 2.42k LUT was taken before the part-select fix below: the X
bits let synthesis delete logic.)

## Lessons

- Placement failure, not timing, is the limit on this part; check
  `LUT4 + ALU` against ~87% before adding features, and try another placement
  seed (`SEED=2`) when close to the wall.
- Narrowing a register needs every part-select reviewed: the first narrowing
  left `batch[PR_AW-1:0]` (bits that no longer existed), which read as X in
  simulation and hung both full-chip tests at the first prompt advance;
  `iverilog -Wall` (`make lint`) flags it.

## Reproduce

```sh
make bitstream                 # prints LUT4/ALU/DFF/BSRAM/MULT and both Max frequency lines
# one module alone (e.g. the controller):
source ~/Tools/oss-cad-suite/environment
yosys -p "read_verilog -defer -sv -DSYNTH -I hw/rtl/include $(grep -v '^ *//' hw/rtl/chip.f | tr '\n' ' '); \
          hierarchy -top ctrl; synth_gowin -top ctrl; stat"
```
