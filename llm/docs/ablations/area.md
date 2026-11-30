# Ablation: fitting the chip into the GW2AR-18 (area)

**Question.** The GW2AR-18 has 20,736 LUT4s, 15,552 flip-flops, 46 block RAMs
and 48 18x18 multipliers. Each feature costs logic; when does the design stop
placing, and what was cut to keep it in?

**Answer.** nextpnr-himbaechel stops finding a legal placement at about
87-88% of the LUT positions (LUT4s and ALU carry cells share them). The chip
went through three such walls; it now sits at **85.0%** (13,665 LUT4 + 3,954
ALU) with drafts in the prompt-finishing run, the 12.9 Mbaud link and the
split classifier - and closes at 117 MHz post-route against its 68 MHz
target.

## Current utilisation (bitstream tllm67, placement seed 3)

| resource | used | of | % |
|----------|------|----|---|
| LUT4 | 13,665 | 20,736 | 66% |
| ALU (carry chains, share LUT positions) | 3,954 | 15,552 | 25% |
| LUT4 + ALU | 17,619 | 20,736 | 85.0% |
| MUX2_LUT5 | 1,158 | 10,368 | 11% |
| DFF | 8,648 | 15,552 | 56% |
| BSRAM (18 Kbit) | 34 | 46 | 73% |
| RAM16SDP4 (LUT RAM) | 28 | 648 | 4% |
| MULT18X18 | 19 | 48 | 39% |
| MULT9X9 | 12 | 96 | 12% |

Post-route Fmax 116.7 MHz (target 68 MHz; DSP paths are not timed). The same
netlist at 54 MHz (tllm54h) was 13,651 LUT4 + 3,930 ALU, 114 MHz post-route.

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

## The biggest cut: the scalar registers in LUT RAM

A per-module synthesis (`synth_gowin -noflatten`) showed the controller as the
largest block, 2,462 LUT + 682 ALU, and in it the 16 x 32-bit scalar
register file: 512 flip-flops, each behind a write/reset multiplexer, read
through two 16:1 multiplexers. It was a register file only because of its
reset loop. Without the reset (the registers are zero from configuration
and, as before, keep their values across runs; s0 is never written) synthesis
maps it to LUT RAM - two copies of 8 RAM16SDP4, one per read port:

| | LUT | ALU | wide MUX | DFF | RAM16SDP4 |
|---|---|---|---|---|---|
| register file | 9,578 | 3,485 | 1,232 | 8,590 | 28 |
| LUT RAM | **8,223** | 3,485 | 1,100 | **8,078** | 44 |

1,355 LUTs and 512 flip-flops gone for 16 LUT-RAM cells (~64 LUT positions):
**~1,290 LUT positions, 6% of the device**, more than all three earlier cuts
together. Placed: 79.5% of the LUT positions at 54 MHz and 79.4% at 72 MHz,
from 84.9% (116 / 118 MHz post-route). The microSD reader now fits (82.3%,
docs/microsd.md), and the first 72 MHz placement of this netlist that was
tried, seed 2, passed `make qualify` (docs/bringup.md).

## A rewrite that did not pay: the ternary unpacker

Standalone, `tern_unpack` measures 676 LUT + 10 ALU + 544 wide muxes, the
biggest block for its job, so it looked like the next cut: each base-3 digit
is two constant comparisons and a subtraction (no 256-entry table), and byte
i of a 16-byte group always lands in bits 10i..10i+9 (no barrel shifters).
The rewrite measured 131 LUT + 64 ALU standalone, passed `make sim-tern` and
all four streamed full-chip simulations - and made the **chip** bigger:

| unpacker | whole-chip synthesis (LUT / ALU / DFF) | placed (LUT4 + ALU) |
|----------|-----------------------------------------|---------------------|
| table + shifters (kept) | 9,468 / 3,484 / 8,480 | 17,619 |
| digit arithmetic + fixed fields | 9,490 / 3,538 / 8,606 | 17,773 (+0.7%) |
| table + fixed fields | 9,461 / 3,478 / 8,582 | not built |

Standalone, the table's input is a module port, so yosys cannot make it a
synchronous block-RAM read and builds it from LUTs; in the chip the input
comes from a host_if register, the table becomes one block RAM, and the old
module costs a fraction of its standalone size. The arithmetic version's
bitstream also failed every streamed board test while passing unit_ops and a
direct ring readback (`scripts/board/ring_readback.py`), so the cause sits in
that placement rather than in the unpacker's logic; it was not isolated. Both
rewrites were dropped.

## Lessons

- Placement failure, not timing, is the limit on this part; check
  `LUT4 + ALU` against ~87% before adding features, and try another placement
  seed (`SEED=2`) when close to the wall.
- Look for register files with a reset: a memory written one entry at a time
  and read through a multiplexer belongs in LUT RAM, and a reset loop is
  enough to keep it out.
- Measure a cut in the whole chip (`yosys ... hierarchy -top tllm_top`), not
  one module alone: block RAM inference depends on the registers around a
  memory, so a standalone figure can be several times the real cost.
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
