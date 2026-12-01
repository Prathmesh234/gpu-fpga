# hw/sim - RTL simulation

Every test compares the RTL with a Python model, never with hand-written
expectations: the unit tests against `tllm/iss/` models of each block, the
full-chip tests against the instruction-set simulator running the same
program. Run them from `llm/` through the Makefile (logs in `build/sim/`):

```sh
make rtl-units      # ~2 min
make rtl-system     # ~40 min (full-chip simulations are slow)
make sim-spec       # any single test
```

The ring testbench (`tb/tb_ring.sv`) feeds the host's bytes straight into the
command parser, one per 4 clocks by default. `-DINJ_GAP=50 -DINJ_JITTER=3000`
paces them like the board's link instead (~52 clocks per byte at 67.5 MHz,
with random pauses like the gaps between USB packets), so the chip waits on
the stream the way it does on the board. The long-context test passes that
way too (5 tokens, 12 K/V readbacks byte-exact; ~1.5 h of simulation), which
is how a placement-dependent board fault was ruled out as an RTL bug
(docs/bringup.md).

| make target | testbench | vectors from | checks |
|-------------|-----------|--------------|--------|
| `sim-fifo` | `tb/tb_fifo.sv` | (self-checking) | FWFT FIFO under random valid/ready, then full rate |
| `sim-tern` | `tb/tb_tern.sv` | `vectors/gen_tern_test.py` | base-3 bytes -> ternary words |
| `sim-mxu`, `sim-mxu-fp` | `tb/tb_mxu.sv` | `vectors/gen_mxu_test.py` | MXU: random matrices, all formats, strides, column masks; raw int32 sums and the fp32 post stage |
| `sim-fp32` | `tb/tb_fp32.sv` | `test_fp32.py` (runs iverilog itself) | add, mul, itof, ftoi8, exp, recip, rsqrt vs `tllm/arith/fp32.py` |
| `sim-vpu` | `tb/tb_vpu.sv` | `test_vpu.py` (runs iverilog itself) | random VPU command streams vs `tllm/iss/vpu.py` |
| `sim-baudmeter` | `tb/tb_baudmeter.sv` | (self-checking) | the bring-up baud meter at 10.0 and 12.9 Mbaud |
| `sim-hostrd` | `tb/tb_hostrd.sv` | (self-checking) | the whole chip: 64 words written with `W`, read back with `R` through a full, realistically slow TX FIFO |
| `sim-resident` | `tb/tb_tllm.sv` | `vectors/gen_sys_test.py` | the whole chip on stories260K: 3 tokens = the simulator's |
| `sim-streamed` | `tb/tb_ring.sv` | `vectors/gen_ring_test.py` | the whole chip on the tiny streamed model, the host modelled byte by byte (Q, G, T commands, credits) |
| `sim-prefill` | `tb/tb_ring.sv` | `gen_ring_test.py ... 3` | the same with 3 positions per weight pass |
| `sim-spec` | `tb/tb_ring.sv` | `vectors/gen_spec_test.py` | speculative verification: drafts 2 right + 1 wrong, incl. the prompt-finishing run |
| `sim-spec-split` | `tb/tb_ring.sv` | `gen_spec_test.py --split 16` | the same with the int8/int4 split classifier |
| `sim-spec-wide` | `tb/tb_ring.sv` | `gen_spec_test.py 16 --kmax 12 --right 9` | batches of up to 12 positions (the 16-entry per-position state): 16 tokens in 2 runs, 7 and 9 drafts accepted |
| `sim-sd` | `tb/tb_sd.sv` | (in the testbench) | the microSD reader against `models/sd_card_model.sv`: setup, 1/4-bit reads, clock stop, a CRC error caught |
| `sim-card` | `tb/tb_ring.sv` (`-DSD_CARD`) | `vectors/gen_card_test.py` | the whole chip with the card model: every constant segment read from the card (`F` + `K`), tokens bit-exact |
| `sim-hostkv` | `tb/tb_ring.sv` | `vectors/gen_hostkv_test.py` | long-context mode: `V 3`, a program per run (`I`), 18 K/V readbacks (`R`) checked byte for byte, past K/V streamed per head, drafts 2 right + 1 wrong |
| `sim-tree` | `tb/tb_ring.sv` | `vectors/gen_tree_test.py` | tree verification (`V 7`): per run the tree table (`W`), the position (`P`), a tree whose accepted path skips slots; every slot's prediction and the K/V read back from the accepted slots checked against the simulator |
| `sim-hostkv-y` | `tb/tb_ring.sv` | `gen_hostkv_test.py --overlap` | the same with each run's readback in the background of the next run (`Y`): 25 reads, framed chunks parsed between the credits, checked byte for byte; a layer's past K/V block only after its reads |

Layout:

| folder | contents |
|--------|----------|
| `tb/` | testbenches |
| `models/` | behavioural models: SDRAM (`sdram_model.sv`, tAC 5.4 ns), a microSD card in SD bus mode (`sd_card_model.sv`), fp32 behavioural units and VPU used in early bring-up |
| `vectors/` | Python generators of test vectors (they compile real programs with `tllm` and record the simulator's expected output) |
| `tools/` | trace diffing when a full-chip test fails: `ring_trace_ref.py` writes the simulator's per-instruction checksums, `diff_trace.py` decodes the program |

Notes: the full-chip testbenches force bytes onto the UART receiver's output
(1 byte per 4 clocks) so the stream simulates quickly; the SDRAM model needs
`RD_LAT 2` where the board needs 3; `tb_ring.sv` takes `-DRING_LG`, `-DRAWB`
(raw reply bytes before the message stream: 1, or 2 with `V`) and
`-DTIMEOUT_US`. More in docs/verification.md.
