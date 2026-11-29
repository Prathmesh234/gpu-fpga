# TLLM — LLM inference on a Tang Nano 20K

**BitNet b1.58 3B on a $30 FPGA: 137 s per token, bit-exact.**
"The capital of France is Paris. It is the largest city in France and the
second largest city in Europe. It is the" - 20 tokens in 5 weight passes.
The 3.3B-parameter model's weights live in the host Mac's RAM and stream over
USB every pass (704 MB at 1.29 MB/s); the FPGA does all the math, verifying
up to 7 drafts per pass that a small model on the host proposes.

A purpose-built LLM accelerator for the Tang Nano 20K (Gowin GW2AR-18C: 20k
LUT, 46 block RAMs, 8 MB in-package SDRAM), with the host Mac as the memory
for models that do not fit on the board. Goal: run a 3B-parameter model
(BitNet b1.58 3B) as fast as the hardware allows, getting there by
iterating on smaller models.

## Measured hardware limits

| what | measured | doc |
|------|----------|-----|
| host -> FPGA link | **1290 KB/s** (the bridge's real 12.9 Mbaud, libusb; lossless over 300 MB) | docs/link.md |
| FPGA -> host link | ~54 KB/s (throttled; tokens and credits only), RTT 1-6 ms | docs/link.md |
| SDRAM streaming | **278 MB/s** read, 276 MB/s write at 72 MHz, all 8 MB clean | docs/sdram.md |

Every design decision follows from two numbers: a model resident in SDRAM is
bound by bytes-per-token / 278 MB/s, a model streamed from host RAM by
bytes-per-weight-pass / 1.29 MB/s - and a weight pass can serve up to 8
positions (prompt prefill, speculative drafts).

## Architecture (docs/arch.md)

Controller + three units sharing an 8K-word fp32 scratchpad:

- **MXU** — streams a weight matrix from SDRAM at one 32-bit word per clock:
  4 int8, 8 int4 or 16 ternary MACs per cycle against an int8 activation
  vector, exact int32 accumulation, fp32 per-row scale, optional
  accumulate-into-residual and argmax (greedy sampling fused into the lm_head).
- **VPU** — fp32 vector unit: elementwise ops, reductions, exp / silu /
  rsqrt / reciprocal, int8 quantization into the MXU input buffer.
- **DMA** — SDRAM <-> scratch, embedding-row dequantization, KV-cache writes
  (K rows with scale headers, V transposed so attention is two matvecs).
- **Controller** — 128-bit instructions, position/token/head-relative
  addressing, a head loop, prompt feeding and token output.

The whole forward pass runs on the FPGA. The host sends the prompt and
receives token ids.

## Software

- `ref/compile_llama.py` — llama2.c checkpoint -> SDRAM image + program
- `ref/compile_bitnet.py` — BitNet b1.58 -> streamed program (ternary base-3
  stream, prefill/speculative batches, int4/int8 split classifier)
- `ref/tllm_ref.py` — instruction-level system reference (the spec the RTL is
  checked against); `ref/run_bitnet_ref.py` reproduces a board run exactly
- `host/tllm.py` — upload, run, stream tokens from the board (resident models)
- `host/tllm_stream.py` — streamed models: weights from host RAM every pass,
  `--spec` (prompt-lookup drafts) or `--draft xl` (a small host model proposes,
  the FPGA's model decides every token)
- `host/baudmeter.py` + `rtl/baudmeter_top.sv` — measure the bridge's real rates
- `models/` — float references and studies: classifier format
  (`head_eval.py`), draft models (`draft_eval.py`), quantization (llama2.c, BitNet)

## Iterations (see docs/results.md for the board runs)

| step | model | where weights live | status |
|------|-------|--------------------|--------|
| 0 | link + SDRAM bring-up | — | on board: 784 KB/s link, 8 MB SDRAM clean |
| 1 | stories260K (int8) | SDRAM | **on board: 40/40 tokens bit-exact, 406 tok/s** |
| 2 | stories15M (int4, 128 ctx) | SDRAM | **on board: 100/100 bit-exact, 24 tok/s** |
| 3 | BitNet b1.58 large (0.7B) | host RAM, streamed | **on board: generated tokens = bit-exact reference; 206 s/token (link-bound)** |
| 3b | prefill (prompt positions share one weight pass) | — | **on board: BitNet-large 6-token prompt in 206 s instead of 1078 s** |
| 5 | speculative verification (drafts checked in one pass) | — | **on board, bit-exact: 2.4-2.8x fewer passes with good drafts; BitNet-large 11 tokens in 9 passes with prompt lookup** |
| 6 | 12.9 Mbaud link (bridge rates measured) | — | **on board: 1290 KB/s; BitNet-large 125 s per pass (was 206 s), bit-exact** |
| 7 | classifier: GPTQ int4 + int8 rows for the 4096 most frequent ids | — | 3B: +0.56% ppl, 96.3% argmax = fp32 (was +1.23%, 92.2%) for +0.9% bytes; RTL-verified |
| 8 | drafts in the prompt-finishing run; host draft model (BitNet-xl) | — | RTL-verified; xl drafts predict 3.6-4.0 3B tokens per pass at kmax 8 |
| 4 | **BitNet b1.58 3B** | host RAM, streamed | on board: "The capital of France is Paris"; prompt in one 889 s pass, ~890 s/token (link-bound) |
| 9 | **BitNet b1.58 3B, all of the above** | host RAM, streamed | **on board: 20 tokens in 5 passes, 137 s/token (6.5x), 20/20 = bit-exact reference** |

Open items: a weight store faster than USB (a microSD card in the board's
empty slot, SD 4-bit mode ~20 MB/s, would be ~15x the link); a longer 3B
context than 32 tokens (the int8 KV cache fills the SDRAM); 72 MHz for the
resident models (post-route STA passes but the board computes wrong at 72 MHz
- DSP paths are untimed by nextpnr; runs at 54 MHz); stories15M int8 with a
pruned vocabulary (+0.45% ppl instead of +37%).

## Verification ladder

1. unit tests: `sim/tb_mxu.sv` (+ `gen_mxu_test.py`), `sim/tb_fifo.sv`, `sim/tb_tern.sv`, VPU/fp32 suites (`docs/vpu.md`)
2. full chip, resident model: `sim/gen_sys_test.py` + `sim/tb_tllm.sv`
3. full chip, streamed model: `sim/gen_ring_test.py` + `sim/tb_ring.sv`
4. instruction-level traces RTL vs reference: `sim/ring_trace_ref.py`, `sim/diff_trace.py`
