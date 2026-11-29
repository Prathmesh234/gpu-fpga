# TLLM — LLM inference on a Tang Nano 20K

**BitNet b1.58 3B on a $30 FPGA: "The capital of France is Paris."**
The 3.3B-parameter model's weights live in the host Mac's RAM and stream over
USB every pass; the FPGA does all the math.

A purpose-built LLM accelerator for the Tang Nano 20K (Gowin GW2AR-18C: 20k
LUT, 46 block RAMs, 8 MB in-package SDRAM), with the host Mac as the memory
for models that do not fit on the board. Goal: run a 3B-parameter model
(BitNet b1.58 3B) as fast as the hardware allows, getting there by
iterating on smaller models.

## Measured hardware limits

| what | measured | doc |
|------|----------|-----|
| host -> FPGA link | **784 KB/s** (8 Mbaud, libusb, bypassing the macOS 3 Mbaud cap) | docs/link.md |
| FPGA -> host link | ~72 KB/s (throttled), RTT 1-6 ms | docs/link.md |
| SDRAM streaming | **278 MB/s** read, 276 MB/s write at 72 MHz, all 8 MB clean | docs/sdram.md |

Every design decision follows from two numbers: a model resident in SDRAM is
bound by bytes-per-token / 278 MB/s, a model streamed from host RAM by
bytes-per-token / 0.78 MB/s.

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
- `ref/tllm_ref.py` — instruction-level system reference (the spec the RTL is
  checked against)
- `host/tllm.py` — upload, run, stream tokens from the board
- `models/` — float references, quantization studies (llama2.c, BitNet)

## Iterations (see docs/results.md for the board runs)

| step | model | where weights live | status |
|------|-------|--------------------|--------|
| 0 | link + SDRAM bring-up | — | on board: 784 KB/s link, 8 MB SDRAM clean |
| 1 | stories260K (int8) | SDRAM | **on board: 40/40 tokens bit-exact, 406 tok/s** |
| 2 | stories15M (int4, 128 ctx) | SDRAM | **on board: 100/100 bit-exact, 24 tok/s** |
| 3 | BitNet b1.58 large (0.7B) | host RAM, streamed | **on board: generated tokens = bit-exact reference; 206 s/token (link-bound)** |
| 3b | prefill (prompt positions share one weight pass) | — | **on board: BitNet-large 6-token prompt in 206 s instead of 1078 s** |
| 5 | speculative verification (drafts checked in one pass) | — | bit-exact in full-chip RTL simulation (3 tokens/pass with good drafts); board bitstream built |
| 4 | **BitNet b1.58 3B** | host RAM, streamed | **on board: "The capital of France is Paris"; prompt in one 889 s pass, ~890 s/token (link-bound)** |

Open items: 72 MHz (post-route STA passes but the board computes wrong at
72 MHz - DSP paths are untimed by nextpnr; runs at 54 MHz), speculative
verification (several tokens per weight pass for generation), stories15M
int8 with a pruned vocabulary (+0.45% ppl instead of +37%).

## Verification ladder

1. unit tests: `sim/tb_mxu.sv` (+ `gen_mxu_test.py`), `sim/tb_fifo.sv`, `sim/tb_tern.sv`, VPU/fp32 suites (`docs/vpu.md`)
2. full chip, resident model: `sim/gen_sys_test.py` + `sim/tb_tllm.sv`
3. full chip, streamed model: `sim/gen_ring_test.py` + `sim/tb_ring.sv`
4. instruction-level traces RTL vs reference: `sim/ring_trace_ref.py`, `sim/diff_trace.py`
