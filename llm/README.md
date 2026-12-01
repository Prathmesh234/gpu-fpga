# TLLM - a 3B-parameter LLM on a $30 FPGA

TLLM is an LLM inference chip, designed from scratch in SystemVerilog, for the
Sipeed Tang Nano 20K (Gowin GW2AR-18C: 20k LUTs, 46 block RAMs, 8 MB SDRAM).
It runs **BitNet b1.58 3B** - 3.3 billion parameters - bit-exact against its
reference model, at **84 s per token** on this 60-token answer (9 weight
passes; a story, where drafts are guessed less often, takes 178 s per token
with a tree of drafts):

> The capital of France is **Paris. It is the largest city in France and the
> second largest city in Europe. It is the capital of the country and the
> largest city in the European Union. It is the capital of the country and the
> largest city in the European Union. It is the capital of the country and the
> largest city**

The KV cache lives in the Mac's RAM, so the context is not limited by the
board's 8 MB: each pass's new K/V is read back while the next pass streams
(docs/long_context.md). Results and history: docs/results.md. The next 10x is
a microSD card in the board's empty slot - reader built and verified in
simulation, host tooling ready, see docs/microsd.md.
Smaller models run entirely on the chip: llama2.c stories260K at 541
tokens/s, stories15M at 32 tokens/s (on the 72 MHz chip).

## How it works

- **The FPGA does all the math.** A controller with three units - an MXU
  (int8 x int8/int4/ternary matrix-vector products at one weight word per
  clock), an fp32 VPU (norms, RoPE, softmax, SwiGLU) and a DMA - executes a
  compiled program for the whole forward pass, including the classifier's
  argmax, and feeds each token back to itself (docs/architecture.md).
- **The Mac's RAM holds what does not fit.** A model larger than the 8 MB
  SDRAM is streamed over USB every weight pass: 646 MB of ternary weights
  base-3 packed (1.6 bits/weight) plus the classifier, into a ring buffer in
  SDRAM, with credit-based flow control (docs/streaming.md). The link was
  pushed to 1.29 MB/s by measuring what the USB bridge really sends
  (docs/ablations/link_rates.md).
- **Each pass serves up to 15 positions.** A pass costs 549 s of link time
  however much the chip computes with it, so the prompt is prefilled in one
  pass, and in generation a small model on the Mac (BitNet-xl, helped by
  prompt lookup where the two agree) drafts up to 14 tokens that the chip
  verifies together, keeping the ones its own 3B agrees with - the output is
  exactly greedy decoding (docs/speculative.md). The drafts can be a *tree*:
  where the draft model is unsure, its second choice gets a slot too, and the
  chip reports every slot's prediction so the Mac keeps the longest confirmed
  path - laid out so the arithmetic stays bit-exact.
- **Everything is verified against a bit-exact simulator.** `tllm/iss/`
  models the chip instruction by instruction; RTL simulation and the board must
  reproduce its tokens exactly (docs/verification.md).

## Repository

| folder | contents | README |
|--------|----------|--------|
| `hw/` | the chip's RTL (`hw/rtl/`), bring-up designs, constraints, RTL testbenches, build script | [hw/README.md](hw/README.md), [hw/sim/README.md](hw/sim/README.md), [hw/bringup/README.md](hw/bringup/README.md) |
| `tllm/` | Python package: ISA, bit-exact simulator, compilers, host runtime, float reference models | [tllm/README.md](tllm/README.md) |
| `scripts/` | command-line tools: run models on the board, reference runs, board tests, bring-up probes | [scripts/README.md](scripts/README.md) |
| `studies/` | ablations behind the design decisions | [studies/README.md](studies/README.md) |
| `tests/` | Python unit tests | [tests/README.md](tests/README.md) |
| `docs/` | architecture, ISA, protocol, verification, results, and one page per ablation | [docs/README.md](docs/README.md) |
| `Makefile` | `make help`: tests, bitstream, flash, board tests | |

## Setup

```sh
cd llm
python3 -m venv .venv
.venv/bin/pip install -e ".[studies,dev]"       # numpy, pyusb, sentencepiece, safetensors, ...
brew install icarus-verilog libusb             # RTL simulation, USB access (macOS)
# OSS CAD suite (yosys, nextpnr-himbaechel, gowin_pack, openFPGALoader) in ~/Tools/oss-cad-suite
.venv/bin/python -m tllm.models.fetch tinyllamas tokenizer bitnet-meta bitnet-large bitnet-xl bitnet-3b
```

Downloads go to `cache/` and builds to `build/` (both untracked). On macOS
with Python 3.13+, `pip install -e .` can silently fail to make `tllm`
importable if site-packages' `.pth` files carry the hidden flag (`ls -lO`);
the Makefile sets `PYTHONPATH` so make targets work regardless, and
`export PYTHONPATH=$PWD` does the same for scripts.

## Quick start

```sh
make test-quick                       # Python tests + RTL unit tests (~2 min)
make test                             # + full-chip RTL simulations (~1 h)
make bitstream && make flash          # build and load the chip
make board-test                       # bit-exact checks on the board

.venv/bin/python scripts/run_resident.py cache/tinyllamas/stories260K/stories260K.bin \
    cache/tinyllamas/stories260K/tok512.bin "Once upon a time" 40 --check --vpu-ref
.venv/bin/python scripts/run_streamed.py 3B "The capital of France is" 20 --kmax 8 --seq 32 \
    --chunk 576 --ochunk 800 --draft xl --cls gptq-mse --cls-split 4096
```

## Status and open items

Measured on the board: docs/results.md. Open: a faster weight store than USB
(a microSD card in the board's empty slot would be ~15x the link;
docs/microsd.md), 72 MHz for the resident models (docs/performance.md).
