# tllm - the software side

A Python package (`pip install -e .` from `llm/`, or `PYTHONPATH=llm`) with
everything that runs on the host: the instruction set, a bit-exact simulator
of the chip, the compilers, the runtime that drives the board, and the float
reference models.

```
checkpoint (llama2.c .bin / BitNet safetensors)
        │  models/          float model, quantization
        ▼
   compiler/  ──► program (128-bit instructions) + SDRAM image + weight stream
        │                │
        │                ├──► iss/   instruction-set simulator: the tokens the chip must produce
        ▼                ▼
   host/  ──► USB ──► the FPGA (hw/)  ──► tokens
```

| module | contents |
|--------|----------|
| `isa.py` | the instruction set: opcodes, every field's bit range, encode/decode; writes `hw/rtl/include/isa_fields.svh` (`make isa`) and the tables of docs/isa.md (`--markdown`) |
| `paths.py` | where the repository keeps the RTL, builds (`build/`) and downloads (`cache/`) |
| `arith/fp32.py` | the chip's fp32 arithmetic, bit for bit: round-to-nearest-even, flush-to-zero, int<->float |
| `arith/fp32ops.py` | the same operations vectorized with numpy (fmul, fadd, itof; f2u/u2f bit casts) |
| `iss/machine.py` | **the instruction-set simulator** (`Machine`): runs a program against an SDRAM image and a weight stream, with loops, batches, the weight ring and draft acceptance - the specification the RTL is verified against |
| `iss/vpu.py` | bit-exact model of the VPU (`VpuRef`), incl. the special-function tables (`vpu_tables.hex`, also generated into `hw/rtl/vpu/fp32_tables.sv`) |
| `iss/vpu_fast.py` | fast numpy stand-in for the VPU (`VpuNp`), not bit-exact - for quick experiments |
| `iss/mxu.py` | the MXU's integer datapath (packing, accumulation) for the MXU unit test |
| `compiler/common.py` | per-row quantization and packing in the MXU's formats, allocator, image flattening |
| `compiler/llama2c.py` | llama2.c checkpoint -> resident program + image (`compile_model`); `build_machine` for the simulator |
| `compiler/bitnet.py` | BitNet b1.58 -> streamed program (`BitnetProgram`): kmax-1 and batched programs, chunked/split classifier, the stream's segments |
| `compiler/ternary.py` | base-3 packing (5 trits per byte) and ternary word packing |
| `host/usb.py` | libusb access to the BL616 bridge; measured line rates (`LINE_RATES`, `LINK_BAUD`) |
| `host/serialport.py` | the same through the macOS serial driver (<= 3 Mbaud; bring-up only) |
| `host/resident.py` | `Board`: upload, program load, generation for resident models |
| `host/stream.py` | streamed models: stream encoding (`StreamPlan`), prompt-lookup drafts, `DraftModel`, the streaming `Board` with credits, run markers and reads; `run_hostkv`, the long-context run loop |
| `host/kvstore.py` | long-context mode's host side: `KVStore` (every position's K/V, encoded into per-(layer, head) blocks) and `SimHost` (the same protocol against the simulator) |
| `models/llama2c.py` | llama2.c float reference (== run.c), tokenizer, quantized variants |
| `models/bitnet.py` | BitNet b1.58 float reference (exact ternary x int8), tokenizer, dataset helpers |
| `models/quant.py` | the quantized-arithmetic contract: weight/activation quantizers, exact integer matmul |
| `models/gptq.py` | GPTQ for int4/int8 weights |
| `models/classifier.py` | classifier quantization (absmax, clip search, GPTQ), cached per model |
| `models/eval_ppl.py` | the llama2.c accuracy study and dataset streams |
| `models/fetch.py` | downloads checkpoints and datasets into `cache/` at pinned revisions |
| `testing.py` | a tiny random BitNet-shaped model and stream encoders for the tests |

Command-line entry points are in `scripts/`; studies in `studies/`; tests in `tests/`.
