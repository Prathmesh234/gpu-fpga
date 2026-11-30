# Documentation

Suggested reading order for a reviewer:

1. [architecture.md](architecture.md) - the chip: units, memories, numerics, formats
2. [isa.md](isa.md) - the instruction set (fields generated from `tllm/isa.py`)
3. [streaming.md](streaming.md) - how a model too big for the board runs: weights from host RAM every pass
4. [speculative.md](speculative.md) - several positions per pass: prefill, speculative decoding, draft models
5. [long_context.md](long_context.md) - the KV cache in the host's RAM: the 3B past 32 positions
6. [performance.md](performance.md) - where the time goes, which levers are left
7. [verification.md](verification.md) - the bit-exact contract, the test ladder, the bugs it caught
8. [results.md](results.md) - what the board produced, with the commands

Reference:

| page | contents |
|------|----------|
| [host_link.md](host_link.md) | the USB bridge, every host command and message, flow control |
| [memory.md](memory.md) | SDRAM controller, arbiter, weight ring, SDRAM layouts per model |
| [vpu.md](vpu.md) | the fp32 vector unit: exact arithmetic, microarchitecture, tests |
| [resident.md](resident.md) | models resident in SDRAM (llama2.c stories260K / 15M) |
| [bringup.md](bringup.md) | board, tool and host quirks |
| [microsd.md](microsd.md) | the weights from a microSD card (~10-15x the USB link): reader built and verified in simulation, waiting for a card |
| [models/llama2c.md](models/llama2c.md) | the llama2.c float reference and the arithmetic contract |
| [models/bitnet.md](models/bitnet.md) | the BitNet b1.58 float reference |
| [ablations/](ablations/README.md) | every study behind a design decision, with numbers and reproduce commands |
