# scripts - command-line entry points

Run from `llm/` with the venv's Python (`.venv/bin/python scripts/...`).
Everything that talks to the board needs the right bitstream loaded
(`make flash` for the chip, `hw/bringup/` designs for the bring-up probes).
Each script puts this repository's `llm/` first on `sys.path`: Python adds
the script's own folder, not the working directory, so an older `tllm`
installed in the venv would otherwise be imported instead.

## Running models on the board

| script | does |
|--------|------|
| `run_resident.py <model.bin> <tok.bin> "<prompt>" [n]` | llama2.c model resident in SDRAM: compile, upload, generate; `--check --vpu-ref` compares with the simulator |
| `run_streamed.py <large\|xl\|3B> "<prompt>" [n]` | BitNet streamed from host RAM; `--kmax`, `--spec`, `--draft xl`, `--cls`, `--cls-split`, `--hostkv` (long context), `--card` (the weights from the board's microSD card), `--dry` (see its docstring) |

## The microSD card (docs/microsd.md)

| script | does |
|--------|------|
| `card/write_card.py <model> --image F \| --disk diskN [options]` | writes the card image of a run configuration to a file, or (with sudo) raw to a card - refusing any disk that is not a whole, external, removable SD/USB disk of 1-256 GB, and only after the identifier is typed again; reads the header and sampled blocks back |
| `card/card_check.py [--div D] [--speed MB]` | bring-up with a card in the slot (`make flash-sd`): identification, block 0 on one and on four data lines (a CRC error only on four: DAT1/DAT2 do not reach the FPGA), which image the card holds, read speed; reads only |

## Reference runs (no board)

| script | does |
|--------|------|
| `reference/run_llama2c.py` | a llama2.c model in the instruction-set simulator vs the float model |
| `reference/run_bitnet.py` | a BitNet model in the simulator: with the same options as `run_streamed.py` and `--vpu ref`, its tokens are exactly what the board must produce |
| `reference/debug_llama2c.py` | per-layer checksums of a llama2.c run (bring-up aid) |

## Board tests

| script | does |
|--------|------|
| `board/stream_smoke.py [kmax]` | the tiny streamed model on the board vs the simulator (kmax 1 or 3) |
| `board/spec_smoke.py none\|half\|oracle [--kmax K]` | speculative verification on the board with no / half-right / oracle drafts; prints the passes needed; `--kmax 12`: 12-position batches |
| `board/hostkv_smoke.py [half\|none\|both] [--repeat N]` | long-context mode on the board: the tiny model to position 63 with its K/V on the host, tokens and every K/V word vs the simulator; `--repeat` makes it a soak test (`make board-soak`) |
| `board/ring_readback.py [--groups N]` | raw and base-3 `T` payloads into the weight ring, read back with `R`: the host -> SDRAM write path without a model |
| `board/unit_ops.py [--only PATTERN]` | 28 single-operation programs (VPU, MXU, DMA) on the board vs the simulator, bit for bit - to find which unit breaks, e.g. at a new clock frequency |

`make board-test` runs all of them plus the stories260K check.

## Bring-up probes (with a design from `hw/bringup/` loaded)

| script | FPGA design | measures |
|--------|-------------|----------|
| `bringup/baudmeter.py` | `baudmeter_top` | the bridge's real line rate for every divisor encoding |
| `bringup/linktest2.py <baud> up\|down ...` | `linktest2_top` | host->FPGA / FPGA->host throughput and losslessness |
| `bringup/link_in.py [gap] [bytes]` | `linktest2_top` | FPGA->host: the bridge's forwarding rate under different host read strategies (latency timer, read size, concurrent readers) |
| `bringup/linktest.py` | `linktest_top` | the first echo test (macOS driver) |
| `bringup/burstprobe.py <baud>` | `linktest_top` | largest lossless write burst through the macOS driver |
| `bringup/memtest.py` | `memtest_top` | full 8 MB SDRAM write/read test with bandwidth |
| `bringup/sdprobe.py` | `spibridge_top` | is there a microSD card in the slot? |
