# Tang Nano 20K GPU

> **Also in this repository: [`llm/`](llm/README.md)** - TLLM, an LLM inference
> chip for the same board that runs BitNet b1.58 3B (3.3B parameters) at 137 s per
> token, bit-exact, with the weights streamed from the host's RAM.

## Phase 3 SRAM and UART DMA

The FPGA now exposes 4096×16-bit synchronous SRAM through three UART commands:

- `load(fd, address, data)` writes big-endian 16-bit words.
- `dump(fd, address, word_count)` reads words back.
- `start(fd)` pulses the future GPU core's start signal.

Build and load the Phase 3 image:

```sh
make load
```

Run the required ten 4 KB hardware round trips:

```sh
uv run python tools/send.py --test
```

## Q8.8 UART division demo

Load the temporary SRAM image:

```sh
make load-q8-div
```

Send a signed Q8.8 dividend and divisor:

```sh
uv run python tools/q8_div_test.py 5.5 2
```

The UART request is four big-endian bytes:
`[dividend_hi, dividend_lo, divisor_hi, divisor_lo]`.
The FPGA returns the signed 16-bit Q8.8 quotient as two big-endian bytes.
Results truncate toward zero and saturate to the Q8.8 range
`-128.0` through `127.99609375`.

This experiment is loaded only into SRAM. Run `make load` or reconnect power to
restore the Phase 3 SRAM/DMA image.
