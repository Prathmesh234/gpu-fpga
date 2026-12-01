# tests - Python unit tests

```sh
make test-python          # or: .venv/bin/python -m pytest -q
```

| file | checks |
|------|--------|
| `test_quant.py` | the quantized-arithmetic contract (`tllm/models/quant.py`): qlinear against an int64 model for every format, worst-case exactness of the fp32/fp64 integer matmul, batched == token-by-token forward, GPTQ beats round-to-nearest |
| `test_hostkv.py` | long-context mode in the simulator: the tiny model at 64 positions gives exactly the on-board cache's tokens with the K/V on the host, with and without drafts; a corrupted block changes them; the block layout |
| `test_tree.py` | tree verification in the simulator: chains, siblings, bushy and random trees give exactly plain decoding's tokens and K/V; the tree table's RoPE rows and masks |
| `test_card_stream.py` | the microSD path's host side: every segment read from a card image (`F` + `K`) carries exactly the ring words of the USB stream (`T`), split segments and host-KV layouts included; the header names the image; a card with another image is refused |
| `test_card_writer.py` | `scripts/card/write_card.py` only writes a whole, external, removable SD/USB disk of 1-256 GB that the Mac does not boot from - the internal SSD, the boot disk, partitions, external SSDs and hard disks are refused |
| `test_vpu_model.py` | the bit-exact VPU model (`tllm/iss/vpu.py`) and fp32 model (`tllm/arith/fp32.py`) against numpy float64/float32: error bounds of exp / reciprocal / rsqrt over their range, the documented edge cases, table reproducibility, the basic fp32 ops |

The hardware tests (RTL simulation and the board) are in `hw/sim/` and
`scripts/board/`; the whole ladder is in docs/verification.md.
