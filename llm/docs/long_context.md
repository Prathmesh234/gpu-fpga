# Long context: the KV cache in the host's RAM

The 3B's KV cache is what limited its context to 32 positions: 26 layers x
32 heads x (an int8 K row + an int8 V column + scales) is 174 KB per position,
and 32 positions take 5.6 of the SDRAM's 8 MB (docs/memory.md). In
long-context mode (`--hostkv`) the cache lives in the Mac's RAM instead. The
FPGA still computes all of attention; the host only stores K and V and
streams them back with the weights, as it already does for everything else
that does not fit on the board.

## How a run works

```
 host                                         chip (V 3: waits before every run)
 ----                                         ----
 load the run's program            'I'  -->   (waiting at SETK / after the last run)
 drafts (none in a prefill run)    'D'  -->   run starts at instruction 0
 stream: per layer ...                        per layer:
   per head h:                                  per head h:
     past K/V block (L, h)         'T'  -->       copy the block into the working block
     q_h, k_h, v_h rows            'T'  -->       per batch position k:
                                                    QKV, RoPE
                                                    K, V -> working block (position P+k)
                                                    K, V -> slot k's KV store
                                                    attention over positions 0..P+k
   o_proj, FFN ...                 'T'  -->     ...
                                       <--    tokens, 0xFFFE (every run, prefill runs too)

 meanwhile, on another thread: the last run's finished positions, layer by layer
   per layer L, per finished position:
     slot k's layer-L K/V          'Y'  -->
                                       <--    0xC000|m chunks: nh x [K row][V row],
                                              between the run's credits
   (the stream sends (L, 0)'s past K/V block only once layer L is back)
```

- **Working block.** One SDRAM block, reused for every (layer, head), laid
  out for the run's positions 0 .. N-1 (N = min(P + kmax, S), P = the
  batch's first position): N K rows of `[fp32 scale][hd int8]`, V transposed
  (hd rows, Rv = ceil(N/4) words apart, byte j of row d = position j's V[d]),
  N V scales. Attention reads it with exactly the instructions it uses on the
  on-board cache (`rfp` / `rwfp` counts over positions 0..P+k), so the
  arithmetic is unchanged.
- **Past K/V block.** The host streams, for each (layer, head), the working
  block's whole content with positions below P filled from its store and
  the batch's positions zero (`tllm.host.kvstore.KVStore.block`); the program
  copies it in through SCRATCH before the head's position loop.
- **KV store.** Each batch slot gets, after its X/h/o/... vectors, the K row
  and V row of every (layer, head) - 43,264 words for the 3B. After a run the
  host reads it for every position that is now final (prefill positions, the
  current token and the accepted drafts) with `Y`, in the background of the
  next run: per layer, then per position (1,664 words, ~0.1 s each for the
  3B). A layer's reads must arrive before the next run streams that layer's
  first past K/V block - the block contains them - and the chip overwrites a
  slot's layer-L K/V only after it has received that block, so the reads
  never race the run (`tllm.host.stream.run_hostkv`; `overlap=False` reads
  with `R` between the runs instead).
- **A program per run.** The working block's layout depends on P, so the
  host compiles `BitnetProgram.program_for(P)` and writes it while the chip
  waits (`I`). The controller fetches nothing in its wait states and starts
  the next run at instruction 0, so this is safe without any interlock.

## The hardware changes

`V 3` (host_if: bit 1 with bit 0): the controller also waits for `D` before
every *prefill* run and sends 0xFFFE at the end of it (`ctrl.sv`: the
S_WAITK condition and S_ENDTOK2). With `V 1` only token-emitting runs waited,
so consecutive prefill runs gave the host no point to load a program or read
K/V. Everything else - copies, KV-store writes, attention - is existing
instructions. `V 1` and `V 0` behave as before.

`Y` (host_if): a read that runs in the background. `R` blocks host_if's
command parser and sends raw bytes, so it only works between runs; `Y`
returns at once, and one engine shared with `R` fetches a word at a time and
sends it inside framed chunks (0xC000 | m, then 4m bytes) between the run's
messages, while `T` payload keeps flowing into the ring.

## Costs (BitNet 3B, kmax 8)

| | per | 3B |
|---|---|---|
| KV readback | final position | 173 KB at 67.5 KB/s (the bridge forwards at most ~80 KB/s): 2.6 s, during the next run; the stream waits only for layer 0 (~0.1 s per position) |
| past K/V in the stream | run starting at P | 0.177 MB x P: +5 s at P = 32, +14 s at 100, +34 s at 248, +137 s at 1016 (a pass is ~549 s) |
| program upload | run | ~3.4 KB: milliseconds |
| SDRAM | - | working block for S positions + 8 slots of 64,734 words; the ring stays 1 M words |

Limits: ATT and its V-scale buffer live in X's SCRATCH space during the head
loop (2 S <= hidden size), so S <= 1600 for the 3B; the prompt RAM holds 1024
tokens; RoPE rows for S positions stay in SDRAM (200 words each).

## Result: the 3B to position 66 on the board

```sh
.venv/bin/python scripts/run_streamed.py 3B "The capital of France is" 60 --kmax 8 --seq 256 \
    --chunk 576 --ochunk 800 --draft xl --cls gptq-mse --cls-split 4096 --hostkv
```

> The capital of France is **Paris. It is the largest city in France and the
> second largest city in Europe. It is the capital of the country and the
> largest city in the European Union. It is the capital of the country and the
> largest city in the European Union. It is the capital of the country and the
> largest city**

60 tokens, all equal to the simulator's (`scripts/reference/run_bitnet.py ...
--lmchunk 512 --cls-quant gptq-mse --cls-split 4096 --vpu ref --hostkv`, whose
first 20 tokens are also those of the on-board-cache run in docs/results.md),
in 13 weight passes, 7381 s: **123 s per token**, on the 54 MHz chip. (The
repetition is greedy decoding's own; the reference repeats identically.)
With batches of up to 12 and prompt lookup where it agrees with xl's drafts
(`--kmax 12 --lookup`): the same 60 tokens in 9 passes, 5148 s, **86 s per
token**, again all equal to the simulator's. With the readback in the
background (`Y`) and replies at 67.5 KB/s: the same 60 tokens and passes in
**5014 s, 84 s per token**.

What the host-held cache costs: the past K/V in the stream, which grows each
pass from 0 to 12.2 MB at position 61 (~1% over the run). The readback
(3.2 s per final position at first, 197 s of the 5148 s run) now runs during
the next pass: 3-58 s per pass in that run, and the stream never waited for
it. The draft model's ~5-11 s per pass, which used to hide in the readback,
is now between the passes. Pass by pass: docs/ablations/tokens_per_pass.md.

## Verification

| test | what |
|------|------|
| `tests/test_hostkv.py` | the tiny model at 64 positions: host-KV mode gives exactly the tokens of the on-board cache, with and without partially accepted drafts; a corrupted block changes them; the block layout |
| `make sim-hostkv` | full-chip RTL with the host's whole conversation (`V 3`, `I` per run, 18 readbacks checked byte for byte against the simulator) |
| `make sim-hostkv-y` | the same with the readback in the background (`Y`): 25 reads interleaved with the next run's stream, whole slots (two chunks) and single layers, each layer's reads awaited before its first past K/V block |
| `scripts/board/hostkv_smoke.py both` | the same protocol on the board, to position 63: the tokens against plain decoding with the on-board cache, every K/V word read back against the simulator |
| `make board-soak` | 10 such runs, to qualify a bitstream: they caught a 67.5 MHz placement (seed 3) that corrupted ~25% of runs while passing every other test (docs/bringup.md) |
| `scripts/run_streamed.py ... --hostkv` vs `scripts/reference/run_bitnet.py ... --hostkv` | the 3B past 32 positions: 60/60 tokens equal, to position 66 |

## Reproduce

```sh
.venv/bin/python -m pytest -q tests/test_hostkv.py
make sim-hostkv
.venv/bin/python scripts/board/hostkv_smoke.py half
.venv/bin/python scripts/run_streamed.py 3B "Once upon a time" 60 --kmax 8 --seq 256 --chunk 576 \
    --ochunk 800 --draft xl --cls gptq-mse --cls-split 4096 --hostkv
```
