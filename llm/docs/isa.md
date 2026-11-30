# Instruction set

The controller (`hw/rtl/control/ctrl.sv`) executes 128-bit instructions from
IMEM (1024 entries). The single source of truth for every field is
`tllm/isa.py`: the compilers encode with it, the instruction-set simulator
(`tllm/iss/machine.py`) decodes with it, and `make isa` generates the RTL's
field macros (`hw/rtl/include/isa_fields.svh`) from it. The bit positions
below are its output (`python -m tllm.isa --markdown`).

A program describes **one run**: a weight pass that processes a batch of
positions. The controller replays it until the requested tokens have been
generated; between runs it advances the position and picks the next token.

## Common fields

| field | bits | meaning |
|-------|------|---------|
| `op` | 127:120 | opcode |
| `skip` | 119 | SKIP_PROMPT: skip while POS + BATCH < PLEN (e.g. no classifier for a batch that does not reach the end of the prompt) |

| opcode | name | what it does |
|--------|------|--------------|
| 0x00 | NOP | nothing |
| 0x01 | VOP | one VPU command over SCRATCH (and XBUF for QUANT8) |
| 0x02 | MXU | one matrix-vector product: weights from SDRAM or the weight ring, x from XBUF, results to SCRATCH or to argmax |
| 0x03 | DMA | move data between SDRAM and SCRATCH / XBUF (several modes) |
| 0x04 | SETS | load a scalar register s1..s15 with a 32-bit immediate |
| 0x05 | END | end of the run (see "Runs" below) |
| 0x06 | SETH | set the strides used by loop-relative addressing |
| 0x07 | LOOP | repeat the next `len` instructions `count` times, H = 0..count-1 (heads, chunks) |
| 0x08 | LOOPL | the same with the outer register L (layers); may contain a LOOP |
| 0x09 | LOOPK | the position loop of a batch, K = 0..BATCH-1, rewinding the weight ring each iteration |
| 0x0A | SETK | first instruction of a batched program: the largest batch it supports (KMAX <= 15) |

State the controller keeps: scalar registers s0..s15 (fp32 or integer bit
patterns; s0 reads 0), POS (position of the batch's first token), TOK (its
token), PLEN (prompt length), NGEN (tokens to generate), BATCH and the loop
registers H, L, K. Outside a LOOPK, K = BATCH - 1.

## Addressing

SDRAM addresses are 21-bit word addresses. Instructions add multiples of the
position and the loop registers to their base:

- `base + POS * pstride + TOK * tstride` (TOK, or H with `t_is_h`)
- `base_kv`: + (H >> kvshift) * hs_sd + L * ls_sd (per-layer, per-head KV cache)
- `base_k`: + K * ks_sd (the per-position slot of a batch)
- `*_h` flags on SCRATCH/XBUF addresses: + H * hs_scr (or H * hs_xb for XBUF)
- `nfp` / `rfp` / `rwfp`: counts that grow with the position (attention over
  POS + 1 cached positions)

Inside a LOOPK, POS-relative fields use POS + K and TOK is the token of
position POS + K. `base = RING` (0x1FFFFF) means "the next words of the host's
weight stream" (docs/streaming.md).

## VOP (0x01): one VPU command

| field | bits | meaning |
|-------|------|---------|
| `vop` | 118:113 | operation (table below) |
| `dst` | 112:99 | SCRATCH word address (XBUF byte address for QUANT8) |
| `a` | 98:86 | SCRATCH address of operand A |
| `b` | 85:73 | SCRATCH address of operand B |
| `n` | 72:59 | element count (with `nfp`: n = POS + n) |
| `nfp` | 58 | count relative to POS |
| `ds`, `as`, `bs` | 57:56, 55:54, 53:52 | strides of dst / A / B: 0 (broadcast), 1 or 2 |
| `bswap` | 51 | B read at b + ((i * bs) ^ 1): swap pairs (RoPE) |
| `s`, `t` | 50:47, 46:43 | scalar registers holding the scalars s and t |
| `r` | 42:39 | scalar register receiving a reduction or scalar result (0 = discard) |
| `dst_h`, `a_h`, `b_h` | 38, 37, 36 | add H * hs_scr (H * hs_xb for QUANT8) |

| vop | name | per element i / result |
|-----|------|------------------------|
| 0 | ADD | D = A + B |
| 1 | SUB | D = A - B |
| 2 | MUL | D = A * B |
| 3 | MULS | D = A * s |
| 4 | ADDS | D = A + s |
| 5 | EXPS | D = exp(A - s) (softmax numerators) |
| 6 | SILUMUL | D = silu(A) * B (SwiGLU) |
| 7 | MULADD | D = A * s + B |
| 16 | SUM | r = sum A |
| 17 | SUMSQ | r = sum A*A |
| 18 | MAX | r = max A |
| 19 | ABSMAX | r = max abs(A) |
| 24 | QUANT8 | XBUF byte dst + i = clamp(rint(A * s), -127, 127) |
| 32 | SRSQRT | r = 1 / sqrt(s) |
| 33 | SRECIP | r = 1 / s |
| 34 | SMUL | r = s * t |
| 35 | SADD | r = s + t |

The exact arithmetic (rounding, flush-to-zero, the reduction order, the
special-function tables) is in docs/vpu.md.

## MXU (0x02): matrix-vector product

y[r] = fmul(fmul(itof(acc_r), row_scale_r), x_scale), acc_r = the exact int32
sum over the row of int8 x[j] times the weight w[r, j].

| field | bits | meaning |
|-------|------|---------|
| `base` | 118:98 | SDRAM word address of row 0 (+ POS * pstride), or RING |
| `pstride` | 97:82 | words added per POS |
| `rows` | 81:66 | rows (with `rfp`: POS + rows) |
| `rfp` | 65 | row count relative to POS |
| `rwords` | 64:55 | weight words per row, header excluded (with `rwfp`: (POS + 4) >> 2, columns >= POS + 1 masked) |
| `rwfp` | 54 | row length relative to POS (the attention P.V product) |
| `rstride` | 53:38 | words between row starts (0 = contiguous). In ring mode: an offset added to the argmax row index |
| `fmt` | 37:36 | 0 int8 (4 per word), 1 int4 (8), 2 ternary (16) |
| `hdr` | 35 | each row starts with an fp32 scale word |
| `scale` | 34:31 | scalar register holding x_scale |
| `rscale` | 30:27 | scalar register holding the row scale when `hdr` = 0 (0 = 1.0) |
| `xbase` | 26:17 | XBUF 128-bit word holding column 0 |
| `out` | 16:4 | SCRATCH address of row 0's result |
| `argmax` | 3 | no store: keep the index of the largest y (first maximum wins), merged per position K |
| `accum` | 2 | reserved (the fp32 accumulate path was removed for area; adds go through the VPU) |
| `base_kv` | 1 | base += (H >> kvshift) * hs_sd |
| `head_h` | 0 | out += H * hs_scr, xbase += H * hs_xb / 16; argmax index += H * hs_scr (16 bits) |

The classifier in row chunks (prefill and speculative programs) is one
argmax MXU per chunk inside LOOP H: its index is row + H * hs_scr (+ `rstride`
for a section that starts at a later row, docs/ablations/classifier.md).

## DMA (0x03)

| field | bits | meaning |
|-------|------|---------|
| `mode` | 118:115 | LOAD 0, STORE 1, DEQ 2, XROW 3, SCATTER 4, SREG 5 |
| `base` | 114:94 | SDRAM word address (+ POS * pstride + TOK * tstride), or RING |
| `pstride`, `tstride` | 93:78, 77:62 | per-POS and per-TOK (or per-H, `t_is_h`) strides |
| `local` | 61:48 | SCRATCH word address or XBUF byte address |
| `n` | 47:34 | count (with `nfp`: POS + n) |
| `nfp` | 33 | count relative to POS |
| `stride` | 32:17 | SCATTER: SDRAM word stride between consecutive bytes |
| `fmt` | 16:15 | DEQ: int8 / int4 |
| `sreg` | 14:11 | XROW: register with the row's scale; SREG: the register to store |
| `base_kv` | 10 | base += (H >> kvshift) * hs_sd + L * ls_sd |
| `local_h` | 9 | local += H * hs_xb (XROW, SCATTER) or H * hs_scr (LOAD, STORE, DEQ) |
| `base_k` | 8 | base += K * ks_sd (the position's slot in a batch) |
| `t_is_h` | 7 | tstride multiplies H instead of TOK |

| mode | effect |
|------|--------|
| LOAD | SCRATCH[local + i] = SDRAM[addr + i], i < n words |
| STORE | SDRAM[addr + i] = SCRATCH[local + i] |
| DEQ | row at addr = [fp32 scale][packed int8/int4]: SCRATCH[local + i] = itof(w[i]) * scale (the embedding lookup; computed by the MXU's post stage) |
| XROW | SDRAM[addr] = s[sreg]; SDRAM[addr + 1 + k] = XBUF bytes local + 4k..4k+3 (a K row of the KV cache with its scale) |
| SCATTER | byte lane (POS & 3) of SDRAM[addr + i * stride + (POS >> 2)] = XBUF byte local + i (a V column: V is stored transposed) |
| SREG | SDRAM[addr] = s[sreg] |

## SETS (0x04), SETH (0x06), SETK (0x0A)

| op | field | bits | meaning |
|----|-------|------|---------|
| SETS | `r` | 118:115 | destination register |
| SETS | `imm` | 31:0 | value |
| SETH | `hs_scr` | 118:106 | SCRATCH stride per H |
| SETH | `hs_xb` | 105:93 | XBUF byte stride per H |
| SETH | `hs_sd` | 92:72 | SDRAM stride per KV head |
| SETH | `kvshift` | 71:69 | KV head = H >> kvshift (grouped-query attention) |
| SETH | `ls_sd` | 68:48 | SDRAM stride per layer L |
| SETH | `ks_sd` | 47:27 | SDRAM stride per position slot K |
| SETK | `kmax` | 118:103 | the largest batch this program supports (1..15) |

## LOOP (0x07), LOOPL (0x08), LOOPK (0x09)

| field | bits | meaning |
|-------|------|---------|
| `count` | 118:103 | iterations (LOOP, LOOPL; LOOPK runs BATCH iterations) |
| `len` | 102:93 | instructions in the body |
| `rw` | 92 | LOOPK: rewind the weight ring to the loop's start every iteration, so each position of the batch reads the same streamed weights; ring credits are held until the loop exits |
| `pred` | 91 | LOOPK: start at the first position whose next token is needed - inside the prompt only the last prompt position (K = PLEN-1-POS), in generation every position |

H and L read 0 outside their loops. A LOOP may sit inside a LOOPL body, and a
LOOPK inside either.

## Runs

A run processes BATCH positions starting at POS:

- **inside the prompt**: BATCH = min(KMAX, PLEN - POS) (prefill). A batch that
  does not reach the end of the prompt skips every SKIP_PROMPT instruction
  (final norm, classifier) and emits nothing.
- **generation**: BATCH = 1 + the number of drafts.
- **speculative mode** (host `V 1`): every token-emitting run - each
  generation run and the run that ends the prompt - first waits for the host's
  drafts (`D`), and the batch is the current token(s) plus the drafts.

At END the controller compares each draft with its own argmax at the previous
position, accepts the longest matching prefix, emits the accepted drafts and
then its own next token, sends 0xFFFE in speculative mode, and continues at
the newest token. Because every emitted token is the chip's own argmax, the
output equals plain greedy decoding (docs/speculative.md). After NGEN tokens
it sends 0xFFFF and stops.
