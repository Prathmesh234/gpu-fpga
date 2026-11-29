# TLLM — an LLM inference chip for the Tang Nano 20K

Status: v1 spec (the contract between the RTL units, the Python reference
model and the compiler). Measured facts it is built on:

- host -> FPGA link: 1290 KB/s (12.9 Mbaud, libusb; 784 KB/s at the old 8M setting); FPGA -> host: ~54 KB/s; RTT 1-6 ms
  (docs/link.md)
- in-package SDRAM: 8 MB, 2M x 32, 278 MB/s streaming at 72 MHz (docs/sdram.md)
- GW2AR-18: 20.7k LUT4, 15.5k FF, 46 BSRAM (18 Kbit), DSP multipliers

## Two regimes

1. **Resident** (model fits in 8 MB): weights + KV cache live in SDRAM. Bound
   by SDRAM bandwidth: bytes/token / 278 MB/s. The FPGA generates tokens on
   its own; the host sends the prompt and receives token ids (2 bytes each).
2. **Streamed** (e.g. BitNet b1.58 3B): weights live in host RAM and stream
   over the link into an SDRAM ring buffer, continuously, in program order;
   KV cache + activations stay on the board. Bound by bytes/token / 1.29 MB/s,
   so everything is about bits per weight on the wire (ternary: 1.6 bit) and
   tokens per weight pass (prefill, batching, speculation). (v2)

## Block diagram

```
 UART 8M ──> rx ──┬─> host cmd decoder ──> SDRAM writer (model load, ring fill)
                  │
 UART <── tx_throttle <── token out / credits / debug
                                            ┌──────────────────────┐
  instr mem (128-bit) ──> CONTROLLER ──────>│ dispatch, sregs, pos │
                              │  │  │       └──────────────────────┘
                 ┌────────────┘  │  └──────────────┐
                 v               v                 v
               VPU             MXU                DMA
        (fp32 vector ops)  (int8 x Wq matvec)  (SDRAM <-> scratch/xbuf)
           │    │             │   ^   │             │
           v    v             v   │   v             v
       SCRATCH (fp32)      XBUF (int8, 128-bit wide)   SDRAM arbiter -> sdram_stream
```

Units run one at a time (the controller waits for `done`); overlap is a
later optimisation.

## Memories

| memory   | organisation                         | ports | users |
|----------|--------------------------------------|-------|-------|
| SCRATCH  | 8192 x 32-bit fp32 words (16 BSRAM)  | 1R 1W, 1-cycle read latency | VPU (R/W), MXU (W), DMA (R/W) |
| XBUF     | 1024 x 128-bit (16 KB, 8 BSRAM), byte-writable | 1R (128-bit) 1W (byte) | VPU QUANT8 (W), MXU (R), DMA (R) |
| IMEM     | 256 x 128-bit (2 BSRAM)              | host write, controller read | |
| SDRAM    | 2M x 32-bit words                    | via arbiter | MXU stream, DMA, host loader |

The controller owns the scratch/xbuf port muxes; only the active unit drives
them.

## Numerics (bit-exact contract)

- fp32 = IEEE-754 binary32, round-to-nearest-even on every add/mul,
  **denormals flushed to zero** on inputs and outputs (sign kept), no NaN/Inf
  handling beyond what falls out (inputs never contain them).
- itof: int32 -> fp32, RNE. ftoi (QUANT8): RNE (ties to even, = numpy.rint)
  then clamp to [-127, 127].
- MXU: acc = sum over the row of x_q[j] * w_q[j] in exact int32;
  y = fmul(fmul(itof(acc), row_scale), x_scale) - exactly that order.
- Special functions (exp2, recip, rsqrt) are table + linear interpolation in
  fixed point, defined exactly in `llm/ref/vpu_ref.py`; the RTL must match
  that Python bit for bit.

## Weight formats (32-bit SDRAM words, little endian)

| fmt | code | weights/word | encoding |
|-----|------|--------------|----------|
| I8  | 0 | 4  | byte k = column 4w+k, signed int8 |
| I4  | 1 | 8  | nibble k (bits 4k+3:4k) = column 8w+k, signed int4 (-8..7) |
| T2  | 2 | 16 | 2 bits per weight: 00 = 0, 01 = +1, 11 = -1, 10 = 0 |

A matrix is stored row-major, each row padded to whole words. With `HDR=1`
every row starts with one extra word: its fp32 row scale. Without a header
the row scale is the instruction's scalar.

XBUF holds the int8 input vector; byte j = column j. Row word w reads XBUF
word (w >> 2) lane (w & 3) for I8, (w >> 1) half (w & 1) for I4, w for T2
(lanes of 32/64/128 bits). Columns beyond the true length must be 0 in XBUF.

## Model memory layout (resident, llama2.c family)

All in SDRAM, word addressed, every matrix stored with `HDR=1` (per-row
scale). Per layer: wq, wk, wv, wo, w1, w2, w3 (I8 or I4), norm weights fp32.
Token embedding table = classifier (tied) in I4/I8 with headers: the DMA's
DEQ mode turns row `token` into fp32. RoPE tables: for each pos, `dim` cos
values and `dim` signed-sin values (fp32), expanded to full width.
KV cache (int8): for each layer and kv head, K rows `[scale][hd bytes]`
(HDR=1, I8) per position, and V transposed: row d = position bytes, stride
`max_seq/4` words, scale folded into the softmax weights (see compiler).

## Controller ISA (128-bit instructions)

`[127:120]` opcode. Scalar registers s0..s15 hold fp32 (or int) bit patterns;
s0 reads 0. Special registers: POS (current position), TOK (current token),
PLEN (prompt length), NGEN (tokens to generate).

Address expressions (SDRAM word addresses, 21 bits): `base + POS*pstride +
TOK*tstride` where the instruction carries base and the two strides.

| op | name   | fields | semantics |
|----|--------|--------|-----------|
| 0x01 | VOP | vop, dst, a, b, n (or n = POS+1+noff), strides, b_swap, s,t (sreg idx), r (sreg dst) | one VPU command |
| 0x02 | MXU | sdram addr expr, rows (or POS+1), row_words (or (POS+4)/4), row_stride, fmt, hdr, scale sreg, xbuf base, out dst (scratch) or ARGMAX | one matvec |
| 0x03 | DMA | mode, sdram addr expr, local addr, n, stride | SDRAM <-> scratch/xbuf |
| 0x04 | SETS | r, imm32 | s[r] = imm |
| 0x05 | END  | | token boundary: see below |
| 0x06 | NOP  | | |

Flags common to all: `SKIP_PROMPT` (bit 119): skip this instruction while
POS+1 < PLEN (no lm_head on prompt tokens).

END: if POS+1 < PLEN then TOK = prompt[POS+1] else (TOK = sampled; send TOK
to host); POS++; if POS == PLEN+NGEN-1... stop and send 0xFFFF; else jump to 0.

Exact bitfields live in `llm/ref/isa.py` (the single source of truth that both
the assembler and `rtl/ctrl.sv` follow).

## VPU commands (vop)

Vector ops over SCRATCH, element i uses addresses `dst + i*ds`, `a + i*as`,
`b + (i*bs ^ swap)`; strides are 0 (broadcast), 1 or 2. `s`, `t` are fp32
scalars. Reductions return a scalar result r.

| vop | name | per element / result |
|-----|------|----------------------|
| 0 | ADD   | D = A + B |
| 1 | SUB   | D = A - B |
| 2 | MUL   | D = A * B |
| 3 | MULS  | D = A * s |
| 4 | ADDS  | D = A + s |
| 5 | EXPS  | D = exp(A - s)              (softmax numerator) |
| 6 | SILUMUL | D = silu(A) * B           (SwiGLU) |
| 7 | MULADD | D = A * s + B              (residual / scaled add) |
| 16 | SUM   | r = sum A (sequential order) |
| 17 | SUMSQ | r = sum A*A (sequential order) |
| 18 | MAX   | r = max A |
| 19 | ABSMAX | r = max |A| |
| 24 | QUANT8 | XBUF byte (dst + i) = clamp(rint(A * s)) |
| 32 | SRSQRT | r = rsqrt(s) (scalar) |
| 33 | SRECIP | r = 1 / s |
| 34 | SMUL   | r = s * t |
| 35 | SADD   | r = s + t |

## Host protocol (8 Mbaud, host -> FPGA)

| cmd | payload | effect |
|-----|---------|--------|
| `E` | | reply `e` |
| `W` | addr[3] nwords[3] data[4n] | write SDRAM (model load) |
| `C` | crc check addr[3] nwords[3] | reply crc32 of the region |
| `I` | n[2] then n x 16 bytes | load IMEM |
| `G` | plen[2] ngen[2] tokens[2*plen] | run: generate; FPGA streams token ids (2 bytes each) then 0xFFFF |
| `S` | | dump stats: cycle counters per unit |

## VPU (exact definitions; details in docs/vpu.md, model ref/vpu_ref.py)

- FTZ corner: results are rounded to 24 bits with an unbounded exponent and
  flushed if the rounded magnitude is below 2^-126 (so fmul results in
  [2^-126 - 2^-151, 2^-126) become 2^-126). Every NaN result is 0x7FC00000.
- exp(x) = 2^(x log2 e) with |x| log2 e formed in fixed point (26 fraction bits,
  L = round(log2(e) 2^26) = 96817625), recip and rsqrt by 512-entry tables of
  C0[23:0], C1[11:0] with linear interpolation; table contents are generated
  deterministically by `vpu_ref.gen_tables()` (ref/vpu_tables.hex,
  rtl/fp32_tables.sv). Max relative error ~1e-6. recip(+-0) = +-2^127,
  rsqrt(+-0) = sqrt(2) 2^63, rsqrt(x < 0) = NaN.
- SILUMUL: D = fmul(fmul(A, recip(fadd(1, exp(-A)))), B).
- SUM / SUMSQ are not sequential: 8 interleaved partial sums (element i goes to
  slot i mod 8, each slot starts at -0), folded as ((((((p0+p1)+p2)+p3)+p4)+p5)+p6)+p7.
- MAX uses the total order of the FTZ'd bit patterns (-0 < +0), start -Inf;
  ABSMAX starts at +0. r = 0 for elementwise ops.
- B with bswap is b + ((i*bs) ^ 1) (offset swap, pairs relative to b).
- QUANT8 ftoi8: NaN -> 0, +-Inf -> +-127; XBUF byte address (dst + i) mod 2^14.
- In place is supported when dst equals a (ds = as >= 1) or b (ds = bs >= 1,
  bswap allowed); other dst/source overlaps are undefined.
