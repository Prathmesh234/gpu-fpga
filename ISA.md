# ISA.md — Instruction Set Architecture (v1.0)

> The frozen contract between hardware and software. The decoder implements exactly
> this; the assembler and compiler emit exactly this. **Changes after Phase 5 cost
> triple** — they touch decoder, assembler, compiler, and every test. If a change is
> unavoidable, bump the version and grep the whole repo.

## 1. Overview

- Fixed-width **16-bit** instructions, word-addressed program memory, PC starts at `0x000`.
- 8 general-purpose 16-bit registers **R0–R7** per lane. All symmetric; software
  conventions (Section 7) reserve R6/R7 by custom, not hardware.
- SIMT: one instruction stream per warp, executed by 4 lanes in lockstep; per-lane
  effects gated by the active mask. 2 warps share the pipeline.
- All arithmetic is 16-bit two's-complement. Overflow wraps silently.

## 2. Encoding Formats

```
R-format (register ops)          I-format (imm ops / memory)
15    12 11   9 8    6 5      0  15    12 11   9 8    6 5      0
[opcode][ rd  ][ rs1 ][ rs2   ]  [opcode][ rd  ][ rs1 ][ imm6  ]
                       (bits 5:3                        unsigned
                        = rs2,                          0..63
                        bits 2:0
                        ignored)

J-format (control flow — no dest register needed, so bits 11:0 = address)
15    12 11                   0
[opcode][      addr12         ]   absolute word address 0..4095
```

**Design decision:** JMP/BRZ/MPUSH use J-format with a 12-bit absolute target so
programs are not capped at 64 instructions by the 6-bit immediate. (imm6 remains the
cap for LDI constants and LDR/STR offsets.)

## 3. Opcode Table

| Op | Mn | Fmt | Semantics (per active lane unless noted) | Phase |
|---:|---|---|---|---|
| 0 | `NOP` | — | nothing | 5 |
| 1 | `ADD` | R | `Rd = Rs1 + Rs2` | 5 |
| 2 | `SUB` | R | `Rd = Rs1 - Rs2` | 5 |
| 3 | `MUL` | R | `Rd = (Rs1 * Rs2)[15:0]` (low half) | 5 |
| 4 | `LDI` | I | `Rd = zero_extend(imm6)` (0..63) | 5 |
| 5 | `LDR` | I | `Rd = mem[Rs1 + imm6]` (via LSU) | 5 |
| 6 | `STR` | I | `mem[Rs1 + imm6] = Rd` (via LSU) | 5 |
| 7 | `CMP` | R | set per-lane flags: `Z = (Rs1==Rs2)`, `LT = (Rs1 <s Rs2)` (signed) | 5 |
| 8 | `BRZ` | J | if lane 0's `Z`: `PC = addr12` — **uniform branches only** (§5) | 5 |
| 9 | `JMP` | J | `PC = addr12` (warp-wide, unconditional) | 5 |
| 10 | `TID` | R | `Rd = lane_id` (0..3), hardwired per lane | 6 |
| 11 | `MPUSH` | J | push `{mask, addr12}`; `mask &= LT_vector` (§6) | 8 |
| 12 | `MPOP` | — | *pseudo — see §6; hardware pops automatically at the saved address* | 8 |
| 13 | `SHR` | I | `Rd = Rs1 >>> imm6` (arithmetic shift right) | 12 |
| 14 | `FMUL` | R | `Rd = (Rs1 * Rs2) >>> 8` from 32-bit intermediate — Q8.8 multiply (§8) | 12 |
| 15 | `HALT` | — | mark this warp DONE; core done when all warps DONE | 5 |

Unlisted encodings are illegal; decoder treats them as NOP (and a debug breadcrumb
write is welcome). Fields marked "ignored" must be assembled as 0.

## 4. Flags

Each lane owns two flag bits, written **only** by CMP, read by BRZ (Z, lane 0) and
MPUSH (LT, all lanes). Flags survive until the next CMP — including across a
scheduler warp-switch (they are per-warp per-lane state; see INTERFACES.md).

## 5. Uniform vs Divergent Control Flow — the two-regime rule

- **Uniform** (all lanes agree by construction — fixed trip-count loops, argmax on
  thread 0): use `CMP` + `BRZ`/`JMP`. `BRZ` samples **lane 0's** Z flag; the
  assembler/compiler must only emit it where all active lanes provably agree.
  Hardware does not check. This is a documented sharp edge, accepted for simplicity.
- **Divergent** (lanes may disagree — `if` on data): use the mask instructions, §6.

## 6. Divergence: MPUSH / reconvergence

State per warp: 4-bit `active_mask` (reset `1111`) + reconvergence stack, **depth 4**
entries of `{mask[3:0], addr[11:0]}`. Stack overflow is illegal (assembler enforces
nesting ≤ 4); behavior on overflow is undefined.

- `MPUSH addr12`: push `{current_mask, addr12}`; then `active_mask &= LT_vector`
  (lanes whose last CMP made LT true stay live; others become ghosts).
- **Auto-pop:** whenever `PC == top-of-stack.addr` at fetch of that instruction, the
  hardware pops and restores the saved mask *before* executing it. `MPOP` therefore
  exists as an assembler label-marker only and emits no instruction. (Opcode 12 stays
  reserved in case explicit pops are ever needed for else-clauses.)
- Ghost lanes execute everything but their regfile write-enable and LSU requests are
  gated off. Flags: ghost lanes' flags are also write-gated (CMP in a body doesn't
  disturb sleeping lanes).
- If `active_mask` becomes `0000`, the warp still walks the body (simple, correct,
  slightly wasteful — accepted).
- `if (a < b) { body }` lowering:

```
    CMP  Ra, Rb          ; LT per lane
    MPUSH end_if         ; ghosts the >= lanes
      ... body ...
end_if:                  ; auto-pop reconverges here
```

Other comparisons by rewriting: `a > b` → `CMP Rb, Ra`; `a <= b` → swap + invert is
NOT available (no mask-invert op) — compiler must restructure. Documented limitation.

## 7. Software Conventions (not hardware-enforced)

| Reg | Convention |
|---|---|
| R0–R5 | expression temporaries / allocatable |
| R6 | base-address register (memmap constants get built here) |
| R7 | spill pointer → `0xF00` scratch region |

Constants > 63: assembler/compiler places them in a literal pool in memory and emits
`LDR` — or synthesizes via `LDI`+`SHR`/adds when cheaper. (imm6 is the price of the
16-bit encoding; see the guide, Phase 4.)

## 8. Fixed-Point (Q8.8) — Phase 12

Values are `round(x * 256)` in int16 (range −128.0 … +127.996). Multiply **must** use
`FMUL` (32-bit intermediate, then `>>> 8`); a `MUL`-then-`SHR` sequence is WRONG for
Q8.8 because `MUL` keeps only the low 16 bits of the product. Add/sub are plain
ADD/SUB. Saturation: none (wraps); keep weights/activations small enough — the NumPy
oracle validates this before any kernel runs.

## 9. Assembly Syntax (asm.py)

```
; comment
label:
    LDI  R2, 5           ; Rd, imm
    ADD  R3, R1, R2      ; Rd, Rs1, Rs2
    LDR  R1, R0, #16     ; Rd, Rs1(base), #imm offset
    STR  R3, R0, #48     ; Rd(source), Rs1(base), #imm  — note: Rd is the DATA
    CMP  R1, R2
    MPUSH end_if
    BRZ  loop            ; label → addr12
end_if:
    HALT
.word 0x0153             ; literal data word (for literal pools)
```

Two-pass: pass 1 records label addresses, pass 2 encodes. `--annotate` prints each
instruction's field breakdown. Assembler errors (not warnings): imm > 63, undefined
label, mask nesting > 4, STR/LDR offset out of range.

## 10. Worked Encoding Example

`ADD R0, R1, R2` → opcode=1, rd=0, rs1=1, rs2=2
→ `0001 000 001 010 000` = `0b0001_0000_0101_0000` = **0x1050**

(rs2 sits in bits 5:3; bits 2:0 are zero.)

## 11. Version Log

- **v1.0** — initial freeze. R/I/J formats; 14 defined opcodes; auto-pop
  reconvergence; lane-0 BRZ rule; FMUL for Q8.8.
