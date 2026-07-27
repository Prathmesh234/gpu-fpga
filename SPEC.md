# SPEC.md — Tang Nano 20K SIMT GPU

> The one-page truth about this system. Every AI session reads this first.
> Update it whenever the design changes. If code and SPEC disagree, the SPEC is the bug report.

## 1. Project

A 16-bit SIMT GPU on a Sipeed Tang Nano 20K FPGA. A macOS host compiles kernels
(Python assembler, later Python compiler) and streams program + data over USB UART.
The FPGA executes them on 1 core × 2 warps × 4 ALU lanes and the host reads results
back from shared SRAM. End goal: MNIST digit inference (196→16→10 int16 MLP) with
no CPU, no OS, no framework.

## 2. Hardware & Host

| Item | Value |
|---|---|
| Board | Sipeed Tang Nano 20K |
| FPGA | Gowin GW2AR-LV18QN88C8/I7 (~20K LUT4, ~828 Kbit BRAM) |
| Clock | 27 MHz crystal, single clock domain (PLL ×2 = 54 MHz is a Phase 9 stretch goal only) |
| USB-UART | onboard BL616; Verilog sees clean `rx`/`tx` pins; device appears as `/dev/cu.usbserial-*` on macOS |
| Host | macOS (Apple Silicon), Python 3 + pyserial + numpy |
| Toolchain | oss-cad-suite: iverilog + GTKWave (sim), yosys → nextpnr-himbaechel → openFPGALoader (hardware) |

## 3. System Block Diagram

```
 HOST (macOS)                          FPGA (27 MHz domain)
 ------------                          -------------------------------------------
 kernel.jpp                              uart_rx ──► dma ──writes──► sram (BRAM)
   │ jppc.py / asm.py                                 │                ▲
   ▼                                                  │ gpu_start     │ one port
 program.hex ──► send.py ══USB/UART══►                ▼                │
   + data (weights, image)              ┌──────────── core ────────────┴─────┐
                                        │ warp_sched → pc/fetch → decode     │
 results ◄══USB/UART══ dma READ ◄──sram │ mask+stack   lane0..3 (alu+regfile)│
                                        │ lsu_arbiter (4 req → 1 sram port)  │
                                        └────────────────────────────────────┘
```

## 4. Memory

Single shared SRAM: **4096 × 16-bit words (8 KB)**, synchronous, **single port**,
**1-cycle read latency** (address sampled on clk edge N → rdata valid at edge N+1).
Word-addressed (addresses below are word addresses). Yosys infers it from the
standard `reg [15:0] mem [0:4095]` pattern — no vendor primitives.

### Memory map (word addresses)

| Range | Contents |
|---|---|
| `0x000–0x0FF` | program (instructions; PC starts at 0x000) |
| `0x100–0x1FF` | input data (image / vectors) |
| `0x200–0x8FF` | weights and biases |
| `0x900–0x9FF` | activations / results |
| `0xF00–0xF7F` | compiler spill scratch |
| `0xF80–0xFEF` | debug breadcrumbs |
| `0xFF0` | cycle counter low 16 (Phase 9) |
| `0xFF1` | cycle counter high 16 (Phase 9) |
| `0xFFF` | status word: core writes 0xD05E on HALT of all warps |

All addresses are named constants in one place on each side:
`rtl/memmap.vh` (Verilog) and `tools/memmap.py` (Python). Never hardcode them elsewhere.

## 5. Host ↔ FPGA Protocol (UART, 115200 baud, 8N1)

Baud divisor at 27 MHz: **234** clocks/bit (27_000_000 / 115_200 ≈ 234.375; error < 0.2%, fine).

Frame format (all multi-byte fields **big-endian**; addr/len are **word** units):

```
[0xA5] [cmd] [addr_hi] [addr_lo] [len_hi] [len_lo] [payload…]

cmd 0x01 WRITE : payload = len words, each as 2 bytes hi,lo → sram[addr..addr+len-1]
cmd 0x02 READ  : no payload; FPGA replies len words, each hi,lo
cmd 0x03 START : no addr/len payload bytes are used (send zeros); pulses gpu_start
```

Notes: no ACKs, no CRC (USB link is reliable at this rate); host-side `send.py --test`
round-trips 4 KB random data as the health check. Unknown cmd or bad magic → DMA FSM
returns to WAIT_MAGIC (self-resynchronizing).

## 6. Execution Model (summary — full contract in ISA.md)

- 1 core, **2 warps**, **4 lanes/warp**. Lane thread IDs 0–3 hardwired; warp ID 0–1.
- Global thread id (Phase 10+, if dual-core built): `block_id*4 + TID`.
- Core FSM (final form, grown incrementally):
  `IDLE → SELECT_WARP → FETCH → DECODE → REQUEST → WAIT → EXECUTE → UPDATE → (DONE)`
- Divergence: 4-bit active mask per warp + reconvergence stack, **depth 4** per warp.
- Memory ops serialize through `lsu_arbiter` (one lane per cycle); issuing warp parks
  in WAITING; scheduler runs the other warp meanwhile.

## 7. Module Inventory

| Module | One-line responsibility | Phase |
|---|---|---|
| `uart_rx.v` | serial byte in → `byte_out` + 1-cycle `byte_valid` pulse | 2 |
| `uart_tx.v` | `byte_in` + `send` pulse → serial out; `busy` while shifting | 2 |
| `sram.v` | 4096×16 single-port sync BRAM wrapper | 3 |
| `dma.v` | UART protocol FSM: WRITE/READ/START; owns SRAM port whenever core idle | 3 |
| `regfile.v` | 8×16-bit, 2 async-read ports + 1 sync write port, per lane per warp | 5 |
| `alu.v` | combinational: ADD/SUB/MUL/FMUL/SHR + Z/LT flags | 5 |
| `core.v` | the FSM; instantiates lanes; owns PC(s), mask(s), stack(s) | 5–9 |
| `lsu_arbiter.v` | 4 lane mem requests → serialized single-port access → `all_done` | 7 |
| `top.v` | wiring: uart ↔ dma ↔ sram ↔ core; SRAM port mux (dma vs core) | 3+ |
| `dispatcher.v` | (optional) start 2 cores with block_ids, wait for dones | 10 |

SRAM port ownership: `dma` owns the port when the core is IDLE/DONE; the core owns it
while running. The core never runs while the host is loading. Enforced by the mux in `top.v`.

## 8. Design Rules

1. Synthesizable **Verilog-2001** in `rtl/`. No `initial` logic, no `#delays`, no
   `$display` outside `tb/`. No vendor primitives except Gowin `rPLL` (Phase 9 stretch).
2. `<=` in `always @(posedge clk)`; `=` in `always @(*)`; every combinational `if` has
   an `else` (no inferred latches); every `reg` has a reset value.
3. Single clock `clk` (27 MHz), synchronous active-high `rst`. External async inputs
   (`rx`) pass through a 2-FF synchronizer before any FSM sees them.
4. One module per file; module name == file name. Every module has a self-checking
   testbench `tb/tb_<name>.v` that prints PASS/FAIL and dumps a `.vcd`.
5. All timing contracts live in INTERFACES.md. All encodings live in ISA.md.
   Changes to either require updating the doc in the same commit.
6. Testbench assertions are never weakened without explicit human sign-off.

## 9. Repo Layout & Flow

```
rtl/        *.v design files + memmap.vh
tb/         tb_*.v self-checking testbenches
tools/      asm.py, send.py, memmap.py, (later) jppc.py, isasim.py
kernels/    *.s assembly, later *.jpp
constraints/tangnano20k.cst
Makefile    targets: sim (all testbenches), sim-<name>, bitstream, flash
NOTES.md    warm notes: current state + exact next bug, one entry per session
```

## 10. Current Status  *(update every session)*

- Phase: 3 complete (4096×16 SRAM and UART DMA loader)
- Last green: 10/10 random 4,096-byte WRITE/READ hardware round trips at 115200 baud
- Hardware note: Phase 3 is stored in external flash; use macOS `IOSSIOSPEED` and
  the BL616 half-duplex pattern (finish each request before receiving its reply)
- Post-Phase 2 demo: signed Q8.8 UART division is verified in SRAM; `5.5 / 2.0`
  returned `2.75` (`0x02C0`).
- Next action: Phase 4 — freeze the ISA and implement the Python assembler
