# INTERFACES.md — Module Contracts

> Exact ports + cycle-level timing in plain English, per module. Most integration
> bugs are two modules disagreeing about timing; this file is where the disagreement
> gets settled BEFORE code exists. Paste the relevant section into every prompt that
> generates or edits a module.

## 0. Global Conventions

- Single clock `clk` (27 MHz). Synchronous, active-high `rst`; every `reg` resets.
- **Pulse** = high for exactly 1 clock cycle. **Level** = held until consumer reacts.
- Handshake pattern used everywhere: requester holds `req`/`send` high with stable
  payload until the server pulses its done/valid signal; requester drops within 1
  cycle of the pulse. Every testbench includes a ≥100-cycle watchdog that FAILs a
  hung case.
- All module outputs that cross module boundaries are registered unless noted.
- Buses little-endian bit order `[15:0]`; memory addresses are word addresses `[11:0]`.

---

## 1. `uart_rx`  (Phase 2)

| Port | Dir | Width | Meaning |
|---|---|---|---|
| `clk, rst` | in | 1 | |
| `rx` | in | 1 | raw pin — module internally 2-FF-synchronizes it |
| `byte_out` | out | 8 | received byte |
| `byte_valid` | out | 1 | **pulse**, byte_out stable that cycle and until next byte completes |

Timing: divisor `BAUD_DIV = 234` (localparam). On synchronized falling edge from
idle, count `BAUD_DIV/2` to mid-start-bit, verify still low (else abort to IDLE),
then sample every `BAUD_DIV` cycles, LSB first, 8 bits; ignore stop-bit value; pulse
`byte_valid` one cycle after the last data sample. Ready for a new start bit
immediately (back-to-back bytes must work).

## 2. `uart_tx`  (Phase 2)

| Port | Dir | Width | Meaning |
|---|---|---|---|
| `byte_in` | in | 8 | data, must be stable while `send & !busy` |
| `send` | in | 1 | pulse (or level; sampled only when `!busy`) |
| `tx` | out | 1 | idles high |
| `busy` | out | 1 | level, high from accepting a byte until stop bit completes |

Timing: on `send && !busy`, latch byte, drive start(0) + 8 data LSB-first + stop(1),
each `BAUD_DIV` cycles. `busy` falls the cycle after the stop bit ends. Caller rule:
never assert `send` while `busy` (dma waits on `!busy`).

## 3. `sram`  (Phase 3)

| Port | Dir | Width | Meaning |
|---|---|---|---|
| `addr` | in | 12 | word address, sampled on clk edge |
| `wdata` | in | 16 | |
| `we` | in | 1 | write enable, sampled with addr |
| `rdata` | out | 16 | **valid one cycle after** addr was sampled |

The 1-cycle read latency is THE timing fact of this project. Write-then-read same
address on consecutive cycles returns the new data (write-first behavior); don't
depend on same-cycle read-during-write. Exactly one physical port: `top.v` muxes it
— dma owns it when core is idle, core owns it while running (see SPEC §7).

## 4. `dma`  (Phase 3)

| Port | Dir | Width | Meaning |
|---|---|---|---|
| `rx_byte, rx_valid` | in | 8, 1 | from uart_rx |
| `tx_byte, tx_send` | out | 8, 1 | to uart_tx; also `tx_busy` in |
| `mem_addr, mem_wdata, mem_we` | out | 12, 16, 1 | its side of the SRAM mux |
| `mem_rdata` | in | 16 | 1-cycle-late per sram contract |
| `gpu_start` | out | 1 | **pulse** on cmd 0x03 |
| `core_busy` | in | 1 | level from core; while high, dma ignores WRITE/START (READ of results allowed only when low too — keep it simple: ignore ALL cmds while high) |

FSM: `WAIT_MAGIC → CMD → A_HI → A_LO → L_HI → L_LO → (PAYLOAD_HI ↔ PAYLOAD_LO)* → WAIT_MAGIC`
for WRITE (assemble hi,lo → one 16-bit word → one `mem_we` pulse, increment addr);
for READ, per word: drive addr, wait 1 cycle for rdata, send hi byte (wait `!tx_busy`),
send lo byte, next word. Any byte ≠ 0xA5 in WAIT_MAGIC is discarded (resync).

## 5. `regfile`  (Phase 5; ×4 lanes in Phase 6; ×2 warps in Phase 9)

| Port | Dir | Width | Meaning |
|---|---|---|---|
| `raddr1, raddr2` | in | 3, 3 | |
| `rdata1, rdata2` | out | 16, 16 | **combinational** (async read — 8 regs is tiny) |
| `waddr` | in | 3 | |
| `wdata` | in | 16 | |
| `wen` | in | 1 | sampled on clk edge; **already gated by lane mask** upstream (core gates; regfile itself is mask-oblivious) |

## 6. `alu`  (Phase 5)

Pure combinational. In: `a[15:0], b[15:0], op[3:0], shamt[5:0]`. Out: `y[15:0]`,
`z_flag` (a==b for CMP), `lt_flag` (signed a<b). Implements ADD/SUB/MUL(low16)/
SHR(arith)/FMUL((a*b)>>>8 from 32-bit signed intermediate). CMP drives flags only;
`y` is don't-care for CMP. Flag *registers* live in the core (per warp per lane),
written on CMP's EXECUTE cycle, gated by the active mask.

## 7. `core`  (Phases 5→9, grown incrementally)

External ports:

| Port | Dir | Width | Meaning |
|---|---|---|---|
| `start` | in | 1 | pulse (gpu_start from dma) |
| `busy` | out | 1 | level, high FETCH-through-HALT-of-all-warps |
| `mem_addr, mem_wdata, mem_we` | out | 12, 16, 1 | its side of the SRAM mux |
| `mem_rdata` | in | 16 | |

Internal architectural state (all per-warp unless marked shared):
`pc[11:0]`, `active_mask[3:0]`, reconvergence stack (4 × {mask,addr}) + sp,
per-lane flags Z/LT, per-lane regfiles, `warp_state` (READY/WAITING/DONE);
**shared:** fetched instruction latch, FSM state, lane ALUs, LSU, cycle counter.
*(Phase 9 audit question for every new reg: per-warp or shared? Justify.)*

FSM timing (final form; Phase 5 uses the subset without SELECT_WARP/REQUEST/WAIT):

- `SELECT_WARP`: pick lowest-numbered READY warp (round-robin tiebreak optional);
  none READY & none WAITING & all DONE → core done (drop `busy`, write 0xD05E to
  0xFFF via a final store sequence); none READY but some WAITING → spin here.
- `FETCH`: drive `mem_addr = pc`; **auto-pop check happens here**: if
  `pc == stack.top.addr && sp > 0`, pop and restore mask before proceeding.
- `DECODE`: latch `mem_rdata` → `instr`; slice fields; read regfiles (async).
- `REQUEST` (LDR/STR only): present per-lane requests (mask-gated) to lsu_arbiter;
  mark warp WAITING; go to SELECT_WARP next cycle (pipeline released).
- `WAIT`: *not a real state after Phase 9* — folded into the WAITING warp-state;
  Phase 7 (single warp) implements it literally as a spin state until `all_done`.
- `EXECUTE`: ALU ops compute; CMP writes flags (mask-gated).
- `UPDATE`: writeback `Rd` (mask-gated `wen`); `pc <= pc+1` or branch target;
  HALT → warp DONE; back to SELECT_WARP.

LDR result path: when lsu `all_done` fires, captured lane data is written into the
waiting warp's regfiles (mask-gated) and that warp → READY. This writeback happens
from the LSU capture registers, independent of which warp currently occupies EXECUTE.

## 8. `lsu_arbiter`  (Phase 7)

| Port | Dir | Width | Meaning |
|---|---|---|---|
| `req` | in | 4 | per-lane request bits (already mask-gated), held until `all_done` |
| `addr0..3` | in | 4×12 | per-lane word addresses, stable while req held |
| `wdata0..3` | in | 4×16 | |
| `we` | in | 1 | 1=store, 0=load (whole warp is same op — one instruction) |
| `rdata0..3` | out | 4×16 | capture registers, valid at `all_done`, stable until next req |
| `all_done` | out | 1 | **pulse** |
| `mem_addr, mem_wdata, mem_we, mem_rdata` | — | | its side of the SRAM mux |

Timing: latch `req` vector on first cycle; walk set bits lane 0→3, one per cycle.
Loads: drive addr cycle N, capture `mem_rdata` cycle N+1 (overlap the next lane's
addr with this lane's capture — 4-lane load = 5 cycles total, not 8). Stores: one
cycle per lane. Pulse `all_done` the cycle after the last capture/store. Two lanes
same address: fine (sequential). `req == 0000` (fully ghosted warp): pulse
`all_done` immediately next cycle.

## 9. `top`  (Phase 3+)

Wires everything; owns the SRAM port mux (`core.busy ? core : dma`), connects the
2-FF-synchronized `uart_rx`, and assigns debug LEDs (suggest: led[0]=heartbeat blink,
led[1]=core.busy, led[2]=dma in PAYLOAD, led[3..5]=fsm state bits), and (Phase 9
stretch) the rPLL. Constraint file `constraints/tangnano20k.cst` maps clk/rx/tx/leds
— pin numbers verified against Sipeed's official pinout, never from memory.

## 10. `dispatcher`  (Phase 10, optional)

`start` pulse in → pulse `core0.start` and `core1.start` with `block_id` inputs 0/1
(constant per core); `busy` = OR of core busies; done when both drop. Cores get
private instruction BRAM copies; data SRAM partitioned by address range (core 1's
kernel uses global id = block_id*4 + TID for addressing; no hardware change).

---

*Change protocol: edit this file and the module in the same commit, and re-run
`make sim`. A mismatch between this file and RTL is a bug in whichever was edited last.*
