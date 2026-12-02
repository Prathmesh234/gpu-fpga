# Board bring-up notes

Facts about the Tang Nano 20K and the open-source flow that cost time to find.

## Board and tools

- Gowin GW2AR-18C (GW2A-18C family) with 8 MB in-package SDRAM, a 27 MHz
  crystal, 6 LEDs, a TF (microSD) slot, and a BL616 microcontroller as the USB
  interface (JTAG + UART).
- Open-source flow: yosys `synth_gowin`, nextpnr-himbaechel
  (`--device GW2AR-LV18QN88C8/I7 --vopt family=GW2A-18C`), gowin_pack,
  openFPGALoader (`-b tangnano20k`, SRAM load until power-off). From the OSS
  CAD suite (`~/Tools/oss-cad-suite`).
- Block RAM: yosys' Gowin library offers a true-dual-port BRAM that
  nextpnr-himbaechel cannot place; `hw/syn/brams_nodp.txt` is the library
  without it.
- The SDRAM pins are placed by the flow (no constraints needed); the
  constraints file `hw/constraints/board.cst` covers the clock, UART and LEDs.

## Clocks and timing

- nextpnr prints "Max frequency" twice; the second (post-route) is the real
  one. DSP (multiplier) paths are not timed at all.
- The chip ran at 54 MHz until 67.5 MHz was qualified (below). A 72 MHz build passes post-route timing (110 MHz)
  but computes wrong results on the board. The on-board unit tests
  (`scripts/board/unit_ops.py`) narrowed it down: every vector op, every MXU
  format and the DMA are bit-exact at 72 MHz; only the VPU's *scalar*
  results (SMUL, SADD, SUM, SUMSQ) fail, always in bit 29 (an exponent off by
  2^6), depending on the values: operands of magnitude ~1-4 fail about half
  the time, operands near 100 never did, and the same trials fail whether
  the op's unused SCRATCH addresses hold data or zeros. A value written with
  SETS through the same scalar-register and SDRAM path is always clean, and
  vector ops on the same fp32 units with the same value range are clean, so
  the fault sits on the way into or out of the VPU's scalar result register
  `r`. nextpnr does not list any VPU path as critical (its worst path is a
  host_if -> MXU carry chain at 110 MHz), so the real delay is one the flow
  does not model.
- **67.5 MHz works** (PLL preset 67): 112/112 unit tests over four seeds,
  80/80 scalar-stress trials, `make board-test`, stories260K and stories15M
  bit-exact. SDRAM capture on the rising edge (RD_LAT 3; the falling edge
  also passes the memtest), TX_GAP 1250 (~54 KB/s). It was the chip's clock
  until the placement problems below.
- A new netlist is a new placement, and nextpnr's timing report is not proof:
  a 67.5 MHz build with a rewritten ternary unpacker (100 MHz post-route)
  passed unit_ops and `scripts/board/ring_readback.py` but failed every
  streamed test, while both placements of the current netlist (seeds 2 and 3)
  pass all of them. A bitstream counts as good only after `make board-test`.
- **...and `make board-test` is not proof either.** With long-context mode
  (`V 3`) added, seed 3's 67.5 MHz placement passed the whole board suite,
  the 30,000-result scalar soak, the readback stress and normal-mode runs, yet
  ~25% of long-context runs went wrong: always layer 1's K/V of the *last*
  position of a run's batch, slightly off (an fp32 scale 0.3% away), different
  each time, layer 0 always exact. The RTL is not at fault: the simulator
  agrees with the protocol bit for bit, full-chip RTL simulation with
  board-like byte timing passes, and seed 2's placement of the *same netlist*
  passed 54 of 54 such runs. nextpnr reported 113 MHz for seed 3 - it does not
  time multiplier (DSP) paths, the likely culprit here as at 72 MHz. Every
  bitstream is now qualified with `make board-soak` (10 long-context runs, every
  K/V word compared): seed 2 0/10 failed, seed 3 6/10.
- **Multipliers between registers.** The chip's 31 multipliers were
  instantiated without their internal registers, so each sat inside a
  register-to-register path that nextpnr never timed. `hw/syn/dsp_paths.py`
  (`make dsp-check`) walks the synthesized netlist and found four with logic
  in series: the controller's POS-stride product behind a 16-bit adder
  (`pe = POS + K`) and a 4-level opcode/stride select - it sets the address of
  every POS-relative access, K rows and V scales included -, its KV-head
  product behind a shifter, and the MXU's `rows * (rwords + hdr)` word count
  behind an 11-bit adder with three LUT levels after it. Each operand is now a
  register (no extra cycles in the controller; two per MXU instruction), and
  the check enforces at most one LUT level and four carry cells on either side
  of every multiplier. On the board (`make qualify`: the board suite, then the
  soak) the fixed netlist's placements gave: 54 MHz seed 1 clean; 67.5 MHz
  seed 3 clean, seed 1 wrong results everywhere by 1-2 units in the last place
  of fp32 values (a rounding carry arriving late), seed 4 SDRAM reads failing
  their checksums; **72 MHz seed 1 clean** - including five unit-test seeds and
  the 30,000-result scalar soak that the old 72 MHz chip failed, and
  stories15M 100/100 bit-exact at 32.3 tok/s. So the untimed multipliers were
  part of the 72 MHz problem, but timed paths fail too: nextpnr's delays for
  this part are optimistic, and of the placements tried above 54 MHz, 6 of 10
  failed somewhere. Every bitstream is qualified on the board, and the build
  targets name the placement seed that passed.
- **Current clocks.** `make bitstream`: 54 MHz (seed 1), where every netlist
  so far had a qualifying placement; the 3B is link-bound and loses nothing
  there. `make bitstream-fast`: 72 MHz, seed 2 - the placement of the current
  netlist that passed `make qualify` (and stories15M 100/100 at 32.3 tok/s).
  Another clock or seed is used only after qualifying it.
- **Placements above 54 MHz, by netlist.** Batch-widened (84.9% of the LUT
  positions): no 72 MHz placement qualified - seeds 1, 3, 4 and 5 failed on
  the board (seed 5 only in the long-context runs, the most sensitive test),
  seed 2 did not place. With the scalar registers in LUT RAM (79.4%,
  docs/ablations/area.md): seed 2 qualified, seed 1 failed one of the
  long-context runs (a wrong K at position 39). With the background read
  engine (`Y`, 79.6%): seed 2 qualified, the first one tried. With tree mode
  (80.5%): seeds 1 and 2 hang in the board tests, while the same netlist
  at 54 MHz passes everything. Over all netlists 15 of 21 placements tried
  above 54 MHz have failed.
- **Untimed LUT-RAM reads.** Like the multipliers, Gowin's LUT RAMs
  (RAM16SDP4) read asynchronously and nextpnr never reports the path through
  them. `hw/syn/dsp_paths.py --ram` found the argmax RAM (`best[]` in
  ctrl.sv) behind 2 LUT levels and 4 carry cells of address logic and in
  front of a 32-bit compare - 6 LUT levels and 36 carry cells around one
  untimed read, which tree mode had lengthened. Its reads (and the draft
  RAM's) are now registered, `make dsp-check` limits every LUT RAM's read
  path, and the netlist got 0.5% smaller. The rebuilt 72 MHz seed 2 then
  passed every board test up to the second long-context run, where it still
  hung - so something else is marginal at 72 MHz too. The SDRAM's read
  capture is the obvious suspect - its 32 flops sit in the fabric wherever
  nextpnr puts them, and no constraint covers the pin-to-flop path - but the
  distances do not explain it: the three placements that qualified at 72 MHz
  have their farthest capture flop 35-73 tiles from its pin, the six that
  failed 18-33 (a capture can miss its window early as well as late, so this
  is not proof either way). A real fix would capture in the I/O cells or at a
  calibrated phase. The 3B is link-bound and runs at 54 MHz; the resident
  models keep the previous netlist's qualified 72 MHz chip. The board tests stop on a
  watchdog, so a chip that stops answering fails `make qualify` instead of
  hanging it.
- Placement, not timing, is the binding limit: nextpnr finds no legal
  placement above ~87-88% of the LUT positions (LUT4 + ALU). A different
  placement seed (`SEED=2`) sometimes helps near the wall
  (docs/ablations/area.md).

## SDRAM

- SDRAM clock = inverted system clock, CAS latency 2.
- Read capture: at 72 MHz rising edge, RD_LAT 3; at 54 MHz the falling edge
  (RD_LAT 3, CAP_NEG 1); rising edge fails at 54 MHz with RD_LAT 2 and 3.
- The simulation model needs RD_LAT 2 where the board needs 3 (the board's
  I/O path adds a cycle).
- Above 72 MHz: write/command-side bit errors (docs/ablations/sdram_clock.md).

## USB link

- The macOS FTDI driver refuses more than 3 Mbaud; talk to the bridge through
  libusb (`tllm/host/usb.py`).
- The bridge's real baud rates are not the requested ones: build the FPGA's
  UART for the *measured* rate (12.905M for "12M") - docs/ablations/link_rates.md.
- At low rates the bridge drops writes larger than its 64-byte buffer unless
  paced; at 8 Mbaud and above, unpaced 64 KB writes are lossless.
- FPGA -> host is lossless only at <= 1 byte per 1000 clocks (54 KB/s).

## Host machine

- Long board runs (a 3B weight pass is ~9 minutes) stall when the Mac
  idle-sleeps: run them under `caffeinate -is` (the host writes stop, the
  chip simply waits for words).
- Python 3.13+ ignores `.pth` files carrying macOS's hidden flag, which can
  break `pip install -e .`; the Makefile sets `PYTHONPATH` so it does not
  matter there (README, setup).
