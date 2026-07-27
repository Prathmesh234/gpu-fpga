# Current state

Phase 3 is complete. The Tang Nano 20K exposes 4096×16-bit synchronous SRAM
through UART DMA `WRITE`, `READ`, and `START` commands. Simulation covers SRAM
timing, protocol byte order, resynchronization, and the integrated UART path.

Last hardware result: 10/10 random 4,096-byte round trips passed at 115200 baud.

Next action: Phase 4 — freeze the 16-bit ISA in `ISA.md`, then implement and test
the two-pass Python assembler.
