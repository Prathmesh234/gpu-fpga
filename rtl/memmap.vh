`ifndef MEMMAP_VH
`define MEMMAP_VH

`define MEM_PROGRAM_BASE       12'h000
`define MEM_PROGRAM_END        12'h0FF
`define MEM_INPUT_BASE         12'h100
`define MEM_INPUT_END          12'h1FF
`define MEM_WEIGHTS_BASE       12'h200
`define MEM_WEIGHTS_END        12'h8FF
`define MEM_RESULTS_BASE       12'h900
`define MEM_RESULTS_END        12'h9FF
`define MEM_SPILL_BASE         12'hF00
`define MEM_SPILL_END          12'hF7F
`define MEM_DEBUG_BASE         12'hF80
`define MEM_DEBUG_END          12'hFEF
`define MEM_CYCLE_LOW          12'hFF0
`define MEM_CYCLE_HIGH         12'hFF1
`define MEM_STATUS             12'hFFF

`endif
