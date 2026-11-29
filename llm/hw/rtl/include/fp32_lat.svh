// Latencies (cycles from operands to result) of the pipelined fp32 units in
// hw/rtl/vpu/fp32_units.sv: fp32_add(_p), fp32_mul(_p), fp32_itof(_p). One
// operation per cycle, no handshake. Keep in sync with fp32_units.sv (the
// _p wrappers check these values in simulation).
`ifndef FP32_LAT_SVH
`define FP32_LAT_SVH
`define FP_ADD_LAT 7
`define FP_MUL_LAT 5
`define FP_ITOF_LAT 5
`endif
