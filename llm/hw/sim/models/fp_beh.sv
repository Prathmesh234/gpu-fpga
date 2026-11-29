`timescale 1ns/1ps
// Behavioural fp32 units for simulation (NOT synthesizable): IEEE binary32,
// round-to-nearest-even, flush-to-zero on inputs and on results whose
// rounded exponent is below the normal range (sign kept).
// Products of two fp32 and int32 conversions are exact in double; sums are
// exact in double when the exponents differ by <= 28, otherwise the larger
// operand is the correctly rounded result.
// Latencies match `FP_*_LAT so they drop into mxu_post / dma.
`include "fp32_lat.svh"
// package fpb lives in hw/sim/models/fpb_pkg.sv (compile it first)



module fp32_itof_p (input wire clk, input wire [31:0] a, output wire [31:0] y);
    reg [31:0] p [0:`FP_ITOF_LAT-1]; integer k;
    always @(posedge clk) begin
        p[0] <= fpb::itof(a);
        for (k = 1; k < `FP_ITOF_LAT; k = k + 1) p[k] <= p[k-1];
    end
    assign y = p[`FP_ITOF_LAT-1];
endmodule

module fp32_mul_p (input wire clk, input wire [31:0] a, input wire [31:0] b, output wire [31:0] y);
    reg [31:0] p [0:`FP_MUL_LAT-1]; integer k;
    always @(posedge clk) begin
        p[0] <= fpb::fmul(a, b);
        for (k = 1; k < `FP_MUL_LAT; k = k + 1) p[k] <= p[k-1];
    end
    assign y = p[`FP_MUL_LAT-1];
endmodule

module fp32_add_p (input wire clk, input wire [31:0] a, input wire [31:0] b, output wire [31:0] y);
    reg [31:0] p [0:`FP_ADD_LAT-1]; integer k;
    always @(posedge clk) begin
        p[0] <= fpb::fadd(a, b);
        for (k = 1; k < `FP_ADD_LAT; k = k + 1) p[k] <= p[k-1];
    end
    assign y = p[`FP_ADD_LAT-1];
endmodule
