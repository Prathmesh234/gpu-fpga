`default_nettype none
`timescale 1ns/1ps
`include "fp32_lat.svh"

// MXU post stage: y = fmul(fmul(itof(acc), row_scale), x_scale), fully
// pipelined (one result per cycle). The same pipeline serves the DMA's DEQ
// (int -> fp32 x scale, with x_scale = 1.0, which is exact): `in_tag` travels
// with each item so the result goes back to whoever sent it.
// (No accumulate: residual adds are VPU ADDs, which saves an fp32 adder.)
// RAW = 1 (testing only): y = acc, no fp.
module mxu_post #(
    parameter integer RAW = 0
) (
    input  wire        clk,
    input  wire        rst,
    input  wire        in_v,
    input  wire [31:0] in_acc,
    input  wire [31:0] in_rs,
    input  wire [31:0] in_xs,
    input  wire [15:0] in_row,
    input  wire        in_tag,
    output wire        out_v,
    output wire [31:0] out_y,
    output wire [15:0] out_row,
    output wire        out_tag
);
generate if (RAW) begin : g_raw
    reg v, tg; reg [31:0] y; reg [15:0] r;
    always @(posedge clk) begin
        v <= in_v && !rst; y <= in_acc; r <= in_row; tg <= in_tag;
    end
    assign out_v = v; assign out_y = y; assign out_row = r; assign out_tag = tg;
end else begin : g_fp
    localparam integer LI = `FP_ITOF_LAT, LM = `FP_MUL_LAT;
    localparam integer LT = LI + LM + LM;
    wire [31:0] f0, f1, f2;
    fp32_itof_p u_itof (.clk(clk), .a(in_acc), .y(f0));
    reg [31:0] rs_d [0:LI-1];
    reg [31:0] xs_d [0:LI+LM-1];
    reg [15:0] row_d [0:LT-1];
    reg        v_d   [0:LT-1];
    reg        tg_d  [0:LT-1];
    integer i;
    always @(posedge clk) begin
        rs_d[0] <= in_rs; for (i = 1; i < LI; i = i + 1) rs_d[i] <= rs_d[i-1];
        xs_d[0] <= in_xs; for (i = 1; i < LI+LM; i = i + 1) xs_d[i] <= xs_d[i-1];
        row_d[0] <= in_row; v_d[0] <= in_v && !rst; tg_d[0] <= in_tag;
        for (i = 1; i < LT; i = i + 1) begin
            row_d[i] <= row_d[i-1]; v_d[i] <= v_d[i-1] && !rst; tg_d[i] <= tg_d[i-1];
        end
    end
    fp32_mul_p u_m1 (.clk(clk), .a(f0), .b(rs_d[LI-1]), .y(f1));
    fp32_mul_p u_m2 (.clk(clk), .a(f1), .b(xs_d[LI+LM-1]), .y(f2));
    assign out_v   = v_d[LT-1];
    assign out_y   = f2;
    assign out_row = row_d[LT-1];
    assign out_tag = tg_d[LT-1];
end endgenerate
endmodule
