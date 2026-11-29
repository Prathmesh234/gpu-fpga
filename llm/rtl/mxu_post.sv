`default_nettype none
`timescale 1ns/1ps
`ifndef FP_ITOF_LAT
`define FP_ITOF_LAT 2
`endif
`ifndef FP_MUL_LAT
`define FP_MUL_LAT 3
`endif
`ifndef FP_ADD_LAT
`define FP_ADD_LAT 3
`endif

// MXU post stage: y = fmul(fmul(itof(acc), row_scale), x_scale), and in
// accumulate mode y = fadd(scratch[out + row], y). Fully pipelined (one row
// per cycle). RAW = 1 (testing only): y = acc, no fp.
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
    input  wire        accum,
    input  wire [12:0] out_base,
    output wire        sp_re,
    output wire [12:0] sp_raddr,
    input  wire [31:0] sp_rdata,
    output wire        out_v,
    output wire [31:0] out_y,
    output wire [15:0] out_row
);
generate if (RAW) begin : g_raw
    reg v; reg [31:0] y; reg [15:0] r;
    always @(posedge clk) begin
        v <= in_v && !rst; y <= in_acc; r <= in_row;
    end
    assign out_v = v; assign out_y = y; assign out_row = r;
    assign sp_re = 1'b0; assign sp_raddr = 13'd0;
end else begin : g_fp
    // itof -> fmul(row scale) -> fmul(x scale) [-> fadd(old)]
    localparam integer LI = `FP_ITOF_LAT, LM = `FP_MUL_LAT, LA = `FP_ADD_LAT;
    wire [31:0] f0, f1, f2, f3;
    fp32_itof_p u_itof (.clk(clk), .a(in_acc), .y(f0));
    // delay the scales / row / valid to line up with each unit's output
    reg [31:0] rs_d [0:LI-1];
    reg [31:0] xs_d [0:LI+LM-1];
    reg [15:0] row_d [0:LI+LM+LM+LA];
    reg        v_d   [0:LI+LM+LM+LA];
    integer i;
    always @(posedge clk) begin
        rs_d[0] <= in_rs; for (i = 1; i < LI; i = i + 1) rs_d[i] <= rs_d[i-1];
        xs_d[0] <= in_xs; for (i = 1; i < LI+LM; i = i + 1) xs_d[i] <= xs_d[i-1];
        row_d[0] <= in_row; v_d[0] <= in_v && !rst;
        for (i = 1; i <= LI+LM+LM+LA; i = i + 1) begin
            row_d[i] <= row_d[i-1]; v_d[i] <= v_d[i-1] && !rst;
        end
    end
    fp32_mul_p u_m1 (.clk(clk), .a(f0), .b(rs_d[LI-1]), .y(f1));
    fp32_mul_p u_m2 (.clk(clk), .a(f1), .b(xs_d[LI+LM-1]), .y(f2));
    // accumulate: read scratch[out + row] one cycle before f2 is ready
    localparam integer T2 = LI + LM + LM;          // f2 valid with row_d[T2-1]
    assign sp_re    = accum && v_d[T2-2];
    assign sp_raddr = out_base + row_d[T2-2][12:0];
    fp32_add_p u_add (.clk(clk), .a(f2), .b(accum ? sp_rdata : 32'd0), .y(f3));
    reg acc_mode_d;
    always @(posedge clk) acc_mode_d <= accum;
    // without accumulate the adder adds +0, which is exact except -0 -> +0;
    // so bypass it entirely when not accumulating
    reg [31:0] f2_d [0:LA-1];
    always @(posedge clk) begin
        f2_d[0] <= f2; for (i = 1; i < LA; i = i + 1) f2_d[i] <= f2_d[i-1];
    end
    assign out_v   = v_d[T2+LA-1];
    assign out_y   = accum ? f3 : f2_d[LA-1];
    assign out_row = row_d[T2+LA-1];
end endgenerate
endmodule
