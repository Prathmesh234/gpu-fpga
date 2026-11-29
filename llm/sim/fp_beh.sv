`timescale 1ns/1ps
// Behavioural fp32 units for simulation (NOT synthesizable): IEEE binary32,
// round-to-nearest-even, flush-to-zero on inputs and on results whose
// rounded exponent is below the normal range (sign kept).
// Products of two fp32 and int32 conversions are exact in double; sums are
// exact in double when the exponents differ by <= 28, otherwise the larger
// operand is the correctly rounded result.
// Latencies match `FP_*_LAT so they drop into mxu_post / dma.
`ifndef FP_ITOF_LAT
`define FP_ITOF_LAT 2
`endif
`ifndef FP_MUL_LAT
`define FP_MUL_LAT 3
`endif
`ifndef FP_ADD_LAT
`define FP_ADD_LAT 3
`endif

package fpb;
    function automatic [31:0] d2f(input real r);
        reg [63:0] b; reg s; reg [10:0] e; reg [51:0] m;
        integer e32; reg [24:0] mr; reg guard, sticky;
        begin
            b = $realtobits(r); s = b[63]; e = b[62:52]; m = b[51:0];
            if (e == 0) d2f = {s, 31'd0};
            else begin
                e32 = e - 1023 + 127;
                mr = {2'b01, m[51:29]};
                guard = m[28]; sticky = |m[27:0];
                if (guard && (sticky || mr[0])) mr = mr + 1;
                if (mr[24]) begin mr = mr >> 1; e32 = e32 + 1; end
                if (e32 <= 0) d2f = {s, 31'd0};
                else if (e32 >= 255) d2f = {s, 8'hFF, 23'd0};
                else d2f = {s, e32[7:0], mr[22:0]};
            end
        end
    endfunction
    function automatic real f2d(input [31:0] f);
        reg [10:0] e;
        begin
            if (f[30:23] == 0) f2d = f[31] ? -0.0 : 0.0;
            else begin
                e = {3'b0, f[30:23]} + 11'd896;
                f2d = $bitstoreal({f[31], e, f[22:0], 29'd0});
            end
        end
    endfunction
    function automatic [31:0] fmul(input [31:0] a, input [31:0] b);
        fmul = d2f(f2d(a) * f2d(b));
    endfunction
    function automatic [31:0] fadd(input [31:0] a, input [31:0] b);
        integer ea, eb;
        begin
            ea = a[30:23]; eb = b[30:23];
            if (ea == 0) fadd = (eb == 0) ? ((a[31] & b[31]) ? 32'h80000000 : 32'h0) : b;
            else if (eb == 0) fadd = a;
            else if (ea - eb > 28) fadd = a;
            else if (eb - ea > 28) fadd = b;
            else fadd = d2f(f2d(a) + f2d(b));
        end
    endfunction
    function automatic [31:0] itof(input [31:0] i);
        itof = d2f($itor($signed(i)));
    endfunction
endpackage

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
