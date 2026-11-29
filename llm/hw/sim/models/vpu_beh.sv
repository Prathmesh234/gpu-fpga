`timescale 1ns/1ps
// Behavioural VPU for system simulation (NOT synthesizable). Same port
// interface as the RTL vpu; special functions are computed in double and
// rounded to fp32 (RNE + FTZ), exactly like tllm/iss/vpu_fast.py, so the system
// testbench can check the controller/DMA/MXU plumbing bit-exactly before the
// RTL VPU exists.
module vpu #(parameter integer AW = 13) (
    input  wire clk, input wire rst,
    input  wire        start,
    input  wire [5:0]  op,
    input  wire [AW-1:0] dst, a, b,
    input  wire [13:0] n,
    input  wire [1:0]  ds, as_, bs,
    input  wire        bswap,
    input  wire [31:0] s, t,
    output reg         busy,
    output reg         done,
    output reg  [31:0] r,
    output reg  [AW-1:0] sp_raddr, output reg sp_re, input wire [31:0] sp_rdata,
    output reg  sp_we, output reg [AW-1:0] sp_waddr, output reg [31:0] sp_wdata,
    output reg  xb_we, output reg [13:0] xb_waddr, output reg [7:0] xb_wdata
);
    initial begin busy = 0; done = 0; sp_re = 0; sp_we = 0; xb_we = 0; sp_raddr = 0; sp_waddr = 0; end

    task automatic rd(input [AW-1:0] addr, output [31:0] data);
        begin
            sp_raddr <= addr; sp_re <= 1'b1;
            @(posedge clk); #1;
            data = sp_rdata; sp_re <= 1'b0;
        end
    endtask
    task automatic wr(input [AW-1:0] addr, input [31:0] data);
        begin
            sp_we <= 1'b1; sp_waddr <= addr; sp_wdata <= data;
            @(posedge clk); #1;
            sp_we <= 1'b0;
        end
    endtask
    function automatic [31:0] fmax(input [31:0] x, input [31:0] y);
        fmax = (fpb::f2d(y) > fpb::f2d(x)) ? y : x;
    endfunction
    function automatic [7:0] q8(input [31:0] v);
        real f, fl; integer k;
        begin
            f = fpb::f2d(v);
            fl = $floor(f);
            if (f - fl > 0.5) k = $rtoi(fl) + 1;
            else if (f - fl < 0.5) k = $rtoi(fl);
            else k = ($rtoi(fl) % 2 == 0) ? $rtoi(fl) : $rtoi(fl) + 1;
            if (f > 127.0) k = 127; if (f < -127.0) k = -127;
            if (k > 127) k = 127; if (k < -127) k = -127;
            q8 = k[7:0];
        end
    endfunction

    reg [5:0] c_op; reg [AW-1:0] c_dst, c_a, c_b; reg [13:0] c_n; reg [1:0] c_ds, c_as, c_bs;
    reg c_bswap; reg [31:0] c_s, c_t;
    integer i;
    reg [31:0] A, B, Y, acc, x;
    real xd;
    always @(posedge clk) if (start && !busy) begin
        c_op = op; c_dst = dst; c_a = a; c_b = b; c_n = n; c_ds = ds; c_as = as_; c_bs = bs;
        c_bswap = bswap; c_s = s; c_t = t;
        busy <= 1'b1;
        #1;
        acc = 32'd0;
        if (c_op == 6'd18 || c_op == 6'd19) begin
            // MAX / ABSMAX start from the first element
            rd(c_a, A); acc = (c_op == 6'd19) ? (A & 32'h7FFFFFFF) : A;
        end
        if (c_op < 6'd32) begin
            for (i = 0; i < c_n; i = i + 1) begin
                rd(c_a + i * c_as, A);
                if (c_op <= 6'd2 || c_op == 6'd6 || c_op == 6'd7)
                    rd(c_b + ((i * c_bs) ^ (c_bswap ? 1 : 0)), B);
                case (c_op)
                    6'd0: wr(c_dst + i * c_ds, fpb::fadd(A, B));
                    6'd1: wr(c_dst + i * c_ds, fpb::fadd(A, B ^ 32'h80000000));
                    6'd2: wr(c_dst + i * c_ds, fpb::fmul(A, B));
                    6'd3: wr(c_dst + i * c_ds, fpb::fmul(A, c_s));
                    6'd4: wr(c_dst + i * c_ds, fpb::fadd(A, c_s));
                    6'd5: begin
                        x = fpb::fadd(A, c_s ^ 32'h80000000);
                        wr(c_dst + i * c_ds, fpb::d2f($exp(fpb::f2d(x))));
                    end
                    6'd6: begin
                        xd = fpb::f2d(A);
                        Y = fpb::d2f(xd / (1.0 + $exp(-xd)));
                        wr(c_dst + i * c_ds, fpb::fmul(Y, B));
                    end
                    6'd7: wr(c_dst + i * c_ds, fpb::fadd(fpb::fmul(A, c_s), B));
                    6'd16: acc = fpb::fadd(acc, A);
                    6'd17: acc = fpb::fadd(acc, fpb::fmul(A, A));
                    6'd18: acc = fmax(acc, A);
                    6'd19: acc = fmax(acc, A & 32'h7FFFFFFF);
                    6'd24: begin
                        xb_we <= 1'b1; xb_waddr <= c_dst + i; xb_wdata <= q8(fpb::fmul(A, c_s));
                        @(posedge clk); #1; xb_we <= 1'b0;
                    end
                    default: ;
                endcase
            end
            r <= acc;
        end else begin
            case (c_op)
                6'd32: r <= fpb::d2f(1.0 / $sqrt(fpb::f2d(c_s)));
                6'd33: r <= fpb::d2f(1.0 / fpb::f2d(c_s));
                6'd34: r <= fpb::fmul(c_s, c_t);
                6'd35: r <= fpb::fadd(c_s, c_t);
                default: r <= 32'd0;
            endcase
        end
        @(posedge clk); #1;
        done <= 1'b1; busy <= 1'b0;
        @(posedge clk); #1;
        done <= 1'b0;
    end
endmodule
