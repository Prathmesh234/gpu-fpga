`timescale 1ns/1ps
// Unit testbench for hw/rtl/vpu/fp32_units.sv (driven by llm/hw/sim/test_fp32.py).
// Reads N vectors {x, y} (one 64-bit hex word per line, +VEC=<file>), feeds
// one vector per cycle to every unit and writes, per vector, 7 little-endian
// 32-bit words to +OUT=<file>:
//   fadd(x,y) fmul(x,y) itof(x) ftoi8(x) exp(x) recip(x) rsqrt(x)
`ifndef NMAX
`define NMAX (1 << 21)
`endif
module tb_fp32;
    reg clk = 1'b0;
    always #5 clk = ~clk;

    reg [63:0] vec [0:`NMAX-1];
    reg [31:0] o_add [0:`NMAX-1], o_mul [0:`NMAX-1], o_itof [0:`NMAX-1], o_q8 [0:`NMAX-1];
    reg [31:0] o_exp [0:`NMAX-1], o_rcp [0:`NMAX-1], o_rsq [0:`NMAX-1];
    reg [31:0] x = 32'd0, y = 32'd0;

    wire [31:0] z_add, z_mul, z_itof, z_exp, z_rcp, z_rsq;
    wire [7:0]  q8;
    wire [33:0] rp;
    wire [7:0]  re;
    wire        rs, rn;
    fp32_add_p  u_add  (.clk(clk), .a(x), .b(y), .y(z_add));
    fp32_mul_p  u_mul  (.clk(clk), .a(x), .b(y), .y(z_mul));
    fp32_itof_p u_itof (.clk(clk), .a(x), .y(z_itof));
    fp32_ftoi8  u_q8   (.v(x), .q(q8));
    fp32_mul    u_mexp (.clk(clk), .x(x), .y(32'd0), .lmode(1'b1), .z(),
                        .raw_p(rp), .raw_e(re), .raw_s(rs), .raw_nan(rn));
    fp32_sfu    u_exp  (.clk(clk), .p34(rp), .pe(re), .ps(rs), .pnan(rn), .go_exp(1'b1),
                        .w(32'd0), .fn_rsq(1'b0), .z(z_exp));
    fp32_sfu    u_rcp  (.clk(clk), .p34(34'd0), .pe(8'd0), .ps(1'b0), .pnan(1'b0), .go_exp(1'b0),
                        .w(x), .fn_rsq(1'b0), .z(z_rcp));
    fp32_sfu    u_rsq  (.clk(clk), .p34(34'd0), .pe(8'd0), .ps(1'b0), .pnan(1'b0), .go_exp(1'b0),
                        .w(x), .fn_rsq(1'b1), .z(z_rsq));

    localparam integer L_ADD = 7, L_MUL = 5, L_ITOF = 5, L_EXP = 9, L_SFU = 5, DRAIN = 12;
    integer n, fd, i;
    integer pc = 0;                                    // next vector to present
    integer cur = -1;                                  // vector presented in this cycle
    reg [1023:0] vfile, ofile;

    always @(posedge clk) begin
        {x, y} <= (pc < n) ? vec[pc] : 64'd0;
        cur <= pc;
        pc  <= pc + 1;
    end
    // a unit of latency L shows the result for vector cur - L in this cycle
    always @(negedge clk) begin
        if (cur - L_ADD  >= 0 && cur - L_ADD  < n) o_add [cur - L_ADD]  = z_add;
        if (cur - L_MUL  >= 0 && cur - L_MUL  < n) o_mul [cur - L_MUL]  = z_mul;
        if (cur - L_ITOF >= 0 && cur - L_ITOF < n) o_itof[cur - L_ITOF] = z_itof;
        if (cur          >= 0 && cur          < n) o_q8  [cur]          = {24'd0, q8};
        if (cur - L_EXP  >= 0 && cur - L_EXP  < n) o_exp [cur - L_EXP]  = z_exp;
        if (cur - L_SFU  >= 0 && cur - L_SFU  < n) o_rcp [cur - L_SFU]  = z_rcp;
        if (cur - L_SFU  >= 0 && cur - L_SFU  < n) o_rsq [cur - L_SFU]  = z_rsq;
    end

    initial begin
        if (!$value$plusargs("N=%d", n)) n = 0;
        if (!$value$plusargs("VEC=%s", vfile)) vfile = "fp32_vec.hex";
        if (!$value$plusargs("OUT=%s", ofile)) ofile = "fp32_out.bin";
        $readmemh(vfile, vec, 0, n - 1);
        wait (cur >= n + DRAIN);
        fd = $fopen(ofile, "wb");
        for (i = 0; i < n; i = i + 1)
            $fwrite(fd, "%u%u%u%u%u%u%u", o_add[i], o_mul[i], o_itof[i], o_q8[i], o_exp[i], o_rcp[i], o_rsq[i]);
        $fclose(fd);
        $display("tb_fp32: %0d vectors done", n);
        $finish;
    end
endmodule
