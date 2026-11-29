`timescale 1ns/1ps
// Behavioural SDR SDRAM, 2M x 32 (4 banks x 2048 rows x 256 cols), enough of
// the spec to check sdram_stream: MRS (CL, burst length), ACT/PRE per bank,
// READ/WRITE bursts that wrap in the page (full page) or stop at BL, burst
// termination by BST / PRE / a new READ or WRITE, DQM write masking,
// output data valid T_AC after the clock edge. Also flags protocol errors.
module sdram_model #(
    parameter real T_AC = 5.4,
    parameter integer ABITS = 21          // words modelled (2^ABITS)
) (
    input  wire        clk,
    input  wire        cke,
    input  wire        cs_n, ras_n, cas_n, we_n,
    input  wire [1:0]  ba,
    input  wire [10:0] a,
    input  wire [3:0]  dqm,
    inout  wire [31:0] dq
);
    reg [31:0] mem [0:(1<<ABITS)-1];
    reg [10:0] row [0:3];
    reg        open [0:3];
    integer    cl = 2, bl = 256;
    integer    errors = 0;

    // read pipeline: data for each future cycle
    reg [31:0] q;
    reg        q_oe = 0;
    assign dq = q_oe ? q : 32'bz;

    // burst state
    reg        rd_act = 0, wr_act = 0;
    reg [1:0]  bb;
    reg [7:0]  bcol;
    integer    bleft;
    // CL pipeline (index 0 = this edge)
    reg [31:0] pd [0:7];
    reg        pv [0:7];
    integer i;
    initial for (i = 0; i < 8; i = i + 1) pv[i] = 0;
    // power-up contents are garbage on the board; testbenches call zero()
    // before loading an image so that masked lanes (x * 0) don't become X
    task zero; integer zi; begin for (zi = 0; zi < (1 << ABITS); zi = zi + 1) mem[zi] = 32'd0; end endtask

    wire [3:0] c = {cs_n, ras_n, cas_n, we_n};
    function [20:0] waddr(input [1:0] b, input [10:0] r, input [7:0] col);
        waddr = {r, b, col};
    endfunction

    always @(posedge clk) if (cke) begin
        // shift the read pipeline
        for (i = 0; i < 7; i = i + 1) begin pd[i] = pd[i+1]; pv[i] = pv[i+1]; end
        pv[7] = 0;
        // write burst continues (data sampled this edge)
        if (wr_act && c != 4'b0110 && c != 4'b0010 && !(c == 4'b0100) && !(c == 4'b0101)) begin
            if (!dqm[0]) mem[waddr(bb, row[bb], bcol)][7:0]   = dq[7:0];
            if (!dqm[1]) mem[waddr(bb, row[bb], bcol)][15:8]  = dq[15:8];
            if (!dqm[2]) mem[waddr(bb, row[bb], bcol)][23:16] = dq[23:16];
            if (!dqm[3]) mem[waddr(bb, row[bb], bcol)][31:24] = dq[31:24];
            bcol = bcol + 1; bleft = bleft - 1;
            if (bleft == 0) wr_act = 0;
        end else if (wr_act) wr_act = 0;            // terminated by BST/PRE/new cmd
        // read burst continues: schedule the next beat CL edges out
        if (rd_act && (c == 4'b0110 || c == 4'b0010 || c == 4'b0101 || c == 4'b0100)) rd_act = 0;
        if (rd_act) begin
            pd[cl-1] = mem[waddr(bb, row[bb], bcol)]; pv[cl-1] = 1;
            bcol = bcol + 1; bleft = bleft - 1;
            if (bleft == 0) rd_act = 0;
        end
        case (c)
            4'b0000: begin                          // MRS
                cl = a[6:4];
                bl = (a[2:0] == 3'b111) ? 256 : (1 << a[2:0]);
                for (i = 0; i < 4; i = i + 1) if (open[i]) begin
                    $display("SDRAM ERR: MRS with bank %0d open", i); errors = errors + 1;
                end
            end
            4'b0011: begin                          // ACT
                if (open[ba]) begin $display("SDRAM ERR: ACT to open bank %0d", ba); errors = errors + 1; end
                open[ba] = 1; row[ba] = a;
            end
            4'b0010: begin                          // PRE
                if (a[10]) for (i = 0; i < 4; i = i + 1) open[i] = 0;
                else open[ba] = 0;
            end
            4'b0001: begin                          // REF
                for (i = 0; i < 4; i = i + 1) if (open[i]) begin
                    $display("SDRAM ERR: REF with bank %0d open", i); errors = errors + 1;
                end
            end
            4'b0101: begin                          // READ
                if (!open[ba]) begin $display("SDRAM ERR: READ closed bank %0d", ba); errors = errors + 1; end
                bb = ba; bcol = a[7:0]; bleft = bl; rd_act = 1;
                pd[cl-1] = mem[waddr(bb, row[bb], bcol)]; pv[cl-1] = 1;
                bcol = bcol + 1; bleft = bleft - 1;
                if (bleft == 0) rd_act = 0;
            end
            4'b0100: begin                          // WRITE (first beat now)
                if (!open[ba]) begin $display("SDRAM ERR: WRITE closed bank %0d", ba); errors = errors + 1; end
                bb = ba; bcol = a[7:0]; bleft = bl;
                if (!dqm[0]) mem[waddr(bb, row[bb], bcol)][7:0]   = dq[7:0];
                if (!dqm[1]) mem[waddr(bb, row[bb], bcol)][15:8]  = dq[15:8];
                if (!dqm[2]) mem[waddr(bb, row[bb], bcol)][23:16] = dq[23:16];
                if (!dqm[3]) mem[waddr(bb, row[bb], bcol)][31:24] = dq[31:24];
                bcol = bcol + 1; bleft = bleft - 1;
                wr_act = (bleft != 0);
            end
            default: ;
        endcase
        // drive this edge's output beat after tAC; data held until next tAC
        if (pv[0]) begin
            q <= #(T_AC) pd[0]; q_oe <= #(T_AC) 1'b1;
        end else begin
            q_oe <= #(T_AC) 1'b0;
        end
    end
endmodule
