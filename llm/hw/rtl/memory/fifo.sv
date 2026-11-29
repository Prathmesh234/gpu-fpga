`default_nettype none
`timescale 1ns/1ps

// Synchronous FIFO, first-word-fall-through, one write + one read port so it
// maps onto a simple-dual-port BSRAM (SDPB). Depth must be a power of two.
module sfifo #(
    parameter integer W = 8,
    parameter integer AW = 10            // depth = 2^AW
) (
    input  wire         clk,
    input  wire         rst,
    input  wire [W-1:0] wdata,
    input  wire         wvalid,
    output wire         wready,
    output wire [W-1:0] rdata,
    output wire         rvalid,
    input  wire         rready,
    output wire [AW:0]  count
);
    reg [W-1:0] mem [0:(1<<AW)-1];
    reg [AW:0]  wp, rp;               // extra bit distinguishes full/empty
    wire full  = (wp[AW] != rp[AW]) && (wp[AW-1:0] == rp[AW-1:0]);
    assign wready = !full;
    assign count  = wp - rp;

    // BSRAM read is registered: keep a 1-entry output register (FWFT).
    reg [W-1:0] q;
    reg         q_valid;
    reg [W-1:0] ram_q;
    reg         ram_q_pending;        // a read was issued last cycle
    wire mem_has = (wp != rp);
    // issue a RAM read when the output slot will be free next cycle
    wire take_out = q_valid && rready;
    wire can_issue = mem_has && (!q_valid || take_out) && !ram_q_pending;
    // A pending read lands in q next cycle; only issue when q will be free.

    always @(posedge clk) begin
        if (wvalid && !full) mem[wp[AW-1:0]] <= wdata;
        ram_q <= mem[rp[AW-1:0]];
    end

    always @(posedge clk) begin
        if (rst) begin
            wp <= 0; rp <= 0; q_valid <= 1'b0; ram_q_pending <= 1'b0;
        end else begin
            if (wvalid && !full) wp <= wp + 1'b1;
            if (take_out) q_valid <= 1'b0;
            if (ram_q_pending) begin
                q <= ram_q; q_valid <= 1'b1; ram_q_pending <= 1'b0;
            end else if (can_issue) begin
                rp <= rp + 1'b1; ram_q_pending <= 1'b1;
            end
        end
    end
    assign rdata  = q;
    assign rvalid = q_valid;
endmodule
