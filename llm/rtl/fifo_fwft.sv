`default_nettype none
`timescale 1ns/1ps

// First-word-fall-through FIFO with full throughput (1 word/cycle in and out)
// on a simple-dual-port BSRAM: the RAM's registered read feeds a 2-entry
// output queue, and a read is issued whenever the queue will have room.
// `count` = total words held (RAM + queue + in-flight read).
module fifo_fwft #(
    parameter integer W  = 32,
    parameter integer AW = 9                // RAM depth 2^AW (+2 in the queue)
) (
    input  wire         clk,
    input  wire         rst,
    input  wire [W-1:0] wdata,
    input  wire         wvalid,
    output wire         wready,
    output wire [W-1:0] rdata,
    output wire         rvalid,
    input  wire         rready,
    output wire [AW+1:0] count
);
    reg [W-1:0] mem [0:(1<<AW)-1];
    reg [AW:0]  wp, rp;
    wire [AW:0] used = wp - rp;
    assign wready = used != (1 << AW);
    wire        nonempty = (wp != rp);

    reg [W-1:0] ram_q, h0, h1;
    reg         v0, v1, inflight;
    wire        pop   = v0 && rready;
    wire [1:0]  occ   = {1'b0, v0} + {1'b0, v1};
    wire [1:0]  after = occ - {1'b0, pop} + {1'b0, inflight};
    wire        issue = nonempty && (after < 2);

    assign rdata  = h0;
    assign rvalid = v0;
    assign count  = {1'b0, used} + occ + inflight;

    always @(posedge clk) begin
        if (wvalid && wready) mem[wp[AW-1:0]] <= wdata;
        ram_q <= mem[rp[AW-1:0]];
    end

    always @(posedge clk) begin
        if (rst) begin
            wp <= 0; rp <= 0; v0 <= 0; v1 <= 0; inflight <= 0;
        end else begin
            if (wvalid && wready) wp <= wp + 1'b1;
            if (issue) rp <= rp + 1'b1;
            inflight <= issue;
            case ({pop, inflight})
                2'b01: if (!v0) begin h0 <= ram_q; v0 <= 1'b1; end
                       else begin h1 <= ram_q; v1 <= 1'b1; end
                2'b10: begin h0 <= h1; v0 <= v1; v1 <= 1'b0; end
                2'b11: if (v1) begin h0 <= h1; h1 <= ram_q; end
                       else h0 <= ram_q;
                default: ;
            endcase
        end
    end
endmodule
