`default_nettype none
`timescale 1ns/1ps

// Base-3 ternary unpacker for the host weight stream.
// Wire format: each byte holds 5 trits, value = d0 + 3 d1 + 9 d2 + 27 d3 + 81 d4
// (digits 0 -> 0, 1 -> +1, 2 -> -1), 1.6 bits per weight. 16 bytes = 80 trits
// = 5 T2 words (16 two-bit codes each: 00 = 0, 01 = +1, 11 = -1), trits in
// stream order, word w lane k = trit 16w + k.
// One byte per cycle in; words come out as they complete (5 per 16 bytes).
module tern_unpack (
    input  wire        clk,
    input  wire        rst,
    input  wire [7:0]  in_byte,
    input  wire        in_valid,
    output reg  [31:0] out_word,
    output reg         out_valid
);
    // byte -> 5 two-bit codes (10 bits), computed by a 243-entry table
    function automatic [9:0] dec(input [7:0] v);
        integer k; reg [7:0] x; reg [1:0] d; reg [9:0] r;
        begin
            x = v; r = 10'd0;
            for (k = 0; k < 5; k = k + 1) begin
                d = x % 3; x = x / 3;
                r[2*k +: 2] = (d == 2'd1) ? 2'b01 : (d == 2'd2) ? 2'b11 : 2'b00;
            end
            dec = r;
        end
    endfunction
    reg [9:0] rom [0:255];
    integer j;
    initial for (j = 0; j < 256; j = j + 1) rom[j] = dec(j[7:0]);

    // accumulate codes: 10 bits per byte into a 42-bit shift buffer
    reg [41:0] buf_;
    reg [5:0]  nbits;
    always @(posedge clk) begin
        out_valid <= 1'b0;
        if (rst) begin
            nbits <= 6'd0; buf_ <= 42'd0;
        end else if (in_valid) begin
            // append 10 new bits above the nbits already held
            if (nbits + 6'd10 >= 6'd32) begin
                out_word  <= (({32'd0, rom[in_byte]} << nbits) | buf_[31:0]);
                out_valid <= 1'b1;
                buf_      <= {32'd0, rom[in_byte]} >> (6'd32 - nbits);
                nbits     <= nbits + 6'd10 - 6'd32;
            end else begin
                buf_  <= buf_ | ({32'd0, rom[in_byte]} << nbits);
                nbits <= nbits + 6'd10;
            end
        end
    end
endmodule
