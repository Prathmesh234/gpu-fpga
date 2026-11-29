// Unit test of the base-3 ternary unpacker (hw/rtl/compute/tern_unpack.sv):
// NB bytes from hw/sim/vectors/gen_tern_test.py, with valid gaps, must unpack
// to exactly the expected 2-bit ternary words (16 bytes -> 5 words). Run: make sim-tern.
`timescale 1ns/1ps
module tb;
  reg clk = 0; always #5 clk = ~clk;
  reg rst = 1; reg [7:0] b; reg v = 0; wire [31:0] w; wire wv;
  tern_unpack u (.clk(clk), .rst(rst), .in_byte(b), .in_valid(v), .out_word(w), .out_valid(wv));
  reg [7:0] bytes [0:4095]; reg [31:0] exp_ [0:4095];
  integer i, nw = 0, err = 0;
  always @(posedge clk) if (wv) begin if (w !== exp_[nw]) begin err = err + 1; if (err < 5) $display("w%0d got %h exp %h", nw, w, exp_[nw]); end nw = nw + 1; end
  initial begin
    $readmemh("build/tern_t/bytes.hex", bytes); $readmemh("build/tern_t/words.hex", exp_);
    #20 rst = 0;
    for (i = 0; i < `NB; i = i + 1) begin @(negedge clk); b = bytes[i]; v = 1; if (i % 7 == 3) begin @(negedge clk); v = 0; @(negedge clk); end end
    @(negedge clk); v = 0; repeat (5) @(negedge clk);
    $display("%0d words, %0d errors", nw, err); if (err == 0 && nw == `NB * 5 / 16) $display("PASS"); else $display("FAIL");
    $finish;
  end
endmodule
