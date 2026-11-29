// Unit test of hw/rtl/memory/fifo_fwft.sv: 20,000 cycles of random valid/ready
// (data must come out in order), then both sides held high for 2000 cycles
// (the FIFO must move one word per clock). Run: make sim-fifo.
`timescale 1ns/1ps
module tb;
  reg clk = 0; always #5 clk = ~clk;
  reg rst = 1;
  reg [31:0] wd = 0; reg wv = 0; wire wr; wire [31:0] rd; wire rv; reg rr = 0; wire [10:0] cnt;
  fifo_fwft #(.W(32), .AW(9)) f (.clk(clk), .rst(rst), .wdata(wd), .wvalid(wv), .wready(wr),
    .rdata(rd), .rvalid(rv), .rready(rr), .count(cnt));
  integer nin = 0, nout = 0, err = 0, cyc = 0, full_rate = 0, k;
  reg [31:0] seed = 1;
  always @(posedge clk) if (!rst) begin
    cyc <= cyc + 1;
    if (wv && wr) begin wd <= wd + 1; nin <= nin + 1; end
    if (rv && rr) begin if (rd !== nout) err <= err + 1; nout <= nout + 1; end
  end
  initial begin
    #20 rst = 0;
    // phase 1: random valid/ready
    for (k = 0; k < 20000; k = k + 1) begin
      @(negedge clk); seed = seed * 1103515245 + 12345;
      wv = seed[16] | seed[17]; rr = seed[20] | seed[21] | seed[22];
    end
    // phase 2: both always on -> must stream 1/cycle
    @(negedge clk); wv = 1; rr = 1; k = nout;
    repeat (2000) @(negedge clk);
    full_rate = nout - k;
    wv = 0; repeat (20) @(negedge clk);
    $display("in %0d out %0d err %0d, full-rate 2000 cycles -> %0d words, final count %0d", nin, nout, err, full_rate, cnt);
    if (err == 0 && nin == nout && full_rate >= 1998) $display("PASS"); else $display("FAIL");
    $finish;
  end
endmodule
