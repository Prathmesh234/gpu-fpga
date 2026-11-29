`timescale 1ns/1ps
// Host read-back ('R') under a full TX FIFO: write NW words with 'W', read
// them back with 'R', and require every reply byte in order. The FPGA sends
// at most one byte per TX_GAP clocks, so a long reply fills the 64-byte TX
// FIFO - where host_if, whose tx_v is registered, used to write one byte
// too many and lose every other byte (found on the board by
// scripts/board/unit_ops.py; the full-chip tests use TX_GAP 20 and never fill
// the FIFO). Run: make sim-hostrd.
module tb;
  reg clk = 0; always #6.944 clk = ~clk;
  localparam integer BAUD = 8_000_000;
  localparam real BIT_NS = 1e9 / BAUD;
  localparam integer NW = 64;
  reg rx = 1; wire tx; wire [5:0] led;
  wire sck, cke, cs, cas, ras, wen; wire [3:0] dqm; wire [10:0] a; wire [1:0] ba; wire [31:0] dq;
  tllm_top #(.PLL_MHZ(72), .BAUD(BAUD), .RD_LAT(2), .TX_GAP(200)) dut (
    .clk(clk), .uart_rx_in(rx), .uart_tx_out(tx), .led(led),
    .O_sdram_clk(sck), .O_sdram_cke(cke), .O_sdram_cs_n(cs), .O_sdram_cas_n(cas),
    .O_sdram_ras_n(ras), .O_sdram_wen_n(wen), .O_sdram_dqm(dqm), .O_sdram_addr(a),
    .O_sdram_ba(ba), .IO_sdram_dq(dq));
  sdram_model #(.T_AC(5.4)) mem (.clk(sck), .cke(cke), .cs_n(cs), .ras_n(ras), .cas_n(cas),
    .we_n(wen), .ba(ba), .a(a), .dqm(dqm), .dq(dq));

  // host -> FPGA: bytes forced onto the UART receiver's output
  reg [7:0] inj_d = 0; reg inj_v = 0;
  initial begin force dut.rxd = inj_d; force dut.rxv = inj_v; end
  task sendb(input [7:0] b); begin
    @(negedge clk); inj_d = b; inj_v = 1; @(negedge clk); inj_v = 0; repeat (2) @(negedge clk);
  end endtask
  task send24(input [23:0] v); begin sendb(v[7:0]); sendb(v[15:8]); sendb(v[23:16]); end endtask

  // FPGA -> host: the real UART TX line, decoded
  reg [7:0] rb [0:4095]; integer nrb = 0;
  initial begin : rxp
    integer i; reg [7:0] v;
    forever begin
      @(negedge tx); #(BIT_NS*1.5);
      for (i = 0; i < 8; i = i + 1) begin v[i] = tx; #(BIT_NS); end
      rb[nrb] = v; nrb = nrb + 1;
    end
  end

  function [31:0] word(input integer i);
    word = (i * 32'h9E3779B1) ^ 32'hA5A5A5A5;
  endfunction

  integer i, err = 0;
  reg [31:0] w;
  initial begin
    mem.zero();
    #320000;                                   // SDRAM initialisation
    sendb("W"); send24(24'h000100); send24(NW);
    for (i = 0; i < NW; i = i + 1) begin
      w = word(i); sendb(w[7:0]); sendb(w[15:8]); sendb(w[23:16]); sendb(w[31:24]);
    end
    #20000;
    sendb("R"); send24(24'h000100); send24(NW);
    fork
      wait (nrb >= 4 * NW);
      #(4 * NW * 300 * 14 + 200000);           // TX_GAP 200 clocks per byte, plus margin
    join_any
    #(BIT_NS * 40);
    for (i = 0; i < NW; i = i + 1) begin
      w = {rb[4*i+3], rb[4*i+2], rb[4*i+1], rb[4*i]};
      if (w !== word(i)) begin
        if (err < 4) $display("word %0d: got %08x exp %08x", i, w, word(i));
        err = err + 1;
      end
    end
    $display("%0d of %0d reply bytes, %0d word errors", nrb, 4 * NW, err);
    if (err == 0 && nrb == 4 * NW) $display("PASS"); else $display("FAIL");
    $finish;
  end
endmodule
