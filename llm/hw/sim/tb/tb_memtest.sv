// Simulation of the SDRAM bring-up design hw/bringup/memtest_top.sv against
// the SDRAM model (hw/sim/models/sdram_model.sv), driven over its UART.
`timescale 1ns/1ps
module tb;
  reg clk = 0; always #6.944 clk = ~clk;      // 72 MHz
  localparam integer BAUD = 8_000_000;
  localparam real BIT_NS = 1e9 / BAUD;
  reg rx = 1; wire tx; wire [5:0] led;
  wire sck, cke, cs, cas, ras, wen; wire [3:0] dqm; wire [10:0] a; wire [1:0] ba; wire [31:0] dq;
  memtest_top #(.PLL_MHZ(72), .BAUD(BAUD), .CL(2), .RD_LAT(`RDLAT), .CAP_NEG(`CAPNEG)) dut (
    .clk(clk), .uart_rx_in(rx), .uart_tx_out(tx), .led(led),
    .O_sdram_clk(sck), .O_sdram_cke(cke), .O_sdram_cs_n(cs), .O_sdram_cas_n(cas),
    .O_sdram_ras_n(ras), .O_sdram_wen_n(wen), .O_sdram_dqm(dqm), .O_sdram_addr(a),
    .O_sdram_ba(ba), .IO_sdram_dq(dq));
  sdram_model #(.T_AC(5.4)) mem (.clk(sck), .cke(cke), .cs_n(cs), .ras_n(ras), .cas_n(cas),
    .we_n(wen), .ba(ba), .a(a), .dqm(dqm), .dq(dq));
  task send(input [7:0] b); integer i; begin
    rx = 0; #(BIT_NS); for (i=0;i<8;i=i+1) begin rx = b[i]; #(BIT_NS); end rx = 1; #(BIT_NS);
  end endtask
  reg [7:0] got [0:63]; integer ng = 0;
  initial begin : rxp
    integer i; reg [7:0] b;
    forever begin
      @(negedge tx); #(BIT_NS*1.5);
      for (i=0;i<8;i=i+1) begin b[i] = tx; #(BIT_NS); end
      got[ng] = b; ng = ng + 1;
    end
  end
  function [31:0] w(input integer o); w = {got[o+3], got[o+2], got[o+1], got[o]}; endfunction
  initial begin
    #300000;                                   // past SDRAM init (210 us)
    send("T"); send(`MODE); send(8'h78); send(8'h56); send(8'h34); send(8'h12); send(8'd10); send(8'd0);
    wait (ng == 24); #100;
    $display("errs=%0d wcyc=%0d rcyc=%0d bad_idx=%0d got=%h exp=%h model_errs=%0d",
             w(0), w(4), w(8), w(12), w(16), w(20), mem.errors);
    $display("read BW = %.1f MB/s", 10.0*1024 / (w(8) / 72.0));
    if (w(0) == 0 && mem.errors == 0) $display("PASS"); else $display("FAIL");
    $finish;
  end
  initial begin #20000000; $display("TIMEOUT ng=%0d", ng); $finish; end
endmodule
