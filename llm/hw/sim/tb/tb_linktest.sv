`timescale 1ns/1ps
module tb;
  reg clk = 0; always #6.944 clk = ~clk;      // 72 MHz
  localparam integer BAUD = 12_000_000;
  localparam real BIT_NS = 1e9 / BAUD;
  reg rx = 1; wire tx; wire [5:0] led;
  linktest_top #(.PLL_MHZ(72), .BAUD(BAUD)) dut (.clk(clk), .uart_rx_in(rx), .uart_tx_out(tx), .led(led));
  // host-side tx, slightly fast (+1%) to stress the receiver
  task send(input [7:0] b); integer i; begin
    rx = 0; #(BIT_NS*0.99);
    for (i=0;i<8;i=i+1) begin rx = b[i]; #(BIT_NS*0.99); end
    rx = 1; #(BIT_NS*0.99);
  end endtask
  // host-side rx
  reg [7:0] got [0:255]; integer ng = 0;
  initial begin : rxp
    integer i; reg [7:0] b;
    forever begin
      @(negedge tx); #(BIT_NS*1.5);
      for (i=0;i<8;i=i+1) begin b[i] = tx; #(BIT_NS); end
      got[ng] = b; ng = ng + 1;
    end
  end
  integer k, err;
  initial begin
    #5000;
    for (k=0;k<200;k=k+1) send((k*37+11) & 8'hFF);
    #20000;
    err = 0;
    for (k=0;k<200;k=k+1) if (got[k] !== ((k*37+11)&8'hFF)) err = err + 1;
    $display("echoed %0d/200 bytes, %0d mismatches", ng, err);
    if (ng==200 && err==0) $display("PASS"); else $display("FAIL");
    $finish;
  end
endmodule
