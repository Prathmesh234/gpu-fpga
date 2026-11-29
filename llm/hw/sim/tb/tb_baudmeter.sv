`timescale 1ns/1ps
// baudmeter_top: stream 0x55 at BIT_NS per bit (with an occasional idle gap),
// decode the reply at the same rate, check S against 131072 bits.
module tb;
    localparam real CLK_NS = 1000.0 / 108.0;
    localparam real BIT_NS = `BIT_NS;
    reg clk = 0, rx = 1;
    wire tx; wire [5:0] led;
    always #(CLK_NS / 2) clk = ~clk;
    baudmeter_top dut (.clk(clk), .uart_rx_in(rx), .uart_tx_out(tx), .led(led));
    task send55; integer k; begin
        rx = 0; #(BIT_NS);
        for (k = 0; k < 8; k = k + 1) begin rx = k[0] ? 1'b0 : 1'b1; #(BIT_NS); end
        rx = 1; #(BIT_NS);
    end endtask
    reg [7:0] got [0:7];
    integer i, j, nbytes = 0;
    initial begin
        #2000;
        fork
            begin : stream
                for (i = 0; i < 40000; i = i + 1) begin send55(); if (i % 997 == 0) #(3 * BIT_NS); end
            end
            begin : rxreply
                for (j = 0; j < 8; j = j + 1) begin : one
                    integer b; reg [7:0] v;
                    @(negedge tx); #(BIT_NS * 1.5);
                    for (b = 0; b < 8; b = b + 1) begin v[b] = tx; #(BIT_NS); end
                    got[j] = v;
                end
                disable stream;
            end
        join
        begin : check
            reg [31:0] S; reg [15:0] m, sk; real rate;
            S = {got[3], got[2], got[1], got[0]}; m = {got[5], got[4]}; sk = {got[7], got[6]};
            rate = 108.0e6 * 131072.0 / S;
            $display("S %0d m %0d skipped %0d -> %.4f Mbaud (sent %.4f)", S, m, sk, rate / 1e6, 1000.0 / BIT_NS);
            if (rate > 0.999e3 / BIT_NS * 1e6 && rate < 1.001e3 / BIT_NS * 1e6 && sk > 0) $display("PASS");
            else $display("FAIL");
        end
        $finish;
    end
    initial begin #50_000_000; $display("TIMEOUT"); $finish; end
endmodule
