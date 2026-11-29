`default_nettype none
`timescale 1ns/1ps

// Link characterisation bitstream: every byte received on the UART is echoed
// back through a 1 KB FIFO. The host blasts random data at a given baud and
// checks the echo, which measures the usable full-duplex bandwidth of the
// BL616 USB-serial bridge.
module linktest_top #(
    parameter integer PLL_MHZ = 72,
    parameter integer BAUD    = 3_000_000
) (
    input  wire       clk,
    input  wire       uart_rx_in,
    output wire       uart_tx_out,
    output wire [5:0] led
);
    localparam integer CLK_HZ = PLL_MHZ * 1_000_000;
    wire sclk, lock, rst;
    sys_pll #(.PLL_MHZ(PLL_MHZ)) u_pll (.clkin(clk), .clkout(sclk), .lock(lock));
    por_reset u_por (.clk(sclk), .lock(lock), .rst(rst));

    wire [7:0] rxd; wire rxv; wire ferr;
    uart_rx_fast #(.CLK_HZ(CLK_HZ), .BAUD(BAUD)) u_rx (
        .clk(sclk), .rst(rst), .rx(uart_rx_in), .data(rxd), .valid(rxv), .frame_err(ferr));

    wire [7:0] fd; wire fv, fr;
    sfifo #(.W(8), .AW(10)) u_f (
        .clk(sclk), .rst(rst), .wdata(rxd), .wvalid(rxv), .wready(),
        .rdata(fd), .rvalid(fv), .rready(fr), .count());

    uart_tx_fast #(.CLK_HZ(CLK_HZ), .BAUD(BAUD)) u_tx (
        .clk(sclk), .rst(rst), .in_data(fd), .in_valid(fv), .in_ready(fr), .tx(uart_tx_out));

    reg [23:0] hb;
    always @(posedge sclk) hb <= hb + 1'b1;
    reg [7:0] nbytes;
    always @(posedge sclk) if (rxv) nbytes <= nbytes + 1'b1;
    assign led = ~{hb[23], ferr, nbytes[7:4]};
endmodule
