`default_nettype none
`timescale 1ns/1ps

// ============================================================================
// High-baud UART (8N1) with a fractional bit period.
//
// The bit period is kept in Q4 fixed point (1/16 clock), so baud rates that
// are not an integer divisor of the clock still average out exactly over a
// frame instead of drifting. The chip runs at 54 MHz on the USB bridge's real
// 12.9048 Mbaud ("12M", docs/ablations/link_rates.md): 4.18 clocks per bit,
// lossless over 300 MB. (At 72 MHz the nominal rates are exact: 12M = 6 clk/bit.)
//
// RX samples each bit at its centre (measured from the detected start edge,
// after a 2-FF synchronizer) and returns to IDLE at the centre of the stop
// bit, so back-to-back frames with no idle gap are received.
// TX is a valid/ready stream: a new byte is accepted on the same cycle the
// previous stop bit ends, so the line runs at 100% duty with no gaps.
// ============================================================================
module uart_rx_fast #(
    parameter integer CLK_HZ = 72_000_000,
    parameter integer BAUD   = 3_000_000
) (
    input  wire       clk,
    input  wire       rst,
    input  wire       rx,
    output reg  [7:0] data,
    output reg        valid,      // 1-cycle pulse per byte
    output reg        frame_err   // stop bit was low (sticky until rst)
);
    // cycles-per-bit in Q4, computed without 32-bit overflow
    localparam integer P = (CLK_HZ / BAUD) * 16 + ((CLK_HZ % BAUD) * 16) / BAUD;

    reg [2:0] sync = 3'b111;
    always @(posedge clk) sync <= {sync[1:0], rx};
    wire rxs = sync[2];

    localparam S_IDLE = 2'd0, S_START = 2'd1, S_DATA = 2'd2, S_STOP = 2'd3;
    reg [1:0]  st;
    reg [15:0] cnt;               // Q4 cycles until the next sample point
    reg [2:0]  bitn;
    reg [7:0]  sr;

    always @(posedge clk) begin
        valid <= 1'b0;
        if (rst) begin
            st <= S_IDLE; cnt <= 0; bitn <= 0; frame_err <= 1'b0;
        end else begin
            case (st)
                S_IDLE: if (!rxs) begin
                    cnt <= P/2 - 16;      // centre of the start bit
                    st  <= S_START;
                end
                S_START: if (cnt < 16) begin
                    if (!rxs) begin
                        cnt <= cnt + P - 16; bitn <= 0; st <= S_DATA;
                    end else st <= S_IDLE;              // glitch
                end else cnt <= cnt - 16;
                S_DATA: if (cnt < 16) begin
                    sr  <= {rxs, sr[7:1]};              // LSB first
                    cnt <= cnt + P - 16;
                    bitn <= bitn + 1'b1;
                    if (bitn == 3'd7) st <= S_STOP;
                end else cnt <= cnt - 16;
                S_STOP: if (cnt < 16) begin
                    data  <= sr;
                    valid <= 1'b1;
                    if (!rxs) frame_err <= 1'b1;
                    st <= S_IDLE;
                end else cnt <= cnt - 16;
            endcase
        end
    end
endmodule

module uart_tx_fast #(
    parameter integer CLK_HZ = 72_000_000,
    parameter integer BAUD   = 3_000_000
) (
    input  wire       clk,
    input  wire       rst,
    input  wire [7:0] in_data,
    input  wire       in_valid,
    output wire       in_ready,
    output reg        tx
);
    localparam integer P = (CLK_HZ / BAUD) * 16 + ((CLK_HZ % BAUD) * 16) / BAUD;

    reg [9:0]  sh;                // {stop, data[7:0], start}, shifted out LSB first
    reg [3:0]  left;              // bits still to send in this frame (0 = idle)
    reg [15:0] cnt;

    // ready when idle, or on the last cycle of the stop bit (gapless streaming)
    wire last_cycle = (left == 4'd1) && (cnt < 16);
    assign in_ready = (left == 4'd0) || last_cycle;

    always @(posedge clk) begin
        if (rst) begin
            left <= 0; tx <= 1'b1; cnt <= 0; sh <= 10'h3FF;
        end else if (in_valid && in_ready) begin
            sh   <= {1'b1, in_data, 1'b0};
            tx   <= 1'b0;                 // start bit goes out now
            left <= 4'd10;
            cnt  <= (left == 4'd0) ? P - 16 : cnt + P - 16;
        end else if (left != 0) begin
            if (cnt < 16) begin
                cnt  <= cnt + P - 16;
                left <= left - 1'b1;
                tx   <= (left == 4'd1) ? 1'b1 : sh[1];
                sh   <= {1'b1, sh[9:1]};
            end else cnt <= cnt - 16;
        end else tx <= 1'b1;
    end
endmodule

// UART TX with a minimum spacing between bytes: the BL616 bridge loses
// FPGA->host data arriving faster than ~1 byte per 1000 clocks at 54 MHz
// (~54 KB/s, docs/host_link.md), so every byte opens a GAP-clock window.
module tx_throttle #(
    parameter integer CLK_HZ = 72_000_000,
    parameter integer BAUD   = 8_000_000,
    parameter integer GAP    = 1000
) (
    input  wire       clk,
    input  wire       rst,
    input  wire [7:0] in_data,
    input  wire       in_valid,
    output wire       in_ready,
    output wire       tx
);
    reg [15:0] g;
    wire       ur;
    wire       open_ = (g == 0);
    assign in_ready = ur && open_;
    always @(posedge clk) begin
        if (rst) g <= 0;
        else if (in_valid && in_ready) g <= GAP;
        else if (g != 0) g <= g - 1'b1;
    end
    uart_tx_fast #(.CLK_HZ(CLK_HZ), .BAUD(BAUD)) u (
        .clk(clk), .rst(rst), .in_data(in_data), .in_valid(in_valid && open_),
        .in_ready(ur), .tx(tx));
endmodule
