`default_nettype none
`timescale 1ns/1ps

// Measures the bridge's real UART bit rate (whatever divisor the host asked for).
// The host streams 0x55 bytes: on the wire (start 0, data LSB first, stop 1)
// that is a square wave with one falling edge every 2 bits. The FPGA
//   1. finds the shortest falling-to-falling interval m over 65536 edges,
//   2. sums S over the next 65536 intervals of ~2 bits (<= 1.25 m; longer
//      ones span gaps between bytes and are counted in `skipped`),
//   3. replies S[4 LE] m[2 LE] skipped[2 LE] at the measured rate itself:
//      the bit period is S / 131072 clocks, i.e. S / 2 in Q16 - no divider.
// Host side: scripts/bringup/baudmeter.py. A 2^20-clock silence (9.7 ms at 108 MHz)
// re-arms the meter.
module baudmeter_top #(
    parameter integer PLL_MHZ = 108
) (
    input  wire       clk,
    input  wire       uart_rx_in,
    output reg        uart_tx_out,
    output wire [5:0] led
);
    wire sclk, lock, rst;
    sys_pll #(.PLL_MHZ(PLL_MHZ)) u_pll (.clkin(clk), .clkout(sclk), .lock(lock));
    por_reset u_por (.clk(sclk), .lock(lock), .rst(rst));

    reg [2:0] sync;
    always @(posedge sclk) sync <= {sync[1:0], uart_rx_in};
    wire fall = sync[2] & ~sync[1];

    localparam P_ARM = 3'd0, P_MIN = 3'd1, P_SUM = 3'd2, P_LOAD = 3'd3, P_TX = 3'd4, P_DRAIN = 3'd5;
    reg [2:0]  ph;
    reg [19:0] t;                   // clocks since the last falling edge (saturating)
    wire       idle = &t;
    wire [19:0] d = t + 20'd1;      // interval ending at this edge
    reg [16:0] nf;
    reg [19:0] m;
    reg [31:0] S;
    reg [15:0] skipped;
    reg [87:0] sh;                  // 8 bytes x {stop, stop, data[7:0], start}, LSB first
    reg [6:0]  nbits;
    reg [31:0] acc;
    wire [31:0] per = {1'b0, S[31:1]};   // bit period in Q16 clocks

    function [10:0] frame(input [7:0] b);
        frame = {2'b11, b, 1'b0};
    endfunction

    always @(posedge sclk) begin
        if (rst) begin
            ph <= P_ARM; t <= 20'd0; uart_tx_out <= 1'b1; nf <= 17'd0;
        end else begin
            t <= fall ? 20'd0 : (idle ? t : t + 20'd1);
            case (ph)
                P_ARM: if (fall) begin ph <= P_MIN; nf <= 17'd0; m <= 20'hFFFFF; end
                P_MIN: if (idle) ph <= P_ARM;
                       else if (fall) begin
                           if (d < m) m <= d;
                           nf <= nf + 17'd1;
                           if (nf == 17'd65535) begin ph <= P_SUM; nf <= 17'd0; S <= 32'd0; skipped <= 16'd0; end
                       end
                P_SUM: if (idle) ph <= P_ARM;
                       else if (fall) begin
                           if (d <= m + (m >> 2)) begin
                               S <= S + {12'd0, d};
                               nf <= nf + 17'd1;
                               if (nf == 17'd65535) ph <= P_LOAD;
                           end else if (skipped != 16'hFFFF) skipped <= skipped + 16'd1;
                       end
                P_LOAD: begin            // S is final here
                    sh <= {frame(skipped[15:8]), frame(skipped[7:0]), frame(m[15:8]), frame(m[7:0]),
                           frame(S[31:24]), frame(S[23:16]), frame(S[15:8]), frame(S[7:0])};
                    nbits <= 7'd88; acc <= 32'd0; ph <= P_TX;
                end
                P_TX: begin              // one bit per period; the last stop bit is held a full period
                    if (acc + 32'd65536 >= per) begin
                        acc <= acc + 32'd65536 - per;
                        if (nbits == 7'd0) ph <= P_DRAIN;
                        else begin
                            uart_tx_out <= sh[0];
                            sh <= {1'b1, sh[87:1]};
                            nbits <= nbits - 7'd1;
                        end
                    end else acc <= acc + 32'd65536;
                end
                default: begin uart_tx_out <= 1'b1; if (idle) ph <= P_ARM; end   // P_DRAIN
            endcase
        end
    end
    assign led = ~{3'd0, ph};
endmodule
