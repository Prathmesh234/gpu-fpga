`default_nettype none
`timescale 1ns/1ps

// Directional link test.
//   'S' n[4 LE] gap[2]   : FPGA streams n LFSR bytes, `gap` idle cycles apart (FPGA->host)
//   'R' n[4 LE] data[n]  : FPGA checks n host bytes against the LFSR sequence,
//                          then replies err[4 LE] cnt[4 LE]          (host->FPGA)
//   'E'                  : replies 'e' (alive check)
// LFSR: 16-bit Galois, taps 0xB400, seed 0xACE1; each byte = low 8 bits, then
// one step per byte (scripts/bringup/linktest2.py mirrors it).
module linktest2_top #(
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

    reg [7:0] txd; reg txv; wire txr;
    uart_tx_fast #(.CLK_HZ(CLK_HZ), .BAUD(BAUD)) u_tx (
        .clk(sclk), .rst(rst), .in_data(txd), .in_valid(txv), .in_ready(txr), .tx(uart_tx_out));

    reg [15:0] lfsr;
    wire [15:0] lfsr_n = lfsr[0] ? ((lfsr >> 1) ^ 16'hB400) : (lfsr >> 1);

    localparam M_CMD = 0, M_LEN = 1, M_SEND = 2, M_RECV = 3, M_REPLY = 4, M_ALIVE = 5, M_GAP = 6;
    reg [2:0]  m;
    reg [7:0]  cmd;
    reg [1:0]  li;
    reg [31:0] n, cnt, errs;
    reg [15:0] gap, gcnt;
    reg [2:0]  gi;
    reg [63:0] rep;
    reg [3:0]  ri;

    always @(posedge sclk) begin
        if (rst) begin
            m <= M_CMD; txv <= 1'b0; lfsr <= 16'hACE1;
        end else begin
            if (txv && txr) txv <= 1'b0;
            case (m)
                M_CMD: if (rxv) begin
                    cmd <= rxd; li <= 0; n <= 0;
                    if (rxd == "E") m <= M_ALIVE;
                    else if (rxd == "S" || rxd == "R") m <= M_LEN;
                end
                M_ALIVE: if (!txv) begin txd <= "e"; txv <= 1'b1; m <= M_CMD; end
                M_LEN: if (rxv) begin
                    n  <= {rxd, n[31:8]};
                    li <= li + 1'b1;
                    if (li == 2'd3) begin
                        lfsr <= 16'hACE1; cnt <= 0; errs <= 0; gi <= 0; gcnt <= 0;
                        m <= (cmd == "S") ? M_GAP : M_RECV;
                    end
                end
                M_GAP: if (rxv) begin            // 2 more bytes: inter-byte gap (cycles)
                    gap <= {rxd, gap[15:8]}; gi <= gi + 1'b1;
                    if (gi == 3'd1) m <= M_SEND;
                end
                M_SEND: if (cnt == n) m <= M_CMD;
                    else if (gcnt != 0) gcnt <= gcnt - 1'b1;
                    else if (!txv || txr) begin
                        txd <= lfsr[7:0]; txv <= 1'b1; lfsr <= lfsr_n; cnt <= cnt + 1'b1;
                        gcnt <= gap;
                    end
                M_RECV: if (cnt == n) begin
                        rep <= {cnt, errs}; ri <= 0; m <= M_REPLY;
                    end else if (rxv) begin
                        if (rxd != lfsr[7:0]) errs <= errs + 1'b1;
                        lfsr <= lfsr_n; cnt <= cnt + 1'b1;
                    end
                M_REPLY: if (!txv || txr) begin
                    if (ri == 4'd8) begin txv <= 1'b0; m <= M_CMD; end
                    else begin txd <= rep[7:0]; txv <= 1'b1; rep <= rep >> 8; ri <= ri + 1'b1; end
                end
            endcase
        end
    end

    reg [23:0] hb;
    always @(posedge sclk) hb <= hb + 1'b1;
    assign led = ~{hb[23], ferr, m, 1'b0};
endmodule
