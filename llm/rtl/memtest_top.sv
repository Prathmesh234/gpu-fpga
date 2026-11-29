`default_nettype none
`timescale 1ns/1ps

// SDRAM bring-up bitstream. Commands over the 8 Mbaud UART:
//   'E'                      -> 'e'
//   'T' mode seed[4] np[2]   -> self test over np 1 KB pages from address 0:
//                               write all, then read all and compare.
//                               mode 0 = xorshift32(seed) stream, 1 = word address
//                               reply: errs[4] wcyc[4] rcyc[4] first_bad_idx[4]
//                                      got[4] exp[4]  (24 bytes)
// The read pass is gapless back-to-back 256-word bursts, so rcyc measures
// the real streaming bandwidth: 4*256*np bytes / (rcyc / f_clk).
module memtest_top #(
    parameter integer PLL_MHZ = 72,
    parameter integer BAUD    = 8_000_000,
    parameter integer CL      = 2,
    parameter integer RD_LAT  = 2,
    parameter integer CAP_NEG = 0
) (
    input  wire        clk,
    input  wire        uart_rx_in,
    output wire        uart_tx_out,
    output wire [5:0]  led,
    output wire        O_sdram_clk,
    output wire        O_sdram_cke,
    output wire        O_sdram_cs_n,
    output wire        O_sdram_cas_n,
    output wire        O_sdram_ras_n,
    output wire        O_sdram_wen_n,
    output wire [3:0]  O_sdram_dqm,
    output wire [10:0] O_sdram_addr,
    output wire [1:0]  O_sdram_ba,
    inout  wire [31:0] IO_sdram_dq
);
    localparam integer CLK_HZ = (PLL_MHZ == 67) ? 67_500_000 : PLL_MHZ * 1_000_000;
    wire sclk, lock, rst;
    sys_pll #(.PLL_MHZ(PLL_MHZ)) u_pll (.clkin(clk), .clkout(sclk), .lock(lock));
    por_reset u_por (.clk(sclk), .lock(lock), .rst(rst));
    assign O_sdram_clk = ~sclk;

    // ---- UART ----
    wire [7:0] rxd; wire rxv;
    uart_rx_fast #(.CLK_HZ(CLK_HZ), .BAUD(BAUD)) u_rx (
        .clk(sclk), .rst(rst), .rx(uart_rx_in), .data(rxd), .valid(rxv), .frame_err());
    reg [7:0] txd; reg txv; wire txr;
    tx_throttle #(.CLK_HZ(CLK_HZ), .BAUD(BAUD)) u_tx (
        .clk(sclk), .rst(rst), .in_data(txd), .in_valid(txv), .in_ready(txr), .tx(uart_tx_out));

    // ---- SDRAM ----
    reg         c_valid; wire c_ready; reg c_we; reg [20:0] c_addr;
    wire        rv; wire [31:0] rdat; wire wreq; wire idone;
    reg  [31:0] wdat;
    sdram_stream #(.CL(CL), .RD_LAT(RD_LAT), .CAP_NEG(CAP_NEG),
                   .INIT_CYC(PLL_MHZ * 210), .REF_CYC(PLL_MHZ * 14)) u_sd (
        .clk(sclk), .rst(rst),
        .cmd_valid(c_valid), .cmd_ready(c_ready), .cmd_we(c_we), .cmd_addr(c_addr), .cmd_len(9'd256), .cmd_wbe(4'hF), .cmd_tag(2'd0), .rd_tag(), .wr_tag(),
        .rd_valid(rv), .rd_data(rdat), .wr_req(wreq), .wr_data(wdat), .init_done(idone),
        .sdram_cke(O_sdram_cke), .sdram_cs_n(O_sdram_cs_n), .sdram_ras_n(O_sdram_ras_n),
        .sdram_cas_n(O_sdram_cas_n), .sdram_we_n(O_sdram_wen_n), .sdram_ba(O_sdram_ba),
        .sdram_a(O_sdram_addr), .sdram_dqm(O_sdram_dqm), .sdram_dq(IO_sdram_dq));

    function [31:0] xs(input [31:0] x);
        reg [31:0] y;
        begin y = x ^ (x << 13); y = y ^ (y >> 17); xs = y ^ (y << 5); end
    endfunction

    localparam M_CMD = 0, M_ARGS = 1, M_WR = 2, M_RD = 3, M_REPLY = 4, M_ALIVE = 5, M_DRAIN = 6;
    reg [2:0]   m;
    reg [3:0]   ai;
    reg [55:0]  args;              // mode[8] seed[32] np[16], little endian on the wire
    reg         mode;
    reg [31:0]  seed, x_w, x_r;
    reg [15:0]  np, pg_issue;
    reg [20:0]  ridx;              // words checked so far
    reg [31:0]  errs, wcyc, rcyc, bad_idx, bad_got, bad_exp;
    reg [191:0] rep;
    reg [4:0]   ri;
    wire [20:0] total = {np, 8'd0};

    always @(posedge sclk) begin
        if (rst) begin
            m <= M_CMD; txv <= 1'b0; c_valid <= 1'b0;
        end else begin
            if (txv && txr) txv <= 1'b0;
            if (c_valid && c_ready) c_valid <= 1'b0;
            case (m)
                M_CMD: if (rxv) begin
                    if (rxd == "E") m <= M_ALIVE;
                    else if (rxd == "T") begin ai <= 0; m <= M_ARGS; end
                end
                M_ALIVE: if (!txv) begin txd <= "e"; txv <= 1'b1; m <= M_CMD; end
                M_ARGS: if (rxv) begin
                    args <= {rxd, args[55:8]}; ai <= ai + 1'b1;
                    if (ai == 4'd6) m <= M_DRAIN;
                end
                M_DRAIN: if (idone) begin      // unpack args, start the write pass
                    mode <= args[0]; seed <= args[39:8]; np <= args[55:40];
                    x_w <= args[39:8]; pg_issue <= 0; wcyc <= 0; rcyc <= 0; errs <= 0;
                    bad_idx <= 32'hFFFFFFFF; bad_got <= 0; bad_exp <= 0;
                    ridx <= 0; m <= M_WR;
                end
                M_WR: begin
                    wcyc <= wcyc + 1'b1;
                    if (wreq) begin
                        x_w <= mode ? x_w + 1'b1 : xs(x_w);
                    end
                    if (!c_valid && c_ready && pg_issue != np) begin
                        c_valid <= 1'b1; c_we <= 1'b1; c_addr <= {pg_issue[12:0], 8'd0};
                        pg_issue <= pg_issue + 1'b1;
                    end else if (pg_issue == np && c_ready && !c_valid) begin
                        pg_issue <= 0; x_r <= mode ? 32'd0 : seed; m <= M_RD;
                    end
                end
                M_RD: begin
                    rcyc <= rcyc + 1'b1;
                    if (!c_valid && c_ready && pg_issue != np) begin
                        c_valid <= 1'b1; c_we <= 1'b0; c_addr <= {pg_issue[12:0], 8'd0};
                        pg_issue <= pg_issue + 1'b1;
                    end
                    if (rv) begin
                        if (rdat != x_r) begin
                            errs <= errs + 1'b1;
                            if (bad_idx == 32'hFFFFFFFF) begin
                                bad_idx <= {11'd0, ridx}; bad_got <= rdat; bad_exp <= x_r;
                            end
                        end
                        x_r  <= mode ? x_r + 1'b1 : xs(x_r);
                        ridx <= ridx + 1'b1;
                        if (ridx == total - 1'b1) begin
                            rep <= {bad_exp, bad_got, bad_idx, rcyc, wcyc,
                                    (rdat != x_r) ? errs + 1'b1 : errs};
                            ri <= 0; m <= M_REPLY;
                        end
                    end
                end
                M_REPLY: if (!txv || txr) begin
                    if (ri == 5'd24) begin txv <= 1'b0; m <= M_CMD; end
                    else begin txd <= rep[7:0]; txv <= 1'b1; rep <= rep >> 8; ri <= ri + 1'b1; end
                end
            endcase
        end
    end
    // in mode 1 the write data is the word index
    always @(*) wdat = x_w;

    reg [23:0] hb;
    always @(posedge sclk) hb <= hb + 1'b1;
    assign led = ~{hb[23], idone, m, 1'b0};
endmodule

// UART TX with a minimum spacing between bytes (the BL616 drops FPGA->host
// data that arrives faster than ~72 KB/s).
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
