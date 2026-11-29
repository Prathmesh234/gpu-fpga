`default_nettype none
`timescale 1ns/1ps

// ============================================================================
// Streaming controller for the GW2AR-18's in-package SDR SDRAM (2M x 32:
// 4 banks x 2048 rows x 256 columns). Built for bandwidth, not latency:
// every request is a FULL-PAGE burst of 1..256 words inside one row.
//
//   read : ACT, tRCD, READ (full page), terminated by PRECHARGE exactly
//          `len` cycles after the READ  -> `len` words, one per clock
//   write: ACT, tRCD, WRITE + data every clock, BURST TERMINATE after `len`
//          words, tWR, PRECHARGE
//
// One 256-word row costs ~260 cycles, i.e. ~98% of the bus peak
// (4 bytes x f_clk): 282 MB/s at 72 MHz.
//
// Word address [20:0] = {row[10:0], bank[1:0], col[7:0]}: consecutive
// 1 KB blocks rotate through the banks.
//
// Clocking: the SDRAM clock is the controller clock inverted (top level), so
// commands launched at a rising edge are sampled half a cycle later. Read data
// for beat k of a READ on the pins in cycle c is captured into dq_in at edge
// c+RD_LAT+k (RD_LAT = CL+1 when tAC < T/2; CL+2 otherwise), optionally on the
// falling edge (CAP_NEG=1) and re-registered.
//
// Interface:
//   cmd_valid/cmd_ready, cmd_we, cmd_addr (word), cmd_len (1..256, no row
//   crossing: col + len <= 256), cmd_wbe (byte enables for every write beat)
//   reads : rd_valid/rd_data, one word per cycle, NO back-pressure
//   writes: wr_req is high in each cycle the controller consumes wr_data
//           (the source must hold `len` words ready before issuing: FWFT)
// ============================================================================
module sdram_stream #(
    parameter integer CL       = 2,
    parameter integer RD_LAT   = 3,
    parameter integer CAP_NEG  = 0,
    parameter integer T_RCD    = 2,
    parameter integer T_RP     = 2,
    parameter integer T_RFC    = 8,
    parameter integer T_WR     = 2,
    parameter integer T_MRD    = 3,
    parameter integer T_RAS    = 4,
    parameter integer INIT_CYC = 15000,   // >= 200 us at 72 MHz
    parameter integer REF_CYC  = 1000     // < 15.6 us at 72 MHz (1123)
) (
    input  wire        clk,
    input  wire        rst,

    input  wire        cmd_valid,
    output wire        cmd_ready,
    input  wire        cmd_we,
    input  wire [20:0] cmd_addr,
    input  wire [8:0]  cmd_len,
    input  wire [3:0]  cmd_wbe,          // write byte enables, applied to every beat
    input  wire [1:0]  cmd_tag,          // requester id, returned with the data

    output reg         rd_valid,
    output reg  [31:0] rd_data,
    output reg  [1:0]  rd_tag,           // tag of the read this word belongs to
    output wire [1:0]  wr_tag,           // tag of the write consuming wr_data (with wr_req)
    output wire        wr_req,
    input  wire [31:0] wr_data,

    output wire        init_done,

    output wire        sdram_cke,
    output wire        sdram_cs_n,
    output wire        sdram_ras_n,
    output wire        sdram_cas_n,
    output wire        sdram_we_n,
    output reg  [1:0]  sdram_ba,
    output reg  [10:0] sdram_a,
    output reg  [3:0]  sdram_dqm,
    inout  wire [31:0] sdram_dq
);
    localparam [3:0] C_NOP = 4'b0111, C_ACT = 4'b0011, C_RD = 4'b0101, C_WR = 4'b0100,
                     C_BST = 4'b0110, C_PRE = 4'b0010, C_REF = 4'b0001, C_MRS = 4'b0000;

    reg [3:0]  cmd;
    reg [31:0] dq_out;
    reg        dq_oe;
    assign {sdram_cs_n, sdram_ras_n, sdram_cas_n, sdram_we_n} = cmd;
    assign sdram_cke = 1'b1;
    assign sdram_dq  = dq_oe ? dq_out : 32'bz;

    // ---- read capture ----
    reg [31:0] dq_in;
    generate if (CAP_NEG) begin : g_neg
        reg [31:0] dq_n;
        always @(negedge clk) dq_n <= sdram_dq;
        always @(posedge clk) dq_in <= dq_n;
    end else begin : g_pos
        always @(posedge clk) dq_in <= sdram_dq;
    end endgenerate

    localparam S_INIT = 4'd0, S_IPRE = 4'd1, S_IREF1 = 4'd2, S_IREF2 = 4'd3, S_IMRS = 4'd4,
               S_IDLE = 4'd5, S_ACT = 4'd6, S_RD = 4'd7, S_WR = 4'd8, S_WREC = 4'd9,
               S_PRE = 4'd10, S_REF = 4'd11;
    reg [3:0]  st;
    reg [15:0] t;
    reg [15:0] ref_cnt;
    reg        ref_due;
    reg        r_we;
    reg [20:0] r_addr;
    reg [8:0]  r_len;
    reg [3:0]  r_wbe;
    reg [1:0]  r_tag, cap_tag;
    reg [8:0]  wcnt;
    reg [3:0]  cap_wait;
    reg [8:0]  cap_left;

    assign init_done = (st >= S_IDLE);
    assign cmd_ready = (st == S_IDLE) && !ref_due;
    assign wr_tag = r_tag;
    assign wr_req = ((st == S_ACT) && (t == 0) && r_we) ||
                    ((st == S_WR) && (wcnt < r_len));

    wire [8:0] ras_min = T_RAS - T_RCD;
    wire [8:0] rd_hold = (r_len > ras_min) ? r_len : ras_min;

    always @(posedge clk) begin
        rd_valid <= 1'b0;
        if (rst) begin
            st <= S_INIT; t <= 0; cmd <= C_NOP; dq_oe <= 1'b0;
            sdram_dqm <= 4'hF; sdram_ba <= 0; sdram_a <= 0;
            ref_cnt <= 0; ref_due <= 1'b0; cap_wait <= 0; cap_left <= 0;
        end else begin
            cmd <= C_NOP;
            // refresh scheduler
            if (st >= S_IDLE) begin
                if (ref_cnt >= REF_CYC) begin ref_due <= 1'b1; ref_cnt <= 0; end
                else ref_cnt <= ref_cnt + 1'b1;
            end
            // read capture
            if (cap_wait != 0) cap_wait <= cap_wait - 1'b1;
            else if (cap_left != 0) begin
                rd_data  <= dq_in;
                rd_valid <= 1'b1;
                rd_tag   <= cap_tag;
                cap_left <= cap_left - 1'b1;
            end

            case (st)
                S_INIT: if (t >= INIT_CYC) begin
                    cmd <= C_PRE; sdram_a[10] <= 1'b1; t <= 0; st <= S_IPRE;
                end else t <= t + 1'b1;
                S_IPRE: if (t >= T_RP) begin cmd <= C_REF; t <= 0; st <= S_IREF1; end
                        else t <= t + 1'b1;
                S_IREF1: if (t >= T_RFC) begin cmd <= C_REF; t <= 0; st <= S_IREF2; end
                         else t <= t + 1'b1;
                S_IREF2: if (t >= T_RFC) begin
                    cmd <= C_MRS; sdram_ba <= 2'b00;
                    // A9=0 burst write, A6:4 = CL, A3=0 sequential, A2:0=111 full page
                    sdram_a <= {4'b0000, CL[2:0], 1'b0, 3'b111};
                    t <= 0; st <= S_IMRS;
                end else t <= t + 1'b1;
                S_IMRS: if (t >= T_MRD) st <= S_IDLE; else t <= t + 1'b1;

                S_IDLE: begin
                    sdram_dqm <= 4'h0;
                    if (ref_due) begin
                        cmd <= C_REF; ref_due <= 1'b0; t <= T_RFC; st <= S_REF;
                    end else if (cmd_valid) begin
                        r_we <= cmd_we; r_addr <= cmd_addr; r_len <= cmd_len; r_wbe <= cmd_wbe; r_tag <= cmd_tag;
                        cmd <= C_ACT; sdram_ba <= cmd_addr[9:8]; sdram_a <= cmd_addr[20:10];
                        t <= T_RCD - 1; st <= S_ACT;
                    end
                end
                S_REF: if (t == 0) st <= S_IDLE; else t <= t - 1'b1;

                S_ACT: if (t != 0) t <= t - 1'b1;
                else begin
                    sdram_ba <= r_addr[9:8];
                    sdram_a  <= {3'b000, r_addr[7:0]};      // A10=0: no auto-precharge
                    if (r_we) begin
                        cmd <= C_WR; dq_out <= wr_data; dq_oe <= 1'b1; sdram_dqm <= ~r_wbe;
                        wcnt <= 9'd1; st <= S_WR;
                    end else begin
                        cmd <= C_RD; sdram_dqm <= 4'h0;
                        cap_wait <= RD_LAT; cap_left <= r_len; cap_tag <= r_tag;
                        t <= rd_hold - 1'b1; st <= S_RD;
                    end
                end
                // PRECHARGE `len` cycles after READ terminates the full-page burst
                S_RD: if (t != 0) t <= t - 1'b1;
                else begin
                    cmd <= C_PRE; sdram_a[10] <= 1'b0;      // this bank only
                    t <= T_RP - 1; st <= S_PRE;
                end
                S_WR: if (wcnt < r_len) begin
                    dq_out <= wr_data; wcnt <= wcnt + 1'b1;
                end else begin
                    cmd <= C_BST; dq_oe <= 1'b0; sdram_dqm <= 4'hF;
                    t <= T_WR - 1; st <= S_WREC;
                end
                S_WREC: if (t != 0) t <= t - 1'b1;
                else begin
                    cmd <= C_PRE; sdram_a[10] <= 1'b0; t <= T_RP - 1; st <= S_PRE;
                end
                S_PRE: if (t != 0) t <= t - 1'b1; else st <= S_IDLE;
                default: st <= S_IDLE;
            endcase
        end
    end
endmodule
