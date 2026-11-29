`default_nettype none
`timescale 1ns/1ps

// Host command interface (see tllm_top.sv for the protocol). Owns the SDRAM
// while the controller is idle.
module host_if (
    input  wire        clk,
    input  wire        rst,
    input  wire [7:0]  rxd,
    input  wire        rxv,

    // TX byte stream (into a FIFO)
    output reg  [7:0]  tx_d,
    output reg         tx_v,
    input  wire        tx_room,        // FIFO has space for >= 1 byte

    // controller
    input  wire        running,
    input  wire        tok_valid,
    input  wire [15:0] tok_out,
    output reg         run_start,
    output reg  [15:0] run_plen,
    output reg  [15:0] run_ngen,
    input  wire [127:0] stats,

    output reg         im_we,
    output reg  [9:0]  im_waddr,
    output reg  [127:0] im_wdata,
    output reg         pr_we,
    output reg  [9:0]  pr_waddr,
    output reg  [15:0] pr_wdata,

    // SDRAM client
    output reg         sd_valid,
    input  wire        sd_ready,
    output reg         sd_we,
    output reg  [20:0] sd_addr,
    output reg  [8:0]  sd_len,
    input  wire        sd_rvalid,
    input  wire [31:0] sd_rdata,
    input  wire        sd_wreq,
    output wire [31:0] sd_wdata,
    output wire        busy             // a W is still draining into SDRAM
);
    localparam H_CMD = 4'd0, H_ARGS = 4'd1, H_WDATA = 4'd2, H_IMEM = 4'd3, H_PROMPT = 4'd4,
               H_RUN = 4'd5, H_SUM = 4'd6, H_RD = 4'd7, H_RDWAIT = 4'd8, H_WDRAIN = 4'd9;
    reg [3:0]   hs;
    reg [7:0]   hcmd;
    reg [2:0]   hai, nargs;
    reg [47:0]  hargs;
    reg [127:0] acc;
    reg [3:0]   bi;
    reg [23:0]  left;               // bytes/words/instructions/tokens still expected

    // ---- reply shift register (lowest byte first) ----
    reg [127:0] rep;
    reg [4:0]   rep_n;
    reg         tok_hi_pend;
    reg [7:0]   tok_hi;

    // ---- W: word FIFO -> SDRAM bursts ----
    reg  [31:0] wf_d; reg wf_v; wire wf_r; wire wf_qv; wire [10:0] wf_cnt;
    fifo_fwft #(.W(32), .AW(9)) u_wf (.clk(clk), .rst(rst), .wdata(wf_d), .wvalid(wf_v), .wready(wf_r),
        .rdata(sd_wdata), .rvalid(wf_qv), .rready(sd_wreq), .count(wf_cnt));
    reg [20:0] w_addr;
    reg [23:0] w_left;
    wire [8:0] w_room  = 9'd256 - {1'b0, w_addr[7:0]};
    wire [8:0] w_burst = (w_left < {15'd0, w_room}) ? w_left[8:0] : w_room;
    assign busy = (w_left != 0) || sd_valid;

    // ---- C / R: reads ----
    reg [20:0] r_addr;
    reg [23:0] r_issue, r_get;
    reg [31:0] h_sum, h_xor;
    wire [8:0] r_room  = 9'd256 - {1'b0, r_addr[7:0]};
    wire [8:0] r_burst = (r_issue < {15'd0, r_room}) ? r_issue[8:0] : r_room;
    reg [31:0] rd_word;

    always @(posedge clk) begin
        tx_v <= 1'b0; wf_v <= 1'b0; im_we <= 1'b0; pr_we <= 1'b0; run_start <= 1'b0;
        if (sd_valid && sd_ready) sd_valid <= 1'b0;
        if (rst) begin
            hs <= H_CMD; rep_n <= 0; tok_hi_pend <= 1'b0; sd_valid <= 1'b0; w_left <= 0;
        end else begin
            // ---------------- TX ----------------
            if (tok_valid && !tok_hi_pend) begin
                tx_d <= tok_out[7:0]; tx_v <= 1'b1; tok_hi <= tok_out[15:8]; tok_hi_pend <= 1'b1;
            end else if (tok_hi_pend && tx_room) begin
                tx_d <= tok_hi; tx_v <= 1'b1; tok_hi_pend <= 1'b0;
            end else if (rep_n != 0 && tx_room) begin
                tx_d <= rep[7:0]; tx_v <= 1'b1; rep <= rep >> 8; rep_n <= rep_n - 1'b1;
            end
            // ---------------- SDRAM write bursts (W) ----------------
            if (!running && w_left != 0 && !sd_valid && sd_ready && hs != H_SUM && hs != H_RD && hs != H_RDWAIT) begin
                if (wf_cnt >= {2'b0, w_burst}) begin
                    sd_valid <= 1'b1; sd_we <= 1'b1; sd_addr <= w_addr; sd_len <= w_burst;
                    w_addr <= w_addr + w_burst; w_left <= w_left - w_burst;
                end
            end
            // ---------------- command FSM ----------------
            case (hs)
                H_CMD: if (rxv) begin
                    hcmd <= rxd; hai <= 0; bi <= 0; acc <= 0;
                    case (rxd)
                        "E": begin rep <= {120'd0, 8'h65}; rep_n <= 5'd1; end
                        "S": begin rep <= stats; rep_n <= 5'd16; end
                        "W", "C", "R": begin nargs <= 3'd6; hs <= H_ARGS; end
                        "I": begin nargs <= 3'd2; hs <= H_ARGS; end
                        "G": begin nargs <= 3'd4; hs <= H_ARGS; end
                        default: ;
                    endcase
                end
                H_ARGS: if (rxv) begin
                    hargs <= {rxd, hargs[47:8]};
                    hai <= hai + 1'b1;
                    if (hai == nargs - 1'b1) begin
                        // hargs after this byte = {rxd, hargs[47:8]} shifted down by (6 - nargs) bytes
                        case (hcmd)
                            "W": begin
                                w_addr <= hargs[28:8];            // bytes 0..2 = hargs[31:8]
                                w_left <= {rxd, hargs[47:32]};
                                left   <= {rxd, hargs[47:32]};
                                hs     <= ({rxd, hargs[47:32]} == 0) ? H_CMD : H_WDATA;
                            end
                            "C", "R": begin
                                r_addr  <= hargs[28:8];
                                r_issue <= {rxd, hargs[47:32]};
                                r_get   <= {rxd, hargs[47:32]};
                                h_sum <= 0; h_xor <= 0;
                                hs <= (hcmd == "C") ? H_WDRAIN : H_RD;
                            end
                            "I": begin
                                left <= {8'd0, rxd, hargs[47:40]}; im_waddr <= 10'h3FF;
                                hs <= ({rxd, hargs[47:40]} == 0) ? H_CMD : H_IMEM;
                            end
                            "G": begin
                                run_plen <= hargs[39:24];
                                run_ngen <= {rxd, hargs[47:40]};
                                left <= {8'd0, hargs[39:24]}; pr_waddr <= 10'h3FF;
                                hs <= H_PROMPT;
                            end
                            default: hs <= H_CMD;
                        endcase
                    end
                end
                H_WDATA: if (rxv) begin
                    acc <= {rxd, acc[127:8]};
                    bi <= bi + 1'b1;
                    if (bi[1:0] == 2'd3) begin
                        wf_d <= {rxd, acc[127:104]}; wf_v <= 1'b1;
                        left <= left - 1'b1;
                        if (left == 1) hs <= H_CMD;
                    end
                end
                H_IMEM: if (rxv) begin
                    acc <= {rxd, acc[127:8]};
                    bi <= bi + 1'b1;
                    if (bi == 4'd15) begin
                        im_we <= 1'b1; im_waddr <= im_waddr + 1'b1; im_wdata <= {rxd, acc[127:8]};
                        left <= left - 1'b1;
                        if (left == 1) hs <= H_CMD;
                    end
                end
                H_PROMPT: if (rxv) begin
                    acc <= {rxd, acc[127:8]};
                    bi <= bi + 1'b1;
                    if (bi[0]) begin
                        pr_we <= 1'b1; pr_waddr <= pr_waddr + 1'b1; pr_wdata <= {rxd, acc[127:120]};
                        left <= left - 1'b1;
                        if (left == 1) hs <= H_WDRAIN;
                    end
                end
                // wait until pending W writes have landed before reading / running
                H_WDRAIN: if (w_left == 0 && !sd_valid && sd_ready) begin
                    if (hcmd == "G") begin run_start <= 1'b1; hs <= H_RUN; end
                    else hs <= H_SUM;
                end
                H_RUN: if (!run_start && !running) hs <= H_CMD;
                // C: page-split read bursts, sum + xor
                H_SUM: begin
                    if (sd_rvalid) begin
                        h_sum <= h_sum + sd_rdata; h_xor <= h_xor ^ sd_rdata;
                        r_get <= r_get - 1'b1;
                        if (r_get == 1) begin
                            rep <= {64'd0, h_xor ^ sd_rdata, h_sum + sd_rdata}; rep_n <= 5'd8; hs <= H_CMD;
                        end
                    end
                    if (r_issue != 0 && !sd_valid && sd_ready) begin
                        sd_valid <= 1'b1; sd_we <= 1'b0; sd_addr <= r_addr; sd_len <= r_burst;
                        r_addr <= r_addr + r_burst; r_issue <= r_issue - r_burst;
                    end
                    if (r_get == 0) hs <= H_CMD;
                end
                // R: one word at a time, wait for the reply to drain
                H_RD: if (r_get == 0) hs <= H_CMD;
                    else if (rep_n == 0 && !sd_valid && sd_ready) begin
                        sd_valid <= 1'b1; sd_we <= 1'b0; sd_addr <= r_addr; sd_len <= 9'd1;
                        r_addr <= r_addr + 1'b1; hs <= H_RDWAIT;
                    end
                H_RDWAIT: if (sd_rvalid) begin
                    rep <= {96'd0, sd_rdata}; rep_n <= 5'd4; r_get <= r_get - 1'b1; hs <= H_RD;
                end
                default: hs <= H_CMD;
            endcase
        end
    end
endmodule
