`default_nettype none
`timescale 1ns/1ps

// Host command interface (command list in tllm_top.sv, protocol and flow
// control in docs/host_link.md). Commands are parsed at
// any time, also while the controller runs (the weight stream 'T' arrives
// during generation). SDRAM access goes through the top-level arbiter.
//
// FPGA -> host messages are 16-bit little endian:
//   0x0000..0x7FFF  generated token id
//   0x8000 | k      ring credit: the chip has consumed k*4096 ring words (k mod 2^14)
//   0xFFFE          end of one run's tokens (speculative mode, 'V 1')
//   0xFFFF          end of generation
//   0xFFFD / 0xFFFC a card segment ('K') is in the ring / ... with CRC errors (SD = 1)
//   0xC000 | m      'Y' data: m (1..64) words follow as 4m raw bytes; no other
//                   message is sent inside such a chunk
// Command replies ('e', 'q', checksums, stats, 'R' data) are raw bytes; the
// host only issues those while nothing is running.
//
// 'P' pos[2] (tree mode, 'V 7'): the position the next run starts at; 0xFFFF
// ends generation (the chip sends 0xFFFF). In tree mode the chip emits every
// batch slot's prediction from the current token on, and the host decides.
//
// 'Y' addr[3] n[3] reads like 'R', but in the background: the command returns
// at once and the words follow in framed chunks, interleaved with the running
// pass's messages, while the stream goes on (long-context mode reads the last
// run's K/V during the next run, docs/long_context.md). One read at a time:
// the host sends the next 'R' / 'Y' / 'C' after the last word has arrived, and
// no command with a raw reply while a 'Y' is in progress.
//
// SD = 1 adds the microSD commands (docs/microsd.md; the reader is
// hw/rtl/io/sd_reader.sv):
//   'F' f[6]       the 48-bit command frame (little endian, CRC7 included) for X / K
//   'X' r[1]       send it; reply the last 48 bits of an r-bit response (6 bytes, LSB first)
//   'J' d[1] w[1]  SD clock half-period d system clocks; w: 4 data lines
//   'K' m[1] n[3]  like 'T', but the payload is read from the card: the frame
//                  is a CMD18 at the segment's first block; then 0xFFFD (or 0xFFFC)
module host_if #(
    parameter integer SD = 0
) (
    input  wire        clk,
    input  wire        rst,
    input  wire [7:0]  rxd,
    input  wire        rxv,

    output reg  [7:0]  tx_d,
    output reg         tx_v,
    input  wire        tx_room,

    input  wire        running,
    input  wire        tok_valid,
    input  wire [15:0] tok_out,
    input  wire        credit_valid,
    input  wire [15:0] credit_msg,
    output reg         run_start,
    output reg  [15:0] run_plen,
    output reg  [15:0] run_ngen,
    input  wire [127:0] stats,

    output reg  [3:0]  im_we,            // lane write enables (32-bit lanes of an instruction)
    output reg  [9:0]  im_waddr,
    output reg  [31:0] im_wdata,
    output reg         pr_we,
    output reg  [9:0]  pr_waddr,
    output reg  [15:0] pr_wdata,

    // speculative verification ('V' bit 0); bit 1: also before every prefill
    // run (long-context mode: the host loads each run's program and reads back
    // its K/V in between)
    output reg         spec_en,
    output reg         spec_all,
    // tree verification ('V' bit 2 with bits 0-1, docs/speculative.md): the
    // chip reports every slot's prediction and starts each run at run_pos ('P')
    output reg         tree_en,
    output reg  [15:0] run_pos,
    output reg         dr_we,
    output reg  [3:0]  dr_waddr,
    output reg  [15:0] dr_wdata,
    output reg         dr_valid,
    output reg  [3:0]  dr_nd,

    // microSD reader control (SD = 1)
    output reg  [7:0]  sd_div,
    output reg         sd_wide,
    output reg         sd_cmd_go,
    output reg         sd_rd_go,
    output reg  [47:0] sd_frame,
    output reg  [7:0]  sd_rlen,
    output wire        sd_stop,
    output wire        sd_hold,
    input  wire [47:0] sd_resp,
    input  wire        sd_cmd_done,
    input  wire        sd_rd_done,
    input  wire [7:0]  sd_byte_d,
    input  wire        sd_byte_v,
    input  wire [7:0]  sd_crc_err,

    // ring configuration / fill level
    output reg  [20:0] ring_base,
    output reg  [4:0]  ring_lg,
    output reg         ring_reset,
    output reg  [31:0] ring_written,     // words written into the ring since 'Q'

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
    output wire        busy
);
    localparam H_CMD = 4'd0, H_ARGS = 4'd1, H_WDATA = 4'd2, H_IMEM = 4'd3, H_PROMPT = 4'd4,
               H_SUM = 4'd6, H_RD = 4'd7, H_WDRAIN = 4'd9, H_TDATA = 4'd10,
               H_DRAFT = 4'd11, H_XWAIT = 4'd12, H_KDATA = 4'd13, H_KWAIT = 4'd14;
    reg [3:0]   hs;
    reg [7:0]   hcmd;
    reg [2:0]   hai, nargs;
    reg [47:0]  hargs;
    reg [31:0]  acc;
    reg [3:0]   bi;
    reg [23:0]  left;
    reg         tmode;                   // 'T': 0 raw words, 1 base-3 ternary

    // ---- replies (raw bytes) ----
    reg [63:0]  rep;
    reg         stats_pend;
    reg [4:0]   rep_n;
    // ---- 16-bit messages: tokens + credits ----
    reg  [15:0] mq_d; reg mq_v; wire [15:0] mq_q; wire mq_qv; reg mq_pop;
    fifo_fwft #(.W(16), .AW(4)) u_mq (.clk(clk), .rst(rst), .wdata(mq_d), .wvalid(mq_v), .wready(),
        .rdata(mq_q), .rvalid(mq_qv), .rready(mq_pop), .count());
    reg         msg_hi_pend;
    reg  [7:0]  msg_hi;
    reg         cr_pend;                 // a credit that collided with a token
    reg  [15:0] cr_msg;

    // ---- word FIFO -> SDRAM bursts (W and T) ----
    reg  [31:0] wf_d; reg wf_v; wire wf_r; wire wf_qv; wire [10:0] wf_cnt;
    fifo_fwft #(.W(32), .AW(9)) u_wf (.clk(clk), .rst(rst), .wdata(wf_d), .wvalid(wf_v), .wready(wf_r),
        .rdata(sd_wdata), .rvalid(wf_qv), .rready(sd_wreq), .count(wf_cnt));
    reg [20:0] w_addr;
    reg [23:0] w_left;                   // words of the current W/T not yet issued
    // w_left changes in one place per cycle (at the end of the clocked block):
    // minus a burst issued this cycle plus a T/K command's words, or set by W.
    // Separate assignments lost the burst when a T command's last argument
    // byte arrived in the cycle a burst was issued (seen with 'Y' traffic).
    reg [23:0] w_inc;                    // (blocking temporaries, per cycle)
    reg        w_set;
    reg [23:0] w_setv;
    reg        w_ring;                   // current writes go to the ring
    wire [20:0] ring_mask = (21'd1 << ring_lg) - 21'd1;
    wire [20:0] w_a = w_ring ? (ring_base + (ring_written[20:0] & ring_mask)) : w_addr;
    wire [8:0] w_room  = 9'd256 - {1'b0, w_a[7:0]};
    wire [8:0] w_burst = (w_left < {15'd0, w_room}) ? w_left[8:0] : w_room;
    reg        w_issued;                 // a write burst is waiting for the arbiter
    reg [8:0]  w_issued_len;
    // FIFO words already promised to issued-but-not-finished bursts: a new
    // burst may only use what is left over (else the FIFO underflows when the
    // in-flight burst drains it first)
    reg [10:0] w_reserved;
    wire       w_pop = sd_wreq;
    assign busy = (w_left != 0) || sd_valid;

    // ---- 'K': a card segment, read into the ring like a 'T' payload ----
    reg         k_msg_pend;
    reg  [15:0] k_msg;
    reg  [7:0]  k_err0;                  // CRC error count when the segment started
    assign sd_hold = (wf_cnt > 11'd384); // word FIFO nearly full: stop the card between blocks
    assign sd_stop = (hs == H_KWAIT);    // the segment is complete: end the read after this block
    // payload bytes: from the UART for 'T', from the card for 'K'
    wire        pb_v = (hs == H_TDATA) ? rxv : (SD != 0 && hs == H_KDATA) ? sd_byte_v : 1'b0;
    wire [7:0]  pb_d = (SD != 0 && hs == H_KDATA) ? sd_byte_d : rxd;

    // ---- ternary unpacker for 'T' mode 1 ----
    reg  [7:0] tb_d; reg tb_v;
    wire [31:0] tu_w; wire tu_v;
    tern_unpack u_tu (.clk(clk), .rst(rst || ring_reset), .in_byte(tb_d), .in_valid(tb_v),
        .out_word(tu_w), .out_valid(tu_v));

    // ---- C / R / Y reads ----
    reg [20:0] r_addr;
    reg [23:0] r_issue, r_get;
    reg [31:0] h_sum, h_xor;
    wire [8:0] r_room  = 9'd256 - {1'b0, r_addr[7:0]};
    wire [8:0] r_burst = (r_issue < {15'd0, r_room}) ? r_issue[8:0] : r_room;
    wire       reading = (hs == H_SUM) || (hs == H_RD);
    // R and Y share one engine: a word at a time from SDRAM into `rep`, the
    // next once its 4 bytes are out. R: the command FSM waits in H_RD. Y: the
    // engine works while y_cb (bytes of the current chunk not yet sent) != 0;
    // between chunks the TX sends pending messages, then the next header.
    reg        y_on;                     // the read in progress is a 'Y'
    reg        rd_wait;                  // a word requested, not back yet
    reg [8:0]  y_cb;
    wire [7:0] y_m = (r_get < 24'd64) ? {2'b00, r_get[5:0]} : 8'd64;   // words in the next chunk
    wire       rd_fetch = !sd_valid && !rd_wait && rep_n == 0 && r_get != 0 &&
                          ((hs == H_RD) || (y_on && y_cb != 0));
    // a write burst goes out when the engine does not need the port this cycle
    wire       w_go = !sd_valid && !rd_fetch && w_left != 0 && !reading &&
                      (wf_cnt >= {2'b0, w_burst} + {2'b0, w_reserved});

    always @(posedge clk) begin
        w_inc = 24'd0; w_set = 1'b0; w_setv = 24'd0;
        tx_v <= 1'b0; wf_v <= 1'b0; im_we <= 4'd0; pr_we <= 1'b0; run_start <= 1'b0;
        mq_v <= 1'b0; mq_pop <= 1'b0; tb_v <= 1'b0; ring_reset <= 1'b0; dr_we <= 1'b0; dr_valid <= 1'b0;
        sd_cmd_go <= 1'b0; sd_rd_go <= 1'b0;
        if (rst) begin
            hs <= H_CMD; rep_n <= 0; msg_hi_pend <= 1'b0; cr_pend <= 1'b0; sd_valid <= 1'b0; stats_pend <= 1'b0;
            w_left <= 0; w_issued <= 1'b0; ring_written <= 0; ring_base <= 21'd0; ring_lg <= 5'd8;
            w_reserved <= 11'd0; spec_en <= 1'b0; spec_all <= 1'b0; tree_en <= 1'b0; run_pos <= 16'd0;
            k_msg_pend <= 1'b0; sd_div <= 8'd68; sd_wide <= 1'b0;
            y_on <= 1'b0; rd_wait <= 1'b0; y_cb <= 9'd0; r_get <= 24'd0;
        end else begin
            // ---------------- messages in ----------------
            if (tok_valid) begin
                mq_d <= tok_out; mq_v <= 1'b1;
                if (credit_valid) begin cr_pend <= 1'b1; cr_msg <= credit_msg; end
            end else if (credit_valid) begin mq_d <= credit_msg; mq_v <= 1'b1; end
            else if (cr_pend) begin mq_d <= cr_msg; mq_v <= 1'b1; cr_pend <= 1'b0; end
            else if (k_msg_pend) begin mq_d <= k_msg; mq_v <= 1'b1; k_msg_pend <= 1'b0; end
            // ---------------- TX: a Y chunk, else messages, else replies ----------------
            if (msg_hi_pend) begin
                if (tx_room) begin tx_d <= msg_hi; tx_v <= 1'b1; msg_hi_pend <= 1'b0; end
            end else if (y_cb != 0) begin                    // inside a Y chunk: its bytes only
                if (rep_n != 0 && tx_room) begin
                    tx_d <= rep[7:0]; tx_v <= 1'b1; rep <= rep >> 8; rep_n <= rep_n - 1'b1;
                    y_cb <= y_cb - 1'b1;
                end
            end else if (mq_qv && !mq_pop && tx_room) begin
                tx_d <= mq_q[7:0]; tx_v <= 1'b1; msg_hi <= mq_q[15:8]; msg_hi_pend <= 1'b1; mq_pop <= 1'b1;
            end else if (y_on && r_get != 0 && rep_n == 0 && !rd_wait && tx_room) begin
                // the next Y chunk's header: 0xC000 | m, low byte first
                tx_d <= y_m; tx_v <= 1'b1; msg_hi <= 8'hC0; msg_hi_pend <= 1'b1; y_cb <= {y_m[6:0], 2'b00};
            end else if (rep_n != 0 && tx_room) begin
                tx_d <= rep[7:0]; tx_v <= 1'b1; rep <= rep >> 8; rep_n <= rep_n - 1'b1;
            end else if (rep_n == 0 && stats_pend) begin
                rep <= stats[127:64]; rep_n <= 5'd8; stats_pend <= 1'b0;   // second half of 'S'
            end
            // ---------------- SDRAM: write bursts (W, T), R/Y words, C bursts ----------------
            if (sd_valid && sd_ready) begin
                sd_valid <= 1'b0;
                if (w_issued) begin
                    // counted only once the controller has taken the write, so a
                    // ring reader never sees words that are not in SDRAM yet
                    w_issued <= 1'b0;
                    if (w_ring) ring_written <= ring_written + w_issued_len;
                    else w_addr <= w_addr + w_issued_len;
                end
            end else if (rd_fetch) begin
                sd_valid <= 1'b1; sd_we <= 1'b0; sd_addr <= r_addr; sd_len <= 9'd1;
                r_addr <= r_addr + 1'b1; rd_wait <= 1'b1;
            end else if (w_go) begin
                sd_valid <= 1'b1; sd_we <= 1'b1; sd_addr <= w_a; sd_len <= w_burst;
                w_issued <= 1'b1; w_issued_len <= w_burst;
            end
            if (sd_rvalid && rd_wait) begin                  // an R / Y word: out through `rep`
                rep <= {32'd0, sd_rdata}; rep_n <= 5'd4; r_get <= r_get - 1'b1; rd_wait <= 1'b0;
            end
            // reservation bookkeeping: + burst at issue, -1 per word the controller pops
            if (!rst) begin
                if (w_go)
                    w_reserved <= w_reserved + {2'b0, w_burst} - {10'd0, w_pop};
                else
                    w_reserved <= w_reserved - {10'd0, w_pop};
            end
            // ternary words into the FIFO
            if (tu_v) begin wf_d <= tu_w; wf_v <= 1'b1; end
            // ---------------- command FSM ----------------
            case (hs)
                H_CMD: if (rxv) begin
                    hcmd <= rxd; hai <= 0; bi <= 0; acc <= 0;
                    case (rxd)
                        "E": begin rep <= {56'd0, 8'h65}; rep_n <= 5'd1; end
                        "S": begin rep <= stats[63:0]; rep_n <= 5'd8; stats_pend <= 1'b1; end
                        "W", "C", "R", "Y": begin nargs <= 3'd6; hs <= H_ARGS; end
                        "T", "Q", "G": begin nargs <= 3'd4; hs <= H_ARGS; end
                        "I", "P": begin nargs <= 3'd2; hs <= H_ARGS; end
                        "V", "D": begin nargs <= 3'd1; hs <= H_ARGS; end
                        "F": if (SD != 0) begin nargs <= 3'd6; hs <= H_ARGS; end
                        "X": if (SD != 0) begin nargs <= 3'd1; hs <= H_ARGS; end
                        "J": if (SD != 0) begin nargs <= 3'd2; hs <= H_ARGS; end
                        "K": if (SD != 0) begin nargs <= 3'd4; hs <= H_ARGS; end
                        default: ;
                    endcase
                end
                H_ARGS: if (rxv) begin
                    hargs <= {rxd, hargs[47:8]};
                    hai <= hai + 1'b1;
                    if (hai == nargs - 1'b1) begin
                        // the full argument bytes are {rxd, hargs[47:8]}, oldest byte lowest,
                        // occupying the top 8*nargs bits
                        case (hcmd)
                            "W": begin
                                w_addr <= hargs[28:8]; w_ring <= 1'b0;
                                w_set = 1'b1; w_setv = {rxd, hargs[47:32]}; left <= {rxd, hargs[47:32]};
                                hs     <= ({rxd, hargs[47:32]} == 0) ? H_CMD : H_WDATA;
                            end
                            "C", "R", "Y": begin
                                r_addr  <= hargs[28:8];
                                r_issue <= {rxd, hargs[47:32]};
                                r_get   <= {rxd, hargs[47:32]};
                                h_sum <= 0; h_xor <= 0;
                                y_on <= (hcmd == "Y");
                                hs <= (hcmd == "C") ? H_WDRAIN : (hcmd == "R") ? H_RD : H_CMD;
                            end
                            "F": if (SD != 0) begin sd_frame <= {rxd, hargs[47:8]}; hs <= H_CMD; end
                            "X": if (SD != 0) begin sd_rlen <= rxd; sd_cmd_go <= 1'b1; hs <= H_XWAIT; end
                            "J": if (SD != 0) begin
                                sd_div <= hargs[47:40]; sd_wide <= rxd[0];
                                rep <= {56'd0, 8'h6A}; rep_n <= 5'd1; hs <= H_CMD;      // 'j'
                            end
                            "T", "K": begin
                                // mode[1] n[3]: mode 0 n = ring words (4n bytes follow);
                                // mode 1 n = 16-byte base-3 groups (5n ring words).
                                // 'K': the bytes come from the card (a CMD18 at sd_frame)
                                if (SD != 0 && hcmd == "K") begin
                                    sd_rd_go <= 1'b1; k_err0 <= sd_crc_err;
                                end
                                tmode  <= hargs[24];
                                w_ring <= 1'b1;
                                // add to (not replace) what earlier T commands still have to
                                // write: their words may still be in the FIFO / unpacker
                                w_inc = hargs[24] ? ({rxd, hargs[47:32]} << 2) + {rxd, hargs[47:32]} : {rxd, hargs[47:32]};
                                left   <= hargs[24] ? ({rxd, hargs[47:32]} << 4) : {rxd, hargs[47:32]};
                                hs     <= ({rxd, hargs[47:32]} == 0) ? H_CMD :
                                          (SD != 0 && hcmd == "K") ? H_KDATA : H_TDATA;
                            end
                            "Q": begin
                                // base[3] (word address, 256-aligned) lg[1]: ring = 2^lg words
                                ring_base <= hargs[44:24]; ring_lg <= rxd[4:0];
                                ring_written <= 0; ring_reset <= 1'b1;
                                rep <= {56'd0, 8'h71}; rep_n <= 5'd1;           // 'q'
                                hs <= H_CMD;
                            end
                            "V": begin                                     // speculative mode on/off
                                spec_en <= rxd[0]; spec_all <= rxd[0] & rxd[1]; tree_en <= rxd[0] & rxd[1] & rxd[2];
                                rep <= {56'd0, 8'h76}; rep_n <= 5'd1; hs <= H_CMD;
                            end
                            "D": begin                                     // n drafts follow (2 bytes each)
                                dr_nd <= rxd[3:0]; left <= {20'd0, rxd[3:0]}; dr_waddr <= 4'd15;
                                if (rxd[3:0] == 0) begin dr_valid <= 1'b1; hs <= H_CMD; end
                                else hs <= H_DRAFT;
                            end
                            "P": begin run_pos <= {rxd, hargs[47:40]}; hs <= H_CMD; end   // the next run's position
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
                    acc <= {rxd, acc[31:8]};
                    bi <= bi + 1'b1;
                    if (bi[1:0] == 2'd3) begin
                        wf_d <= {rxd, acc[31:8]}; wf_v <= 1'b1;
                        left <= left - 1'b1;
                        if (left == 1) hs <= H_CMD;
                    end
                end
                // 'T' / 'K' payload: raw words, or base-3 bytes through the unpacker
                H_TDATA, H_KDATA: if (pb_v) begin
                    if (tmode) begin
                        tb_d <= pb_d; tb_v <= 1'b1;
                        left <= left - 1'b1;
                        if (left == 1) hs <= (hs == H_KDATA) ? H_KWAIT : H_CMD;
                    end else begin
                        acc <= {pb_d, acc[31:8]};
                        bi <= bi + 1'b1;
                        if (bi[1:0] == 2'd3) begin
                            wf_d <= {pb_d, acc[31:8]}; wf_v <= 1'b1;
                            left <= left - 1'b1;
                            if (left == 1) hs <= (hs == H_KDATA) ? H_KWAIT : H_CMD;
                        end
                    end
                end
                // the card finishes its block and the stop command, then the message
                H_KWAIT: if (sd_rd_done) begin
                    k_msg <= (sd_crc_err != k_err0) ? 16'hFFFC : 16'hFFFD; k_msg_pend <= 1'b1; hs <= H_CMD;
                end
                // 'X': the response, 6 bytes LSB first
                H_XWAIT: if (sd_cmd_done) begin rep <= {16'd0, sd_resp}; rep_n <= 5'd6; hs <= H_CMD; end
                // instruction bytes, little endian: 4 lanes of 32 bits
                H_DRAFT: if (rxv) begin
                    acc <= {rxd, acc[31:8]};
                    bi <= bi + 1'b1;
                    if (bi[0]) begin
                        dr_we <= 1'b1; dr_waddr <= dr_waddr + 1'b1; dr_wdata <= {rxd, acc[31:24]};
                        left <= left - 1'b1;
                        if (left == 1) begin dr_valid <= 1'b1; hs <= H_CMD; end
                    end
                end
                H_IMEM: if (rxv) begin
                    acc <= {rxd, acc[31:8]};
                    bi <= bi + 1'b1;
                    if (bi[1:0] == 2'd3) begin
                        im_we <= 4'b0001 << bi[3:2]; im_wdata <= {rxd, acc[31:8]};
                        if (bi[3:2] == 2'd0) im_waddr <= im_waddr + 1'b1;
                    end
                    if (bi == 4'd15) begin
                        left <= left - 1'b1;
                        if (left == 1) hs <= H_CMD;
                    end
                end
                H_PROMPT: if (rxv) begin
                    acc <= {rxd, acc[31:8]};
                    bi <= bi + 1'b1;
                    if (bi[0]) begin
                        pr_we <= 1'b1; pr_waddr <= pr_waddr + 1'b1; pr_wdata <= {rxd, acc[31:24]};
                        left <= left - 1'b1;
                        if (left == 1) hs <= H_WDRAIN;
                    end
                end
                // pending W writes land before a checksum / a run starts
                H_WDRAIN: if ((w_left == 0 || w_ring) && !sd_valid) begin
                    if (hcmd == "G") begin run_start <= 1'b1; hs <= H_CMD; end
                    else hs <= H_SUM;
                end
                H_SUM: begin
                    if (sd_rvalid && !rd_wait) begin
                        h_sum <= h_sum + sd_rdata; h_xor <= h_xor ^ sd_rdata;
                        r_get <= r_get - 1'b1;
                        if (r_get == 1) begin
                            rep <= {h_xor ^ sd_rdata, h_sum + sd_rdata}; rep_n <= 5'd8; hs <= H_CMD;
                        end
                    end
                    if (r_issue != 0 && !sd_valid && !rd_wait) begin
                        sd_valid <= 1'b1; sd_we <= 1'b0; sd_addr <= r_addr; sd_len <= r_burst;
                        r_addr <= r_addr + r_burst; r_issue <= r_issue - r_burst;
                    end
                    if (r_get == 0) hs <= H_CMD;
                end
                H_RD: if (r_get == 0) hs <= H_CMD;              // the engine sends the words
                default: hs <= H_CMD;
            endcase
            // the one update of w_left (see its declaration); W replaces it, as it
            // always did (an upload starts with nothing left to write)
            w_left <= w_set ? w_setv : w_left - (w_go ? {15'd0, w_burst} : 24'd0) + w_inc;
        end
    end
endmodule
