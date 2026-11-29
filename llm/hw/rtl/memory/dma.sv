`default_nettype none
`timescale 1ns/1ps
`include "fp32_lat.svh"

// ============================================================================
// DMA engine (modes as in tllm/isa.py):
//   LOAD    scratch[local+i] = sdram[addr+i]                 (page-split bursts)
//   STORE   sdram[addr+i] = scratch[local+i]                 (single-word writes)
//   DEQ     row = [fp32 scale][packed I8/I4]; scratch[local+i] = fmul(itof(w_i), scale)
//   XROW    sdram[addr] = sreg; sdram[addr+1+k] = XBUF bytes local+4k..+3 (4k < n)
//   SCATTER byte lane (POS&3) of sdram[addr + i*stride + (POS>>2)] = XBUF[local+i]
//   SREG    sdram[addr] = sreg
// `addr` arrives already resolved (base + POS*pstride + TOK*tstride).
// Everything except LOAD is single-word SDRAM traffic: these modes move tens
// to hundreds of words per token, LOAD moves norm weights / RoPE rows.
// ============================================================================
module dma (
    input  wire        clk,
    input  wire        rst,
    input  wire        start,
    input  wire [3:0]  mode,
    input  wire [20:0] addr,
    input  wire [13:0] local_,
    input  wire [13:0] n,
    input  wire [15:0] stride,
    input  wire [1:0]  fmt,
    input  wire [31:0] sval,
    input  wire [15:0] pos,
    input  wire        ring,             // LOAD / DEQ read the weight ring instead of addr
    input  wire [20:0] ring_pos,
    input  wire [23:0] ring_avail,
    output reg         ring_adv,
    output reg  [8:0]  ring_adv_len,
    output reg         busy,
    output reg         done,

    output reg         sd_valid,
    input  wire        sd_ready,         // command accepted (handshake)
    input  wire        sd_idle,          // controller idle (no command in progress)
    output reg         sd_we,
    output reg  [20:0] sd_addr,
    output reg  [8:0]  sd_len,
    output reg  [3:0]  sd_wbe,
    input  wire        sd_rvalid,
    input  wire [31:0] sd_rdata,
    input  wire        sd_wreq,
    output reg  [31:0] sd_wdata,

    output reg         sp_we,
    output reg  [12:0] sp_waddr,
    output reg  [31:0] sp_wdata,
    output wire [12:0] sp_raddr,
    input  wire [31:0] sp_rdata,

    output wire [9:0]  xb_raddr,
    input  wire [127:0] xb_rdata,

    // DEQ runs on the MXU's post pipeline (mxu.aux_*)
    output reg         aux_v,
    output reg  [31:0] aux_q,
    output reg  [31:0] aux_scale,
    output reg  [12:0] aux_idx,
    input  wire        aux_out_v,
    input  wire [31:0] aux_out_y,
    input  wire [12:0] aux_out_idx
);
    localparam LOAD = 4'd0, STORE = 4'd1, DEQ = 4'd2, XROW = 4'd3, SCATTER = 4'd4, SREG = 4'd5;

    reg [3:0]  m;
    reg [20:0] a;          // current SDRAM address
    reg [13:0] loc;        // current local address
    reg [13:0] left;       // items left
    reg [13:0] cnt;        // items done
    reg [15:0] strd;
    reg [1:0]  f;
    reg [31:0] sv;
    reg [1:0]  lane;
    reg        rg;         // this command reads the ring
    reg        hdr_pend;   // DEQ: header not yet read / XROW: header not yet written

    // local read address: scratch word for STORE, XBUF word for XROW/SCATTER
    reg [13:0] rd_loc;
    assign sp_raddr = rd_loc[12:0];
    assign xb_raddr = rd_loc[13:4];

    localparam S_IDLE = 4'd0, S_REQ = 4'd1, S_WAITR = 4'd2, S_RDLOC = 4'd3, S_RDLOC2 = 4'd4,
               S_WR = 4'd5, S_WAITW = 4'd6, S_DEQH = 4'd7, S_DEQW = 4'd8, S_DEQX = 4'd9,
               S_FIN = 4'd10, S_DRAIN = 4'd11;
    reg [3:0]  st;
    reg [8:0]  burst_left;
    reg        wait1;      // the cycle right after our write was accepted
    reg [8:0]  inflight;

    // ---- DEQ: elements go through the MXU post pipeline, results come back ----
    reg [5:0] aux_inflight;
    wire pipe_busy = aux_v || (aux_inflight != 0);
    integer i;
    reg [31:0] wbuf;       // DEQ: current packed word
    wire [7:0]  b8 = wbuf[8*lane[1:0] +: 8];

    // effective read address / burst for LOAD (ring or SDRAM)
    wire [20:0] ra   = rg ? ring_pos : a;
    wire [8:0]  room = 9'd256 - {1'b0, ra[7:0]};
    wire [8:0]  lb   = (left < {5'd0, room}) ? left[8:0] : room;
    always @(posedge clk) begin
        done <= 1'b0;
        sp_we <= 1'b0;
        ring_adv <= 1'b0;
        wait1 <= 1'b0;
        if (sd_valid && sd_ready) begin sd_valid <= 1'b0; wait1 <= 1'b1; end
        // DEQ results come back from the MXU post pipeline and land in scratch
        aux_v <= 1'b0;
        if (aux_out_v) begin sp_we <= 1'b1; sp_waddr <= aux_out_idx; sp_wdata <= aux_out_y; end
        aux_inflight <= aux_inflight + {5'd0, aux_v} - {5'd0, aux_out_v};
        if (rst) begin
            st <= S_IDLE; busy <= 1'b0; sd_valid <= 1'b0; aux_inflight <= 6'd0;
        end else case (st)
            S_IDLE: if (start) begin
                busy <= 1'b1; m <= mode; a <= addr; loc <= local_; left <= n; cnt <= 0;
                strd <= stride; f <= fmt; sv <= sval; rd_loc <= local_; hdr_pend <= 1'b1;
                rg <= ring && (mode == LOAD || mode == DEQ);
                case (mode)
                    LOAD:    st <= (n == 0) ? S_FIN : S_REQ;
                    STORE:   st <= (n == 0) ? S_FIN : S_RDLOC;
                    DEQ:     st <= S_DEQH;
                    XROW:    begin st <= S_WR; sd_wdata <= sval; left <= (n + 14'd3) >> 2; end
                    SCATTER: begin st <= (n == 0) ? S_FIN : S_RDLOC;
                                   a <= addr + {5'd0, pos[15:2]}; lane <= pos[1:0]; end
                    SREG:    begin st <= S_WR; sd_wdata <= sval; left <= 14'd0; end
                    default: st <= S_FIN;
                endcase
            end
            // ---- LOAD: page-split read bursts straight into scratch ----
            S_REQ: if (!sd_valid && !ring_adv && (!rg || ring_avail >= {15'd0, lb})) begin
                sd_valid <= 1'b1; sd_we <= 1'b0; sd_addr <= ra; sd_wbe <= 4'hF;
                sd_len <= lb; burst_left <= lb;
                ring_adv <= rg; ring_adv_len <= lb;
                st <= S_WAITR;
            end
            S_WAITR: if (sd_rvalid) begin
                sp_we <= 1'b1; sp_waddr <= loc[12:0]; sp_wdata <= sd_rdata;
                loc <= loc + 1'b1; a <= a + 1'b1; left <= left - 1'b1; burst_left <= burst_left - 1'b1;
                if (burst_left == 1) st <= (left == 1) ? S_FIN : S_REQ;
            end
            // ---- read one local word (scratch / XBUF), 1-cycle latency ----
            S_RDLOC: st <= S_RDLOC2;
            S_RDLOC2: begin
                if (m == STORE) sd_wdata <= sp_rdata;
                else if (m == XROW) sd_wdata <= xb_rdata[32*rd_loc[3:2] +: 32];
                else sd_wdata <= {4{xb_rdata[8*rd_loc[3:0] +: 8]}};   // SCATTER: byte in every lane
                st <= S_WR;
            end
            // ---- single-word write ----
            S_WR: if (!sd_valid) begin
                sd_valid <= 1'b1; sd_we <= 1'b1; sd_addr <= a; sd_len <= 9'd1;
                sd_wbe <= (m == SCATTER) ? (4'b0001 << lane) : 4'hF;
                st <= S_WAITW;
            end
            S_WAITW: if (!sd_valid && sd_idle && !wait1) begin   // write taken and finished
                case (m)
                    STORE: begin
                        a <= a + 1'b1; rd_loc <= rd_loc + 1'b1; left <= left - 1'b1;
                        st <= (left == 1) ? S_FIN : S_RDLOC;
                    end
                    XROW: begin
                        // header first, then ceil(n/4) words from XBUF bytes local + 4k
                        a <= a + 1'b1;
                        hdr_pend <= 1'b0;
                        if (!hdr_pend) begin rd_loc <= rd_loc + 14'd4; left <= left - 1'b1; end
                        if ((!hdr_pend && left == 1) || (hdr_pend && left == 0)) st <= S_FIN;
                        else st <= S_RDLOC;
                    end
                    SCATTER: begin
                        a <= a + strd; rd_loc <= rd_loc + 1'b1; left <= left - 1'b1;
                        st <= (left == 1) ? S_FIN : S_RDLOC;
                    end
                    default: st <= S_FIN;                   // SREG
                endcase
            end
            // ---- DEQ: header word, then each packed word expanded lane by lane ----
            S_DEQH: if (!sd_valid && !ring_adv && (!rg || ring_avail != 0)) begin
                sd_valid <= 1'b1; sd_we <= 1'b0; sd_addr <= ra; sd_len <= 9'd1; sd_wbe <= 4'hF;
                ring_adv <= rg; ring_adv_len <= 9'd1;
                st <= S_DEQW;
            end
            S_DEQW: if (sd_rvalid) begin
                a <= a + 1'b1;
                if (hdr_pend) begin                      // the row's scale
                    sv <= sd_rdata; hdr_pend <= 1'b0;
                    st <= (left == 0) ? S_FIN : S_DEQH;
                end else begin
                    wbuf <= sd_rdata; lane <= 2'd0; st <= S_DEQX;
                end
            end
            S_DEQX: begin
                aux_v <= 1'b1;
                aux_idx <= loc[12:0];
                aux_scale <= sv;
                if (f == 2'd0) aux_q <= {{24{b8[7]}}, b8};
                else begin
                    // I4: nibble index = cnt within word (0..7)
                    aux_q <= {{28{wbuf[4*cnt[2:0]+3]}}, wbuf[4*cnt[2:0] +: 4]};
                end
                lane <= lane + 1'b1;
                loc <= loc + 1'b1; cnt <= cnt + 1'b1; left <= left - 1'b1;
                if (left == 1) st <= S_DRAIN;
                else if ((f == 2'd0 && lane == 2'd3) || (f != 2'd0 && cnt[2:0] == 3'd7)) st <= S_DEQH;
            end
            S_DRAIN: if (!pipe_busy) st <= S_FIN;
            S_FIN: begin busy <= 1'b0; done <= 1'b1; st <= S_IDLE; end
            default: st <= S_IDLE;
        endcase
    end
endmodule
