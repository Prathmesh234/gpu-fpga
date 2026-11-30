`default_nettype none
`timescale 1ns/1ps

// ============================================================================
// MXU: y[r] = (sum_j x_q[j] * W_q[r][j]) * row_scale[r] * x_scale
//
// The matrix streams from SDRAM (row-major, rows padded to whole words,
// optional fp32 row-scale header word per row, see docs/architecture.md). One weight
// word per clock is consumed: 4 x I8, 8 x I4 or 16 x T2 weights against the
// matching int8 activations read from XBUF (128 bits per read).
//
// Pipeline per weight word:
//   S0  word arrives (sd_rvalid): issue XBUF read, decode position
//   S1  XBUF data + registered word -> 16 signed (a, w) pairs, column mask
//   S2  16 products (8 DSP multipliers for lanes 0..7, sign muxes for 8..15)
//   S3  16 -> 4 partial sums
//   S4  4 -> 1, accumulate into the row's int32
// At the last word of a row the int32 goes to the post stage (mxu_post):
// itof, x row_scale, x x_scale, then store / accumulate / argmax.
// ============================================================================
module mxu #(
    parameter integer POST_RAW = 0
) (
    input  wire        clk,
    input  wire        rst,

    input  wire        start,
    input  wire [20:0] base,
    input  wire [15:0] rows,
    input  wire [9:0]  rwords,           // weight words per row (no header)
    input  wire [15:0] rstride,          // 0 = contiguous
    input  wire [1:0]  fmt,              // 0 I8, 1 I4, 2 T2
    input  wire        hdr,
    input  wire [31:0] xscale,
    input  wire [31:0] rscale,           // used when hdr = 0
    input  wire [9:0]  xbase,
    input  wire [12:0] out,
    input  wire        argmax,
    input  wire        accum,
    input  wire [13:0] ncols,            // 0 = no column mask
    input  wire        ring,             // read the matrix from the weight ring
    input  wire [20:0] ring_pos,         // SDRAM address of the next ring word
    input  wire [23:0] ring_avail,       // ring words written but not yet consumed
    output reg         ring_adv,         // consumed ring_adv_len words (1-cycle pulse)
    output reg  [8:0]  ring_adv_len,
    output reg         busy,
    output reg         done,
    output reg  [15:0] samp,
    output reg  [31:0] samp_key,         // order-preserving key of the best row's value

    output reg         sd_valid,
    input  wire        sd_ready,
    output reg  [20:0] sd_addr,
    output reg  [8:0]  sd_len,
    input  wire        sd_rvalid,
    input  wire [31:0] sd_rdata,

    output wire [9:0]  xb_raddr,
    input  wire [127:0] xb_rdata,

    output wire        sp_we,
    output wire [12:0] sp_waddr,
    output wire [31:0] sp_wdata,

    // auxiliary use of the post pipeline (DMA DEQ) while the MXU is idle:
    // y = fmul(itof(aux_q), aux_scale), returned with aux_idx
    input  wire        aux_v,
    input  wire [31:0] aux_q,
    input  wire [31:0] aux_scale,
    input  wire [12:0] aux_idx,
    output wire        aux_out_v,
    output wire [31:0] aux_out_y,
    output wire [12:0] aux_out_idx
);
    // ---------------- command registers ----------------
    reg [15:0] c_rows;
    reg [10:0] c_rowlen;                 // rwords + hdr
    reg [9:0]  c_rwords;
    reg [1:0]  c_fmt;
    reg        c_hdr, c_argmax, c_accum;
    reg [31:0] c_xscale, c_rscale;
    reg [9:0]  c_xbase;
    reg [12:0] c_out;
    reg [13:0] c_ncols;
    // column mask: words < mk_word are fully valid, word mk_word has mk_lanes
    // valid lanes, later words none (only when c_ncols != 0)
    reg [9:0]  mk_word;
    reg [4:0]  mk_lanes;

    // ---------------- request generator ----------------
    // contiguous: one segment of rows*rowlen words; strided: one segment per row
    reg        rq_active;
    reg [20:0] rq_addr;                  // next burst address
    reg [20:0] rq_rowbase;
    reg [23:0] rq_seg_left;              // words left in the current segment
    // contiguous reads: rows * rowlen in its own two cycles, register -> multiplier
    // -> register (nextpnr does not time multiplier paths)
    reg [1:0]  rq_mul;                   // 1: product being computed, 2: being loaded
    reg [15:0] rq_mrows;
    reg [10:0] rq_mlen;
    reg [23:0] rq_prod;
    reg [15:0] rq_rows_left;             // segments (rows) left after this one (strided)
    reg        rq_strided;
    reg        rq_ring;
    reg [15:0] rq_stride;
    wire [20:0] rq_a = rq_ring ? ring_pos : rq_addr;
    wire [8:0] page_room = 9'd256 - {1'b0, rq_a[7:0]};
    wire [8:0] burst = (rq_seg_left < page_room) ? rq_seg_left[8:0] : page_room;
    wire       ring_ok = !rq_ring || (ring_avail >= {15'd0, burst});

    always @(posedge clk) begin
        ring_adv <= 1'b0;
        if (rst) begin
            rq_active <= 1'b0; sd_valid <= 1'b0; rq_mul <= 2'd0;
        end else begin
            if (sd_valid && sd_ready) sd_valid <= 1'b0;
            if (start) begin
                rq_active    <= 1'b1;
                rq_addr      <= base;
                rq_rowbase   <= base;
                rq_ring      <= ring;
                rq_strided   <= !ring && (rstride != 0) && (rstride != {5'd0, rwords} + hdr) && (rows > 1);
                rq_stride    <= rstride;
                if (!ring && (rstride != 0) && (rstride != {5'd0, rwords} + hdr) && (rows > 1)) begin
                    rq_seg_left  <= {13'd0, rwords} + hdr;
                    rq_rows_left <= rows - 1'b1;
                end else begin
                    rq_mrows     <= rows;
                    rq_mlen      <= {1'b0, rwords} + hdr;
                    rq_mul       <= 2'd1;
                    rq_rows_left <= 16'd0;
                end
            end else if (rq_mul == 2'd1) begin
                rq_prod <= rq_mrows * rq_mlen;
                rq_mul  <= 2'd2;
            end else if (rq_mul == 2'd2) begin
                rq_seg_left <= rq_prod;
                rq_mul      <= 2'd0;
            end else if (rq_active && !sd_valid && !ring_adv) begin
                if (rq_seg_left != 0) begin
                    if (ring_ok) begin
                        sd_valid    <= 1'b1;
                        sd_addr     <= rq_a;
                        sd_len      <= burst;
                        rq_addr     <= rq_addr + burst;
                        rq_seg_left <= rq_seg_left - burst;
                        ring_adv     <= rq_ring;
                        ring_adv_len <= burst;
                    end
                end else if (rq_rows_left != 0) begin
                    rq_rowbase   <= rq_rowbase + rq_stride;
                    rq_addr      <= rq_rowbase + rq_stride;
                    rq_seg_left  <= {13'd0, c_rwords} + c_hdr;
                    rq_rows_left <= rq_rows_left - 1'b1;
                end else rq_active <= 1'b0;
            end
        end
    end

    // ---------------- S0: arriving words ----------------
    reg [10:0] wc;                       // word index within the row
    reg [15:0] rc;                       // row index
    wire       is_hdr  = c_hdr && (wc == 0);
    wire [9:0] k       = wc[9:0] - {9'd0, c_hdr};
    wire [9:0] xw      = (c_fmt == 2'd0) ? {2'b0, k[9:2]} : (c_fmt == 2'd1) ? {1'b0, k[9:1]} : k;
    assign xb_raddr = c_xbase + xw;
    wire       last_w  = (wc == c_rowlen - 1'b1);

    reg        s1_v, s1_first, s1_last;
    reg [31:0] s1_w;
    reg [1:0]  s1_lane;
    reg        s1_mfull, s1_mlast;       // column mask class of this word
    reg [15:0] s1_row;
    reg [31:0] row_scale;                // header of the current row
    reg [31:0] s1_rs;

    always @(posedge clk) begin
        if (rst || start) begin
            wc <= 0; rc <= 0; s1_v <= 1'b0;
        end else begin
            s1_v <= 1'b0;
            if (sd_rvalid) begin
                if (last_w) begin wc <= 0; rc <= rc + 1'b1; end
                else wc <= wc + 1'b1;
                if (is_hdr) row_scale <= sd_rdata;
                else begin
                    s1_v     <= 1'b1;
                    s1_first <= (k == 0);
                    s1_last  <= last_w;
                    s1_w     <= sd_rdata;
                    s1_lane  <= (c_fmt == 2'd0) ? k[1:0] : (c_fmt == 2'd1) ? {1'b0, k[0]} : 2'd0;
                    s1_mfull <= (c_ncols == 0) || (k < mk_word);
                    s1_mlast <= (c_ncols != 0) && (k == mk_word);
                    s1_row   <= rc;
                    s1_rs    <= c_hdr ? row_scale : c_rscale;
                end
            end
        end
    end
    // (header word of the row arrives before its weights, so row_scale is
    //  already updated when s1_rs samples it: is_hdr is wc == 0 and weights
    //  are wc >= 1; the assignment above reads the register value, which for
    //  wc == 1 is the header written one cycle earlier.)

    // ---------------- S1: decode lanes ----------------
    reg        s2_v, s2_first, s2_last;
    reg [15:0] s2_row;
    reg [31:0] s2_rs;
    reg signed [7:0] a_l [0:15];
    reg signed [7:0] w_l [0:15];
    integer i;
    wire [31:0]  x32 = xb_rdata[32*s1_lane +: 32];
    wire [63:0]  x64 = xb_rdata[64*s1_lane[0] +: 64];
    always @(posedge clk) begin
        s2_v <= s1_v && !rst && !start;
        s2_first <= s1_first; s2_last <= s1_last; s2_row <= s1_row; s2_rs <= s1_rs;
        for (i = 0; i < 16; i = i + 1) begin
            case (c_fmt)
                2'd0: begin
                    a_l[i] <= (i < 4) ? x32[8*(i%4) +: 8] : 8'sd0;
                    w_l[i] <= (i < 4) ? s1_w[8*(i%4) +: 8] : 8'sd0;
                end
                2'd1: begin
                    a_l[i] <= (i < 8) ? x64[8*(i%8) +: 8] : 8'sd0;
                    w_l[i] <= (i < 8) ? {{4{s1_w[4*(i%8)+3]}}, s1_w[4*(i%8) +: 4]} : 8'sd0;
                end
                default: begin
                    a_l[i] <= xb_rdata[8*i +: 8];
                    w_l[i] <= (s1_w[2*i +: 2] == 2'b01) ? 8'sd1 :
                              (s1_w[2*i +: 2] == 2'b11) ? -8'sd1 : 8'sd0;
                end
            endcase
            if (!s1_mfull && !(s1_mlast && i < mk_lanes)) a_l[i] <= 8'sd0;
        end
    end

    // ---------------- S2: products ----------------
    reg        s3_v, s3_first, s3_last;
    reg [15:0] s3_row;
    reg [31:0] s3_rs;
    reg signed [15:0] p [0:15];
    always @(posedge clk) begin
        s3_v <= s2_v && !rst && !start;
        s3_first <= s2_first; s3_last <= s2_last; s3_row <= s2_row; s3_rs <= s2_rs;
        for (i = 0; i < 8; i = i + 1) p[i] <= a_l[i] * w_l[i];
        for (i = 8; i < 16; i = i + 1)
            p[i] <= (w_l[i] == 8'sd1) ? {{8{a_l[i][7]}}, a_l[i]} :
                    (w_l[i] == -8'sd1) ? -{{8{a_l[i][7]}}, a_l[i]} : 16'sd0;
    end

    // ---------------- S3: 16 -> 4 ----------------
    reg        s4_v, s4_first, s4_last;
    reg [15:0] s4_row;
    reg [31:0] s4_rs;
    reg signed [17:0] q [0:3];
    always @(posedge clk) begin
        s4_v <= s3_v && !rst && !start;
        s4_first <= s3_first; s4_last <= s3_last; s4_row <= s3_row; s4_rs <= s3_rs;
        for (i = 0; i < 4; i = i + 1)
            q[i] <= p[4*i] + p[4*i+1] + p[4*i+2] + p[4*i+3];
    end

    // ---------------- S4: 4 -> 1, accumulate ----------------
    reg signed [31:0] acc;
    reg        e_v;                       // finished row -> post stage
    reg signed [31:0] e_acc;
    reg [15:0] e_row;
    reg [31:0] e_rs;
    wire signed [19:0] sum4 = q[0] + q[1] + q[2] + q[3];
    wire signed [31:0] acc_n = (s4_first ? 32'sd0 : acc) + sum4;
    always @(posedge clk) begin
        e_v <= 1'b0;
        if (s4_v && !rst && !start) begin
            acc <= acc_n;
            if (s4_last) begin
                e_v <= 1'b1; e_acc <= acc_n; e_row <= s4_row; e_rs <= s4_rs;
            end
        end
    end

    // ---------------- post stage (shared with the DMA's DEQ) ----------------
    wire        po_v, po_tag;
    wire [31:0] po_y;
    wire [15:0] po_row;
    wire        pin_v   = e_v | (aux_v && !busy);
    mxu_post #(.RAW(POST_RAW)) u_post (
        .clk(clk), .rst(rst),
        .in_v(pin_v), .in_acc(e_v ? e_acc : aux_q), .in_rs(e_v ? e_rs : aux_scale),
        .in_xs(e_v ? c_xscale : 32'h3F800000), .in_row(e_v ? e_row : {3'b000, aux_idx}),
        .in_tag(!e_v),
        .out_v(po_v), .out_y(po_y), .out_row(po_row), .out_tag(po_tag));

    wire        row_v   = po_v && !po_tag;            // an MXU row result
    assign sp_we    = row_v && !c_argmax;
    assign sp_waddr = c_out + po_row[12:0];
    assign sp_wdata = po_y;
    assign aux_out_v   = po_v && po_tag;
    assign aux_out_y   = po_y;
    assign aux_out_idx = po_row[12:0];

    // argmax: order-preserving integer key of an fp32
    wire [31:0] key = po_y[31] ? ~po_y : (po_y | 32'h8000_0000);
    reg  [31:0] best_key;
    reg  [15:0] rows_done;
    reg  [15:0] c_aoff;                  // argmax row-index offset (ring mode: rstride)

    always @(posedge clk) begin
        done <= 1'b0;
        if (rst) begin
            busy <= 1'b0; rows_done <= 0;
        end else if (start) begin
            busy <= 1'b1; rows_done <= 0; best_key <= 32'd0; samp <= 16'd0; samp_key <= 32'd0;
            c_aoff <= ring ? rstride : 16'd0;
            c_rows <= rows; c_rowlen <= {1'b0, rwords} + hdr; c_rwords <= rwords;
            c_fmt <= fmt; c_hdr <= hdr; c_xscale <= xscale; c_rscale <= rscale;
            c_xbase <= xbase; c_out <= out; c_argmax <= argmax; c_accum <= accum;
            c_ncols <= ncols;
            // ncols - 1 split into word index and lane, per format
            mk_word  <= (fmt == 2'd0) ? ((ncols - 14'd1) >> 2) : (fmt == 2'd1) ? ((ncols - 14'd1) >> 3) : ((ncols - 14'd1) >> 4);
            mk_lanes <= ((fmt == 2'd0) ? ((ncols - 14'd1) & 14'd3) : (fmt == 2'd1) ? ((ncols - 14'd1) & 14'd7) : ((ncols - 14'd1) & 14'd15)) + 5'd1;
        end else if (busy) begin
            if (row_v) begin
                rows_done <= rows_done + 1'b1;
                if (c_argmax && (rows_done == 0 || key > best_key)) begin
                    best_key <= key; samp <= po_row + c_aoff; samp_key <= key;
                end
                if (rows_done == c_rows - 1'b1) begin busy <= 1'b0; done <= 1'b1; end
            end
        end
    end
endmodule
