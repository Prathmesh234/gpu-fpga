`default_nettype none
`timescale 1ns/1ps

// ============================================================================
// TLLM top level for the Tang Nano 20K: UART host interface, controller with
// MXU / VPU / DMA, on-chip memories (SCRATCH, XBUF, IMEM, prompt RAM), and a
// two-master SDRAM arbiter (host loader / weight ring writer vs. the units).
// Architecture: docs/architecture.md; protocol details: docs/host_link.md.
//
// Host commands (12.9 Mbaud UART, little endian):
//   'E'                          -> 'e'                        (alive check)
//   'W' addr[3] n[3] data[4n]    write n SDRAM words (model load)
//   'C' addr[3] n[3]             -> sum32[4] xor32[4] of the region
//   'R' addr[3] n[3]             -> the n words (raw bytes; nothing running)
//   'Y' addr[3] n[3]             -> the n words in the background, as chunks
//                                0xC000|m + 4m bytes between the messages of a run
//   'I' n[2] ins[16n]            load IMEM[0..n)
//   'Q' base[3] lg[1]            weight ring = 2^lg words at base (256-aligned) -> 'q'
//   'T' mode[1] n[3] payload     append n words to the ring (mode 0: 4n raw bytes,
//                                mode 1: 16n/5 base-3 ternary bytes -> T2 words)
//   'V' on[1]                    speculative mode on/off (bit 1: wait before every run,
//                                bit 2: tree verification) -> 'v'
//   'P' pos[2]                   tree mode: the next run's position (0xFFFF: stop)
//   'D' n[1] tok[2n]             drafts for the next run (n <= 14)
//   'F' 'X' 'J' 'K'                  microSD card (SD = 1): command frame, command, clock/width,
//                                a segment from the card into the ring (host_if.sv, docs/microsd.md)
//   'G' plen[2] ngen[2] tok[2*plen]   run; 16-bit messages back: token ids,
//                                0x8000|k ring credits (k*4096 words consumed),
//                                0xFFFE end of a run's tokens (speculative mode),
//                                0xFFFF end of generation
//   'S'                          -> cycles total/(0)/mxu/(0) (16 bytes)
// ============================================================================
module tllm_top #(
    parameter integer PLL_MHZ = 72,
    parameter integer BAUD    = 12_904_800,   // the BL616's real rate when asked for 12M (scripts/bringup/baudmeter.py)
    parameter integer RD_LAT  = 3,
    parameter integer CAP_NEG = 0,
    // FPGA -> host: one byte every TX_GAP clocks. The bridge forwards at most
    // ~80 KB/s and drops bytes beyond that; 67.5 KB/s (800 clocks at 54 MHz,
    // 1067 at 72) is lossless with margin (docs/ablations/link_rates.md).
    parameter integer TX_GAP  = ((PLL_MHZ == 67 ? 67_500_000 : PLL_MHZ * 1_000_000) + 33_750) / 67_500,
    parameter integer SD      = 0       // 1: the microSD card reader (hw/rtl/io/sd_reader.sv)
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
    inout  wire [31:0] IO_sdram_dq,
    // microSD slot, SD bus mode (only driven with SD = 1)
    output wire        sd_clk,
    inout  wire        sd_cmd,
    input  wire [3:0]  sd_dat
);
    localparam integer CLK_HZ = (PLL_MHZ == 67) ? 67_500_000 : PLL_MHZ * 1_000_000;
    wire sclk, lock, rst;
    sys_pll #(.PLL_MHZ(PLL_MHZ)) u_pll (.clkin(clk), .clkout(sclk), .lock(lock));
    por_reset u_por (.clk(sclk), .lock(lock), .rst(rst));
    assign O_sdram_clk = ~sclk;

    // ------------------------------------------------------------------ UART
    wire [7:0] rxd; wire rxv;
    uart_rx_fast #(.CLK_HZ(CLK_HZ), .BAUD(BAUD)) u_rx (
        .clk(sclk), .rst(rst), .rx(uart_rx_in), .data(rxd), .valid(rxv), .frame_err());
    wire [7:0] txq_d; wire txq_v; wire txq_r; wire [7:0] txq_cnt;   // fifo_fwft count is AW+2 bits
    // host_if's tx_v is registered: it acts on tx_room one cycle late, so a
    // byte can still arrive after the FIFO reports full. tx_room keeps two
    // slots spare instead of using wready (which lost every other byte of an
    // 'R' reply once the FIFO filled).
    wire txq_room = (txq_cnt <= 8'd61);
    wire [7:0] txf_d; wire txf_v, txf_r;
    fifo_fwft #(.W(8), .AW(6)) u_txf (.clk(sclk), .rst(rst), .wdata(txq_d), .wvalid(txq_v), .wready(txq_r),
        .rdata(txf_d), .rvalid(txf_v), .rready(txf_r), .count(txq_cnt));
    tx_throttle #(.CLK_HZ(CLK_HZ), .BAUD(BAUD), .GAP(TX_GAP)) u_tx (
        .clk(sclk), .rst(rst), .in_data(txf_d), .in_valid(txf_v), .in_ready(txf_r), .tx(uart_tx_out));

    // ---------------------------------------------------------------- SDRAM
    reg         sd_valid; wire sd_ready; reg sd_we; reg [20:0] sd_addr; reg [8:0] sd_len; reg [3:0] sd_wbe;
    reg  [1:0]  sd_tag;
    wire        sd_rvalid; wire [31:0] sd_rdata; wire sd_wreq; reg [31:0] sd_wdata; wire sd_init;
    wire [1:0]  rd_tag, wr_tag;
    sdram_stream #(.RD_LAT(RD_LAT), .CAP_NEG(CAP_NEG),
                   .INIT_CYC(PLL_MHZ * 210), .REF_CYC(PLL_MHZ * 14)) u_sd (
        .clk(sclk), .rst(rst),
        .cmd_valid(sd_valid), .cmd_ready(sd_ready), .cmd_we(sd_we), .cmd_addr(sd_addr), .cmd_len(sd_len),
        .cmd_wbe(sd_wbe), .cmd_tag(sd_tag), .rd_tag(rd_tag), .wr_tag(wr_tag),
        .rd_valid(sd_rvalid), .rd_data(sd_rdata), .wr_req(sd_wreq), .wr_data(sd_wdata),
        .init_done(sd_init),
        .sdram_cke(O_sdram_cke), .sdram_cs_n(O_sdram_cs_n), .sdram_ras_n(O_sdram_ras_n),
        .sdram_cas_n(O_sdram_cas_n), .sdram_we_n(O_sdram_wen_n), .sdram_ba(O_sdram_ba),
        .sdram_a(O_sdram_addr), .sdram_dqm(O_sdram_dqm), .sdram_dq(IO_sdram_dq));

    // -------------------------------------------------------------- memories
    reg  [31:0] scratch [0:8191];
    reg         sp_we; reg [12:0] sp_waddr, sp_raddr; reg [31:0] sp_wdata; reg [31:0] sp_rdata;
    always @(posedge sclk) begin
        if (sp_we) scratch[sp_waddr] <= sp_wdata;
        sp_rdata <= scratch[sp_raddr];
    end
    // XBUF: 8 KB as 4 lanes of 512 x 32 (word128 = byte addr[12:4], lane = [3:2])
    reg  [31:0] xb0 [0:511]; reg [31:0] xb1 [0:511]; reg [31:0] xb2 [0:511]; reg [31:0] xb3 [0:511];
    reg         xw_we; reg [10:0] xw_addr; reg [31:0] xw_data;
    reg  [8:0]  xr_addr; reg [127:0] xr_data;
    always @(posedge sclk) begin
        if (xw_we && xw_addr[1:0] == 2'd0) xb0[xw_addr[10:2]] <= xw_data;
        if (xw_we && xw_addr[1:0] == 2'd1) xb1[xw_addr[10:2]] <= xw_data;
        if (xw_we && xw_addr[1:0] == 2'd2) xb2[xw_addr[10:2]] <= xw_data;
        if (xw_we && xw_addr[1:0] == 2'd3) xb3[xw_addr[10:2]] <= xw_data;
        xr_data <= {xb3[xr_addr], xb2[xr_addr], xb1[xr_addr], xb0[xr_addr]};
    end
    // IMEM: 1024 x 128 as four 32-bit lanes (written a lane at a time by host_if)
    reg  [31:0]  imem0 [0:1023]; reg [31:0] imem1 [0:1023]; reg [31:0] imem2 [0:1023]; reg [31:0] imem3 [0:1023];
    wire [3:0]   im_we; wire [9:0] im_waddr; wire [31:0] im_wdata;
    wire [9:0]   im_raddr; reg [127:0] im_rdata;
    always @(posedge sclk) begin
        if (im_we[0]) imem0[im_waddr] <= im_wdata;
        if (im_we[1]) imem1[im_waddr] <= im_wdata;
        if (im_we[2]) imem2[im_waddr] <= im_wdata;
        if (im_we[3]) imem3[im_waddr] <= im_wdata;
        im_rdata <= {imem3[im_raddr], imem2[im_raddr], imem1[im_raddr], imem0[im_raddr]};
    end
    reg  [15:0] prom [0:1023];
    wire        pr_we; wire [9:0] pr_waddr; wire [15:0] pr_wdata;
    wire [9:0]  pr_raddr; reg [15:0] pr_rdata;
    always @(posedge sclk) begin
        if (pr_we) prom[pr_waddr] <= pr_wdata;
        pr_rdata <= prom[pr_raddr];
    end

    // ----------------------------------------------------------------- units
    wire        running; wire [1:0] unit; wire [15:0] pos;
    wire        tok_valid; wire [15:0] tok_out;
    wire [31:0] cyc_total, cyc_vpu, cyc_mxu, cyc_dma;
    wire        run_start; wire [15:0] run_plen, run_ngen;
    wire v_start; wire [5:0] v_op; wire [12:0] v_dst, v_a, v_b; wire [13:0] v_n;
    wire [1:0] v_ds, v_as, v_bs; wire v_bswap; wire [31:0] v_s, v_t, v_r; wire v_done, v_busy;
    wire [12:0] v_sp_raddr, v_sp_waddr; wire v_sp_re, v_sp_we; wire [31:0] v_sp_wdata;
    wire v_xb_we; wire [13:0] v_xb_waddr; wire [7:0] v_xb_wdata;
    wire m_start; wire [20:0] m_base; wire [15:0] m_rows, m_rstride; wire [9:0] m_rwords, m_xbase;
    wire [1:0] m_fmt; wire m_hdr, m_argmax, m_accum, m_ring; wire [31:0] m_xscale, m_rscale; wire [12:0] m_out;
    wire [13:0] m_ncols; wire m_done, m_busy; wire [15:0] m_samp; wire [31:0] m_samp_key;
    wire spec_en, spec_all, dr_we, dr_valid; wire [3:0] dr_waddr; wire [15:0] dr_wdata; wire [3:0] dr_nd;
    wire tree_en; wire [15:0] run_pos;
    wire m_sd_valid; wire [20:0] m_sd_addr; wire [8:0] m_sd_len; wire m_radv; wire [8:0] m_radv_len;
    wire [9:0] m_xb_raddr; wire m_sp_we; wire [12:0] m_sp_waddr; wire [31:0] m_sp_wdata;
    wire d_start; wire [3:0] d_mode; wire [20:0] d_addr; wire [13:0] d_local, d_n; wire [15:0] d_stride;
    wire [1:0] d_fmt; wire [31:0] d_sval; wire [15:0] d_pos; wire d_done, d_busy, d_ring;
    wire d_sd_valid, d_sd_we; wire [20:0] d_sd_addr; wire [8:0] d_sd_len; wire [3:0] d_sd_wbe; wire [31:0] d_sd_wdata;
    wire d_radv; wire [8:0] d_radv_len;
    wire d_sp_we; wire [12:0] d_sp_waddr, d_sp_raddr; wire [31:0] d_sp_wdata; wire [9:0] d_xb_raddr;
    wire d_aux_v; wire [31:0] d_aux_q, d_aux_scale; wire [12:0] d_aux_idx;
    wire m_aux_out_v; wire [31:0] m_aux_out_y; wire [12:0] m_aux_out_idx;

    // ------------------------------------------------------ weight ring
    wire [20:0] ring_base; wire [4:0] ring_lg; wire ring_reset; wire [31:0] ring_written;
    reg  [31:0] ring_read;                       // words consumed by MXU/DMA since 'Q'
    reg  [31:0] ring_markp;                      // LOOPK mark (rewind target)
    wire        ring_mark, ring_rewind, in_loopk;
    wire [20:0] ring_mask  = (21'd1 << ring_lg) - 21'd1;
    wire [20:0] ring_pos   = ring_base + (ring_read[20:0] & ring_mask);
    wire [31:0] ring_fill  = ring_written - ring_read;
    wire [23:0] ring_avail = (ring_fill > 32'h00FFFFFF) ? 24'hFFFFFF : ring_fill[23:0];
    wire [31:0] ring_next  = ring_read + {23'd0, (m_radv ? m_radv_len : d_radv_len)};
    // words the host may overwrite: everything before the read position, or
    // before the mark while a LOOPK can still rewind to it
    wire [31:0] ring_safe  = in_loopk ? ring_markp : ring_read;
    reg  [13:0] credit_k;
    reg         credit_valid; reg [15:0] credit_msg;
    always @(posedge sclk) begin
        credit_valid <= 1'b0;
        if (rst || ring_reset) begin
            ring_read <= 32'd0; ring_markp <= 32'd0; credit_k <= 14'd0;
        end else begin
            if (ring_rewind) ring_read <= ring_markp;
            else if (m_radv || d_radv) ring_read <= ring_next;
            if (ring_mark) ring_markp <= ring_read;
            if (ring_safe[25:12] != credit_k) begin
                credit_k <= ring_safe[25:12];
                credit_valid <= 1'b1;
                credit_msg <= {2'b10, ring_safe[25:12]};
            end
        end
    end

    ctrl u_ctrl (
        .clk(sclk), .rst(rst), .run_start(run_start), .run_plen(run_plen), .run_ngen(run_ngen),
        .running(running), .pr_raddr(pr_raddr), .pr_rdata(pr_rdata), .im_raddr(im_raddr), .im_rdata(im_rdata),
        .tok_valid(tok_valid), .tok_out(tok_out),
        .v_start(v_start), .v_op(v_op), .v_dst(v_dst), .v_a(v_a), .v_b(v_b), .v_n(v_n),
        .v_ds(v_ds), .v_as(v_as), .v_bs(v_bs), .v_bswap(v_bswap), .v_s(v_s), .v_t(v_t),
        .v_done(v_done), .v_r(v_r),
        .m_start(m_start), .m_base(m_base), .m_rows(m_rows), .m_rwords(m_rwords), .m_rstride(m_rstride),
        .m_fmt(m_fmt), .m_hdr(m_hdr), .m_xscale(m_xscale), .m_rscale(m_rscale), .m_xbase(m_xbase),
        .m_out(m_out), .m_argmax(m_argmax), .m_accum(m_accum), .m_ncols(m_ncols), .m_ring(m_ring),
        .m_done(m_done), .m_samp(m_samp), .m_samp_key(m_samp_key),
        .spec_en(spec_en), .spec_all(spec_all), .tree_en(tree_en), .run_pos(run_pos), .dr_we(dr_we), .dr_waddr(dr_waddr), .dr_wdata(dr_wdata),
        .dr_valid(dr_valid), .dr_nd(dr_nd),
        .d_start(d_start), .d_mode(d_mode), .d_addr(d_addr), .d_local(d_local), .d_n(d_n),
        .d_stride(d_stride), .d_fmt(d_fmt), .d_sval(d_sval), .d_pos(d_pos), .d_ring(d_ring), .d_done(d_done),
        .ring_mark(ring_mark), .ring_rewind(ring_rewind), .in_loopk(in_loopk),
        .unit(unit), .cyc_total(cyc_total), .cyc_vpu(cyc_vpu), .cyc_mxu(cyc_mxu), .cyc_dma(cyc_dma), .pos(pos));

    vpu #(.AW(13)) u_vpu (
        .clk(sclk), .rst(rst), .start(v_start), .op(v_op), .dst(v_dst), .a(v_a), .b(v_b), .n(v_n),
        .ds(v_ds), .as_(v_as), .bs(v_bs), .bswap(v_bswap), .s(v_s), .t(v_t),
        .busy(v_busy), .done(v_done), .r(v_r),
        .sp_raddr(v_sp_raddr), .sp_re(v_sp_re), .sp_rdata(sp_rdata),
        .sp_we(v_sp_we), .sp_waddr(v_sp_waddr), .sp_wdata(v_sp_wdata),
        .xb_we(v_xb_we), .xb_waddr(v_xb_waddr), .xb_wdata(v_xb_wdata));

    // SDRAM masters: host (tag 0) and the controller's active unit (tag 1)
    localparam [1:0] T_HOST = 2'd0, T_UNIT = 2'd1;
    wire u_is_mxu = (unit == 2'd2);
    wire u_is_dma = (unit == 2'd3);
    wire        h_sd_valid, h_sd_we; wire [20:0] h_sd_addr; wire [8:0] h_sd_len; wire [31:0] h_sd_wdata;
    wire        u_valid = u_is_mxu ? m_sd_valid : (u_is_dma ? d_sd_valid : 1'b0);
    reg         last_host;                       // round robin
    wire        grant_h = h_sd_valid && (!u_valid || !last_host);
    wire        grant_u = u_valid && !grant_h;
    always @(posedge sclk) if (rst) last_host <= 1'b0;
        else if (sd_valid && sd_ready) last_host <= grant_h;

    mxu u_mxu (
        .clk(sclk), .rst(rst), .start(m_start), .base(m_base), .rows(m_rows), .rwords(m_rwords),
        .rstride(m_rstride), .fmt(m_fmt), .hdr(m_hdr), .xscale(m_xscale), .rscale(m_rscale),
        .xbase(m_xbase), .out(m_out), .argmax(m_argmax), .accum(m_accum), .ncols(m_ncols),
        .ring(m_ring), .ring_pos(ring_pos), .ring_avail(ring_avail), .ring_adv(m_radv), .ring_adv_len(m_radv_len),
        .busy(m_busy), .done(m_done), .samp(m_samp), .samp_key(m_samp_key),
        .sd_valid(m_sd_valid), .sd_ready(sd_ready && u_is_mxu && grant_u), .sd_addr(m_sd_addr), .sd_len(m_sd_len),
        .sd_rvalid(sd_rvalid && rd_tag == T_UNIT && u_is_mxu), .sd_rdata(sd_rdata),
        .xb_raddr(m_xb_raddr), .xb_rdata(xr_data),
        .sp_we(m_sp_we), .sp_waddr(m_sp_waddr), .sp_wdata(m_sp_wdata),
        .aux_v(d_aux_v), .aux_q(d_aux_q), .aux_scale(d_aux_scale), .aux_idx(d_aux_idx),
        .aux_out_v(m_aux_out_v), .aux_out_y(m_aux_out_y), .aux_out_idx(m_aux_out_idx));

    dma u_dma (
        .clk(sclk), .rst(rst), .start(d_start), .mode(d_mode), .addr(d_addr), .local_(d_local), .n(d_n),
        .stride(d_stride), .fmt(d_fmt), .sval(d_sval), .pos(d_pos),
        .ring(d_ring), .ring_pos(ring_pos), .ring_avail(ring_avail), .ring_adv(d_radv), .ring_adv_len(d_radv_len),
        .busy(d_busy), .done(d_done),
        .sd_valid(d_sd_valid), .sd_ready(sd_ready && u_is_dma && grant_u), .sd_idle(sd_ready), .sd_we(d_sd_we), .sd_addr(d_sd_addr),
        .sd_len(d_sd_len), .sd_wbe(d_sd_wbe), .sd_rvalid(sd_rvalid && rd_tag == T_UNIT && u_is_dma),
        .sd_rdata(sd_rdata), .sd_wreq(sd_wreq && wr_tag == T_UNIT && u_is_dma), .sd_wdata(d_sd_wdata),
        .sp_we(d_sp_we), .sp_waddr(d_sp_waddr), .sp_wdata(d_sp_wdata), .sp_raddr(d_sp_raddr),
        .sp_rdata(sp_rdata), .xb_raddr(d_xb_raddr), .xb_rdata(xr_data),
        .aux_v(d_aux_v), .aux_q(d_aux_q), .aux_scale(d_aux_scale), .aux_idx(d_aux_idx),
        .aux_out_v(m_aux_out_v), .aux_out_y(m_aux_out_y), .aux_out_idx(m_aux_out_idx));

    // ---- microSD card reader (SD = 1): host_if runs it, its bytes feed the ring
    wire [7:0]  sdc_div, sdc_rlen, sdc_byte_d, sdc_crc_err;
    wire        sdc_wide, sdc_cmd_go, sdc_rd_go, sdc_hold, sdc_stop, sdc_cmd_done, sdc_rd_done, sdc_byte_v;
    wire [47:0] sdc_frame, sdc_resp;
    generate if (SD != 0) begin : g_sd
        wire cmd_o, cmd_oe;
        assign sd_cmd = cmd_oe ? cmd_o : 1'bz;
        sd_reader u_sd (
            .clk(sclk), .rst(rst), .div(sdc_div), .wide(sdc_wide), .cmd_go(sdc_cmd_go), .rd_go(sdc_rd_go),
            .cmd_frame(sdc_frame), .resp_len(sdc_rlen), .stop(sdc_stop), .hold(sdc_hold),
            .resp(sdc_resp), .cmd_done(sdc_cmd_done), .rd_done(sdc_rd_done), .byte_d(sdc_byte_d),
            .byte_v(sdc_byte_v), .crc_err(sdc_crc_err), .busy(),
            .sd_clk(sd_clk), .sd_cmd_o(cmd_o), .sd_cmd_oe(cmd_oe), .sd_cmd_i(sd_cmd), .sd_dat_i(sd_dat));
    end else begin : g_nosd
        assign sd_clk = 1'b0;
        assign sd_cmd = 1'bz;
        assign sdc_resp = 48'd0; assign sdc_cmd_done = 1'b0; assign sdc_rd_done = 1'b0;
        assign sdc_byte_d = 8'd0; assign sdc_byte_v = 1'b0; assign sdc_crc_err = 8'd0;
    end endgenerate

    host_if #(.SD(SD)) u_host (
        .clk(sclk), .rst(rst), .rxd(rxd), .rxv(rxv),
        .tx_d(txq_d), .tx_v(txq_v), .tx_room(txq_room),
        .running(running), .tok_valid(tok_valid), .tok_out(tok_out),
        .credit_valid(credit_valid), .credit_msg(credit_msg),
        .run_start(run_start), .run_plen(run_plen), .run_ngen(run_ngen),
        .stats({cyc_dma, cyc_mxu, cyc_vpu, cyc_total}),
        .im_we(im_we), .im_waddr(im_waddr), .im_wdata(im_wdata),
        .pr_we(pr_we), .pr_waddr(pr_waddr), .pr_wdata(pr_wdata),
        .spec_en(spec_en), .spec_all(spec_all), .tree_en(tree_en), .run_pos(run_pos), .dr_we(dr_we), .dr_waddr(dr_waddr), .dr_wdata(dr_wdata), .dr_valid(dr_valid), .dr_nd(dr_nd),
        .ring_base(ring_base), .ring_lg(ring_lg), .ring_reset(ring_reset), .ring_written(ring_written),
        .sd_valid(h_sd_valid), .sd_ready(sd_ready && grant_h), .sd_we(h_sd_we), .sd_addr(h_sd_addr),
        .sd_len(h_sd_len), .sd_rvalid(sd_rvalid && rd_tag == T_HOST), .sd_rdata(sd_rdata),
        .sd_wreq(sd_wreq && wr_tag == T_HOST), .sd_wdata(h_sd_wdata), .busy(),
        .sd_div(sdc_div), .sd_wide(sdc_wide), .sd_cmd_go(sdc_cmd_go), .sd_rd_go(sdc_rd_go),
        .sd_frame(sdc_frame), .sd_rlen(sdc_rlen), .sd_stop(sdc_stop), .sd_hold(sdc_hold),
        .sd_resp(sdc_resp), .sd_cmd_done(sdc_cmd_done), .sd_rd_done(sdc_rd_done),
        .sd_byte_d(sdc_byte_d), .sd_byte_v(sdc_byte_v), .sd_crc_err(sdc_crc_err));

    // SDRAM command mux and write-data mux (by the tag of the write in progress)
    always @(*) begin
        if (grant_h) begin
            sd_valid = 1'b1; sd_we = h_sd_we; sd_addr = h_sd_addr; sd_len = h_sd_len; sd_wbe = 4'hF; sd_tag = T_HOST;
        end else if (grant_u && u_is_mxu) begin
            sd_valid = 1'b1; sd_we = 1'b0; sd_addr = m_sd_addr; sd_len = m_sd_len; sd_wbe = 4'hF; sd_tag = T_UNIT;
        end else if (grant_u && u_is_dma) begin
            sd_valid = 1'b1; sd_we = d_sd_we; sd_addr = d_sd_addr; sd_len = d_sd_len; sd_wbe = d_sd_wbe; sd_tag = T_UNIT;
        end else begin
            sd_valid = 1'b0; sd_we = 1'b0; sd_addr = 21'd0; sd_len = 9'd1; sd_wbe = 4'hF; sd_tag = T_HOST;
        end
        sd_wdata = (wr_tag == T_HOST) ? h_sd_wdata : d_sd_wdata;
    end
    // SCRATCH / XBUF port muxes
    always @(*) begin
        case (unit)
            2'd1: begin sp_we = v_sp_we; sp_waddr = v_sp_waddr; sp_wdata = v_sp_wdata; sp_raddr = v_sp_raddr; end
            2'd2: begin sp_we = m_sp_we; sp_waddr = m_sp_waddr; sp_wdata = m_sp_wdata; sp_raddr = 13'd0; end
            2'd3: begin sp_we = d_sp_we; sp_waddr = d_sp_waddr; sp_wdata = d_sp_wdata; sp_raddr = d_sp_raddr; end
            default: begin sp_we = 1'b0; sp_waddr = 13'd0; sp_wdata = 32'd0; sp_raddr = 13'd0; end
        endcase
        xr_addr = (unit == 2'd3) ? d_xb_raddr[8:0] : m_xb_raddr[8:0];
    end
    // XBUF byte assembler for VPU QUANT8 (bytes arrive in order from a
    // 4-aligned dst; the last partial word is written zero-padded)
    reg [31:0] xa; reg xa_pend; reg [10:0] xa_waddr;
    always @(posedge sclk) begin
        xw_we <= 1'b0;
        if (rst) xa_pend <= 1'b0;
        else if (v_xb_we) begin
            if (v_xb_waddr[1:0] == 2'd3) begin
                xw_we <= 1'b1; xw_addr <= v_xb_waddr[12:2];
                xw_data <= {v_xb_wdata, xa[23:0]};
                xa <= 32'd0; xa_pend <= 1'b0;
            end else begin
                xa <= (v_xb_waddr[1:0] == 2'd0) ? {24'd0, v_xb_wdata} :
                      (xa | ({24'd0, v_xb_wdata} << (8 * v_xb_waddr[1:0])));
                xa_pend <= 1'b1; xa_waddr <= v_xb_waddr[12:2];
            end
        end else if (xa_pend && v_done) begin
            xw_we <= 1'b1; xw_addr <= xa_waddr; xw_data <= xa; xa <= 32'd0; xa_pend <= 1'b0;
        end
    end

    assign led = ~{running, sd_init, unit, ring_avail != 0, 1'b0};
endmodule
