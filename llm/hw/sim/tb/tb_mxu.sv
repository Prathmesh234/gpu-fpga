// Unit test of the MXU (hw/rtl/compute/mxu.sv) with the real SDRAM controller
// and the SDRAM model: NCASES random matrices from
// hw/sim/vectors/gen_mxu_test.py (all formats, headers, strides, column masks,
// XBUF offsets), each result row compared with the expected value - the raw
// int32 sum (RAW=1) or the fp32-scaled output (RAW=0). Run: make sim-mxu sim-mxu-fp.
`timescale 1ns/1ps
module tb;
  reg clk = 0; always #6.944 clk = ~clk;
  reg rst = 1;
  wire sck = ~clk;
  wire cke, cs, ras, cas, wen; wire [3:0] dqm; wire [10:0] a; wire [1:0] ba; wire [31:0] dq;
  sdram_model #(.T_AC(5.4)) mem (.clk(sck), .cke(cke), .cs_n(cs), .ras_n(ras), .cas_n(cas),
    .we_n(wen), .ba(ba), .a(a), .dqm(dqm), .dq(dq));
  wire sd_valid, sd_ready, rv; wire [20:0] sd_addr; wire [8:0] sd_len; wire [31:0] rd; wire idone;
  sdram_stream #(.RD_LAT(2), .INIT_CYC(100), .REF_CYC(1000)) sd (.clk(clk), .rst(rst),
    .cmd_valid(sd_valid), .cmd_ready(sd_ready), .cmd_we(1'b0), .cmd_addr(sd_addr), .cmd_len(sd_len),
    .cmd_wbe(4'hF), .cmd_tag(2'd0), .rd_tag(), .wr_tag(), .rd_valid(rv), .rd_data(rd), .wr_req(), .wr_data(32'd0), .init_done(idone),
    .sdram_cke(cke), .sdram_cs_n(cs), .sdram_ras_n(ras), .sdram_cas_n(cas), .sdram_we_n(wen),
    .sdram_ba(ba), .sdram_a(a), .sdram_dqm(dqm), .sdram_dq(dq));
  // XBUF and SCRATCH behavioural memories (1-cycle read)
  reg [127:0] xbm [0:1023]; wire [9:0] xra; reg [127:0] xrd;
  always @(posedge clk) xrd <= xbm[xra];
  // the MXU only writes SCRATCH (results); it reads weights from SDRAM and x from XBUF
  reg [31:0] spm [0:8191]; wire spwe; wire [12:0] spwa; wire [31:0] spwd;
  always @(posedge clk) if (spwe) spm[spwa] <= spwd;
  reg start = 0; reg [20:0] base; reg [15:0] rows, rstride; reg [9:0] rw, xbase; reg [1:0] fmt; reg hdr;
  reg [12:0] outa; reg [13:0] ncols; reg [31:0] xs, rsc; reg am; wire busy, done; wire [15:0] samp;
  mxu #(.POST_RAW(`RAW)) dut (.clk(clk), .rst(rst), .start(start), .base(base), .rows(rows), .rwords(rw),
    .rstride(rstride), .fmt(fmt), .hdr(hdr), .xscale(xs), .rscale(rsc), .xbase(xbase), .out(outa),
    .argmax(am), .accum(1'b0), .ncols(ncols), .busy(busy), .done(done), .samp(samp),
    .sd_valid(sd_valid), .sd_ready(sd_ready), .sd_addr(sd_addr), .sd_len(sd_len),
    .sd_rvalid(rv), .sd_rdata(rd), .xb_raddr(xra), .xb_rdata(xrd),
    .sp_we(spwe), .sp_waddr(spwa), .sp_wdata(spwd),
    // weights from SDRAM addresses, not the streamed ring; DMA's DEQ path idle
    .ring(1'b0), .ring_pos(21'd0), .ring_avail(24'd0), .ring_adv(), .ring_adv_len(), .samp_key(),
    .aux_v(1'b0), .aux_q(32'd0), .aux_scale(32'd0), .aux_idx(13'd0),
    .aux_out_v(), .aux_out_y(), .aux_out_idx());
  reg [31:0] cases [0:2047]; reg [31:0] exp_ [0:65535];
  integer c, r, err = 0, nrows = 0, t0, cyc_total = 0, words_total = 0;
  initial begin
    $readmemh("build/mxu_t/mem.hex", mem.mem);
    $readmemh("build/mxu_t/xbuf.hex", xbm);
    $readmemh("build/mxu_t/cases.hex", cases);
    $readmemh("build/mxu_t/exp.hex", exp_);
    #100 rst = 0;
    wait (idone); @(posedge clk);
    for (c = 0; c < `NCASES; c = c + 1) begin
      @(negedge clk);
      base = cases[c*16+0]; rows = cases[c*16+1]; rw = cases[c*16+2]; rstride = cases[c*16+3];
      fmt = cases[c*16+4]; hdr = cases[c*16+5]; xbase = cases[c*16+6]; outa = cases[c*16+7];
      ncols = cases[c*16+8]; xs = cases[c*16+10]; rsc = cases[c*16+11]; am = cases[c*16+12]; start = 1; t0 = $time;
      @(negedge clk); start = 0;
      wait (done); @(negedge clk);
      cyc_total = cyc_total + ($time - t0) / 13.888; words_total = words_total + rows * (rw + hdr);
      if (am) begin
        nrows = nrows + 1;
        if (samp !== exp_[cases[c*16+9]]) begin err = err + 1; $display("case %0d argmax got %0d exp %0d", c, samp, exp_[cases[c*16+9]]); end
      end else for (r = 0; r < rows; r = r + 1) begin
        nrows = nrows + 1;
        if (spm[outa + r] !== exp_[cases[c*16+9] + r]) begin
          err = err + 1;
          if (err < 10) $display("case %0d row %0d fmt %0d hdr %0d: got %h exp %h", c, r, fmt, hdr, spm[outa+r], exp_[cases[c*16+9]+r]);
        end
      end
    end
    $display("%0d rows checked, %0d errors, %0d words in %0d cycles (%.2f words/cycle), sdram model errs %0d",
             nrows, err, words_total, cyc_total, 1.0*words_total/cyc_total, mem.errors);
    if (err == 0 && mem.errors == 0) $display("PASS"); else $display("FAIL");
    $finish;
  end
endmodule
