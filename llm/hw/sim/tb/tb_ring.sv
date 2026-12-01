`timescale 1ns/1ps
// Streamed-weights system test (vectors from hw/sim/vectors/gen_ring_test.py,
// gen_spec_test.py, gen_hostkv_test.py). The host side is modelled at the byte
// level: bytes are forced onto the UART receiver's output (1 byte / 4 clocks)
// so the 150 KB stream simulates in reasonable time; the reply path is the
// real UART TX. Before each 'T' command the host waits until the ring has room
// according to the credits it has received (credit k = k*4096 ring words
// consumed).
//
// build/ring_t/stream.hex, one record per line pair:
//   <ring words> <n> / n command bytes   send (ring words > 0 for 'T')
//   ffffff <n>                          wait until n tokens have arrived
//   fffffe <n>                          wait until n runs have ended (0xFFFE markers)
//   fffffd <n> <c> / c bytes / n bytes  send a c-byte command (an 'R'), expect
//                                       exactly these n raw reply bytes
//   fffffb <n>                          wait until n raw reply bytes have arrived
//                                       (a card command 'X' is answered)
//   fffffc <n>                          wait until n card segments ('K') are in
//                                       the ring (0xFFFD messages; -DSD_CARD:
//                                       the chip has its card reader and a card
//                                       model loaded from build/ring_t/card.hex)
//   fffffa <n> <c> / c bytes / n bytes  send a c-byte background read ('Y')
//                                       without waiting; its n data bytes arrive
//                                       in 0xC000|m chunks between the messages
//                                       and are checked against these
//   fffff9 <n>                          wait until n 'Y' data bytes have arrived
module tb;
  reg clk = 0; always #6.944 clk = ~clk;
  localparam integer BAUD = 8_000_000;
  localparam real BIT_NS = 1e9 / BAUD;
  reg rx = 1; wire tx; wire [5:0] led;
  wire sck, cke, cs, cas, ras, wen; wire [3:0] dqm; wire [10:0] a; wire [1:0] ba; wire [31:0] dq;
  wire sd_clk, sd_cmd; wire [3:0] sd_dat;
`ifdef SD_CARD
  localparam integer SD = 1;
  pullup (sd_cmd); pullup (sd_dat[0]); pullup (sd_dat[1]); pullup (sd_dat[2]); pullup (sd_dat[3]);
  sd_card_model #(.BYTES(1 << 20)) card (.clk(sd_clk), .cmd(sd_cmd), .dat(sd_dat));
  initial $readmemh("build/ring_t/card.hex", card.mem);
`else
  localparam integer SD = 0;
`endif
  tllm_top #(.PLL_MHZ(72), .BAUD(BAUD), .RD_LAT(2), .TX_GAP(20), .SD(SD)) dut (
    .clk(clk), .uart_rx_in(rx), .uart_tx_out(tx), .led(led),
    .sd_clk(sd_clk), .sd_cmd(sd_cmd), .sd_dat(sd_dat),
    .O_sdram_clk(sck), .O_sdram_cke(cke), .O_sdram_cs_n(cs), .O_sdram_cas_n(cas),
    .O_sdram_ras_n(ras), .O_sdram_wen_n(wen), .O_sdram_dqm(dqm), .O_sdram_addr(a),
    .O_sdram_ba(ba), .IO_sdram_dq(dq));
  sdram_model #(.T_AC(5.4)) mem (.clk(sck), .cke(cke), .cs_n(cs), .ras_n(ras), .cas_n(cas),
    .we_n(wen), .ba(ba), .a(a), .dqm(dqm), .dq(dq));

  // ---- byte injection ----
  // INJ_GAP: idle clocks after each byte (default 2: 1 byte / 4 clocks). INJ_JITTER:
  // also a random pause of up to INJ_JITTER clocks before ~1 byte in 64, like the
  // gaps between USB packets (the board sees ~52 clocks per byte, with such gaps)
`ifndef INJ_GAP
`define INJ_GAP 2
`endif
  reg [7:0] inj_d = 0; reg inj_v = 0;
  initial begin force dut.rxd = inj_d; force dut.rxv = inj_v; end
  task sendb(input [7:0] b); begin
`ifdef INJ_JITTER
    if (($random & 63) == 0) repeat ($unsigned($random) % `INJ_JITTER) @(negedge clk);
`endif
    @(negedge clk); inj_d = b; inj_v = 1; @(negedge clk); inj_v = 0; repeat (`INJ_GAP) @(negedge clk);
  end endtask

  // ---- reply path: real UART bytes -> 16-bit messages ----
  reg [7:0] rb [0:65535]; integer nrb = 0;
  initial begin : rxp
    integer i; reg [7:0] b;
    forever begin
      @(negedge tx); #(BIT_NS*1.5);
      for (i=0;i<8;i=i+1) begin b[i] = tx; #(BIT_NS); end
      rb[nrb] = b; nrb = nrb + 1;
    end
  end
`ifndef RAWB
`define RAWB 1
`endif
  integer ntok = 0, credit_k = 0, done_flag = 0, mi = `RAWB;   // raw reply bytes first ('q', and 'v' in spec tests)
  integer nmark = 0;            // runs ended (0xFFFE)
  integer nkdone = 0, nkerr = 0; // card segments in the ring (0xFFFD), with CRC errors (0xFFFC)
  integer raw_mode = 0;         // an 'R' reply is arriving: raw bytes, not messages
  reg [15:0] toks [0:255];
  // 'Y' data: chunks (0xC000|m, then 4m bytes) between the messages
  reg [7:0] ydat [0:65535]; reg [7:0] yexp [0:65535];
  integer nyd = 0, nyexp = 0, ychunk = 0, nychunks = 0;
  always @(nrb) begin
    while (!raw_mode && ((ychunk > 0 && mi < nrb) || (ychunk == 0 && mi + 1 < nrb))) begin
      if (ychunk > 0) begin
        ydat[nyd] = rb[mi]; nyd = nyd + 1; ychunk = ychunk - 1; mi = mi + 1;
      end else begin
        if ({rb[mi+1], rb[mi]} == 16'hFFFF) done_flag = 1;
        else if ({rb[mi+1], rb[mi]} == 16'hFFFE) nmark = nmark + 1;   // end of a speculative run
        else if ({rb[mi+1], rb[mi]} == 16'hFFFD) nkdone = nkdone + 1;
        else if ({rb[mi+1], rb[mi]} == 16'hFFFC) begin nkdone = nkdone + 1; nkerr = nkerr + 1; end
        else if (rb[mi+1] == 8'hC0 && rb[mi] >= 1 && rb[mi] <= 64) begin   // a 'Y' chunk follows
          ychunk = 4 * rb[mi]; nychunks = nychunks + 1;
        end
        else if (rb[mi+1][7]) credit_k = {rb[mi+1][5:0], rb[mi]};
        else begin toks[ntok] = {rb[mi+1], rb[mi]}; ntok = ntok + 1;
                   $display("[%0t] token %0d = %0d", $time, ntok, {rb[mi+1], rb[mi]}); $fflush; end
        mi = mi + 2;
      end
    end
  end

  // ---- stream file ----
  integer fd, nwords, len, k, sent_words = 0, rc, b, nrec = 0, err = 0, ngen;
  integer clen, raw_base, rd_err = 0, nreads = 0;
  localparam integer RING = 1 << `RING_LG;
  reg [15:0] expv [0:255];
  initial begin
    mem.zero(); $readmemh("build/ring_t/sdram.hex", mem.mem);
    $readmemh("build/ring_t/imem0.hex", dut.imem0); $readmemh("build/ring_t/imem1.hex", dut.imem1);
    $readmemh("build/ring_t/imem2.hex", dut.imem2); $readmemh("build/ring_t/imem3.hex", dut.imem3);
    $readmemh("build/ring_t/expect.hex", expv);
    ngen = expv[0];
    #320000;
    fd = $fopen("build/ring_t/stream.hex", "r");
    while (!$feof(fd)) begin
      rc = $fscanf(fd, "%h %h\n", nwords, len);
      if (rc != 2) break;
      if (nwords == 24'hffffff) begin
        // host waits for the chip's tokens before choosing the next drafts
        wait (ntok >= len);
        continue;
      end
      if (nwords == 24'hfffffb) begin
        wait (nrb >= len);
        continue;
      end
      if (nwords == 24'hfffffc) begin
        // the host waits until the chip has read the card segment (it sends nothing meanwhile)
        wait (nkdone >= len);
        continue;
      end
      if (nwords == 24'hfffffe) begin
        // host waits until the chip has finished n runs (long-context mode)
        wait (nmark >= len);
        continue;
      end
      if (nwords == 24'hfffffa) begin
        // a background read: send it, keep the expected bytes, go on
        rc = $fscanf(fd, "%h", clen);
        for (k = 0; k < clen; k = k + 1) begin rc = $fscanf(fd, "%h", b); sendb(b[7:0]); end
        for (k = 0; k < len; k = k + 1) begin rc = $fscanf(fd, "%h", b); yexp[nyexp + k] = b[7:0]; end
        nyexp = nyexp + len; nreads = nreads + 1;
        continue;
      end
      if (nwords == 24'hfffff9) begin
        wait (nyd >= len);
        continue;
      end
      if (nwords == 24'hfffffd) begin
        // a read: every message so far parsed, then the reply bytes are raw
        rc = $fscanf(fd, "%h", clen);
        wait (mi == nrb);
        raw_mode = 1; raw_base = nrb;
        for (k = 0; k < clen; k = k + 1) begin rc = $fscanf(fd, "%h", b); sendb(b[7:0]); end
        wait (nrb >= raw_base + len);
        for (k = 0; k < len; k = k + 1) begin
          rc = $fscanf(fd, "%h", b);
          if (rb[raw_base + k] !== b[7:0]) begin
            if (rd_err < 8) $display("read %0d byte %0d: got %02x exp %02x", nreads, k, rb[raw_base + k], b[7:0]);
            rd_err = rd_err + 1;
          end
        end
        nreads = nreads + 1;
        mi = raw_base + len; raw_mode = 0;
        continue;
      end
      // flow control: never more than RING words ahead of what was consumed
      if (nwords > 0) begin
        while (sent_words + nwords > credit_k * 4096 + RING) @(negedge clk);
        sent_words = sent_words + nwords;
      end
      for (k = 0; k < len; k = k + 1) begin rc = $fscanf(fd, "%h", b); sendb(b[7:0]); end
      if (nrec == 0) begin wait (nrb >= 1); $display("ring config reply: %c", rb[0]); end
      nrec = nrec + 1;
    end
    $display("[%0t] stream sent: %0d records, %0d ring words", $time, nrec, sent_words); $fflush;
    wait (done_flag);
    #2000;
    for (k = 0; k < ngen; k = k + 1) if (toks[k] !== expv[1+k]) begin
      err = err + 1; $display("token %0d: got %0d exp %0d", k, toks[k], expv[1+k]);
    end
    if (nyexp > 0 || nyd > 0) begin
      for (k = 0; k < nyexp; k = k + 1) if (ydat[k] !== yexp[k]) begin
        if (rd_err < 8) $display("Y byte %0d: got %02x exp %02x", k, ydat[k], yexp[k]);
        rd_err = rd_err + 1;
      end
      if (nyd != nyexp) begin $display("Y: %0d data bytes, expected %0d", nyd, nyexp); rd_err = rd_err + 1; end
      $display("Y: %0d bytes in %0d chunks, interleaved with the run's messages", nyd, nychunks);
    end
    $display("%0d tokens, %0d errors, last credit %0d, sdram model errs %0d; %0d reads, %0d wrong bytes",
             ntok, err, credit_k, mem.errors, nreads, rd_err);
`ifdef SD_CARD
    $display("%0d card segments, %0d with CRC errors, card protocol errors %0d", nkdone, nkerr, card.errors);
    if (nkerr != 0 || card.errors != 0) err = err + 1;
`endif
    if (err == 0 && ntok >= ngen && mem.errors == 0 && rd_err == 0) $display("PASS"); else $display("FAIL");
    $finish;
  end
  integer tfd; initial tfd = $fopen("build/ring_t/rtl_trace.txt", "w");
  function [31:0] csum(input integer lo, input integer n);
    integer q; reg [31:0] acc; begin acc = 0; for (q = 0; q < n; q = q + 1) acc = acc + dut.scratch[lo + q]; csum = acc; end
  endfunction
  always @(posedge clk) if (dut.u_ctrl.st == 4'd6 && dut.u_ctrl.pos < 3)
    $fdisplay(tfd, "%0d %0d %0d %0d %0d %08x %08x s1=%08x s10=%08x s11=%08x", dut.u_ctrl.pos, dut.u_ctrl.L,
              dut.u_ctrl.H, dut.u_ctrl.pc, dut.ring_read, csum(0, 64), csum(64, 64),
              dut.u_ctrl.sreg[1], dut.u_ctrl.sreg[10], dut.u_ctrl.sreg[11]);
  initial begin #(`TIMEOUT_US * 1000.0);
    $display("TIMEOUT: ctrl st %0d pc %0d unit %0d pos %0d; ring written %0d read %0d; sent %0d credit %0d; mxu busy %0d dma st %0d",
      dut.u_ctrl.st, dut.u_ctrl.pc, dut.u_ctrl.unit, dut.u_ctrl.pos, dut.ring_written, dut.ring_read,
      sent_words, credit_k, dut.u_mxu.busy, dut.u_dma.st);
    dump_state;
    $finish; end
  task dump_state; begin
    $display("  units: mxu busy %0d, dma st %0d; ctrl unit %0d K %0d batch %0d L %0d H %0d; tree %0d run_pos %0d",
      dut.u_mxu.busy, dut.u_dma.st, dut.u_ctrl.unit, dut.u_ctrl.K, dut.u_ctrl.batch, dut.u_ctrl.L, dut.u_ctrl.H,
      dut.u_host.tree_en, dut.u_host.run_pos);
    $display("  sdram: ctrl st %0d cap_left %0d; dma sd_valid %0d; host valid %0d, unit valid %0d, grant h %0d u %0d, last_host %0d",
      dut.u_sd.st, dut.u_sd.cap_left, dut.u_dma.sd_valid, dut.h_sd_valid, dut.u_valid, dut.grant_h, dut.grant_u, dut.last_host);
    $display("  dma: a %0d ra %0d left %0d lb %0d burst_left %0d sd_len %0d sd_addr %0d rg %0d; sdram last cmd: r_addr %0d r_len %0d r_we %0d r_tag %0d cap_wait %0d cap_tag %0d",
      dut.u_dma.a, dut.u_dma.ra, dut.u_dma.left, dut.u_dma.lb, dut.u_dma.burst_left, dut.u_dma.sd_len, dut.u_dma.sd_addr,
      dut.u_dma.rg, dut.u_sd.r_addr, dut.u_sd.r_len, dut.u_sd.r_we, dut.u_sd.r_tag, dut.u_sd.cap_wait, dut.u_sd.cap_tag);
    $display("  imem[%0d] = %08x %08x %08x %08x; imem[0] = %08x %08x %08x %08x",
      dut.u_ctrl.pc, dut.imem3[dut.u_ctrl.pc], dut.imem2[dut.u_ctrl.pc], dut.imem1[dut.u_ctrl.pc], dut.imem0[dut.u_ctrl.pc],
      dut.imem3[0], dut.imem2[0], dut.imem1[0], dut.imem0[0]);
    $display("  host_if: hs %0d w_left %0d w_reserved %0d wf_cnt %0d w_issued %0d sd_valid %0d tmode %0d left %0d",
      dut.u_host.hs, dut.u_host.w_left, dut.u_host.w_reserved, dut.u_host.wf_cnt, dut.u_host.w_issued,
      dut.u_host.sd_valid, dut.u_host.tmode, dut.u_host.left);
    $display("  reads: y_on %0d y_cb %0d rd_wait %0d r_get %0d rep_n %0d msg_hi_pend %0d mq_qv %0d; Y bytes %0d of %0d sent, %0d chunks; reply bytes %0d parsed %0d",
      dut.u_host.y_on, dut.u_host.y_cb, dut.u_host.rd_wait, dut.u_host.r_get, dut.u_host.rep_n,
      dut.u_host.msg_hi_pend, dut.u_host.mq_qv, nyd, nyexp, nychunks, nrb, mi);
  end endtask
  // a stall: for 5 ms nothing moves - no ring words written or consumed, no
  // reply, the controller on the same instruction (a long batch computes for
  // milliseconds while the host waits for credits: its ring reads move)
  integer st_w = -1, st_r = -1, st_n = -1, st_pc = -1, st_t = 0;
  always #(1000000.0) begin
    if (dut.ring_written == st_w && dut.ring_read == st_r && nrb == st_n && dut.u_ctrl.pc == st_pc) begin
      st_t = st_t + 1;
      if (st_t == 5) begin
        $display("STALL at %0t: ctrl st %0d pc %0d pos %0d; ring written %0d read %0d; sent %0d credit %0d",
          $time, dut.u_ctrl.st, dut.u_ctrl.pc, dut.u_ctrl.pos, dut.ring_written, dut.ring_read, sent_words, credit_k);
        dump_state; $display("FAIL"); $finish;
      end
    end else st_t = 0;
    st_w = dut.ring_written; st_r = dut.ring_read; st_n = nrb; st_pc = dut.u_ctrl.pc;
  end
  initial forever begin #(2000000.0);
    $display("[%0t] pc %0d unit %0d pos %0d written %0d read %0d sent %0d", $time, dut.u_ctrl.pc, dut.u_ctrl.unit,
      dut.u_ctrl.pos, dut.ring_written, dut.ring_read, sent_words); $fflush; end
endmodule
