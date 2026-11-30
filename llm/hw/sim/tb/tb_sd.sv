`timescale 1ns/1ps
// sd_reader against the behavioural card (hw/sim/models/sd_card_model.sv):
// the card's whole setup done the way the host does it (each command frame
// with its CRC7 computed here), then multi-block reads in 1-bit and 4-bit mode
// compared byte for byte - with reads that stop mid-block, a consumer that
// holds the clock between blocks, and a corrupted bit that the CRC16 check
// must catch.
module tb;
  reg clk = 0; always #9.26 clk = ~clk;         // 54 MHz
  reg rst = 1;
  wire sd_clk, cmd_o, cmd_oe; wire sd_cmd; wire [3:0] sd_dat;
  pullup (sd_cmd); pullup (sd_dat[0]); pullup (sd_dat[1]); pullup (sd_dat[2]); pullup (sd_dat[3]);
  assign sd_cmd = cmd_oe ? cmd_o : 1'bz;
  sd_card_model #(.BYTES(65536)) card (.clk(sd_clk), .cmd(sd_cmd), .dat(sd_dat));

  reg [7:0] div = 8'd8; reg wide = 0; reg cmd_go = 0, rd_go = 0, hold = 0;
  reg [47:0] frame; reg [7:0] rlen; reg [23:0] nbytes; reg stop = 0;
  wire [47:0] resp; wire cmd_done, rd_done, byte_v, busy; wire [7:0] byte_d, crc_err;
  sd_reader dut (.clk(clk), .rst(rst), .div(div), .wide(wide), .cmd_go(cmd_go), .rd_go(rd_go),
    .cmd_frame(frame), .resp_len(rlen), .stop(stop), .hold(hold), .resp(resp),
    .cmd_done(cmd_done), .rd_done(rd_done), .byte_d(byte_d), .byte_v(byte_v), .crc_err(crc_err),
    .busy(busy), .sd_clk(sd_clk), .sd_cmd_o(cmd_o), .sd_cmd_oe(cmd_oe), .sd_cmd_i(sd_cmd), .sd_dat_i(sd_dat));

  function automatic [47:0] mk(input [5:0] idx, input [31:0] arg);   // a frame with its CRC7
    reg [39:0] h; integer i; reg [6:0] c; reg fb;
    begin
      h = {2'b01, idx, arg}; c = 0;
      for (i = 39; i >= 0; i = i - 1) begin fb = h[i] ^ c[6]; c = {c[5:0], 1'b0}; if (fb) c = c ^ 7'h09; end
      mk = {h, c, 1'b1};
    end
  endfunction

  integer err = 0;
  task automatic command(input [5:0] idx, input [31:0] arg, input [7:0] len);
    begin
      @(negedge clk); frame = mk(idx, arg); rlen = len; cmd_go = 1; @(negedge clk); cmd_go = 0;
      wait (cmd_done); @(negedge clk);
      if (len != 0 && resp[47:46] !== 2'b00) begin
        err = err + 1; $display("CMD%0d: no response (%012x)", idx, resp);
      end
    end
  endtask

  // a read: compare the delivered bytes with the card's memory
  integer got, first_err;
  reg [31:0] rd_blk;
  // the consumer: takes nbytes bytes, then raises stop (as host_if does)
  always @(posedge clk) if (byte_v && !stop) begin
    if (byte_d !== card.mem[rd_blk * 512 + got]) begin
      if (first_err < 0) first_err = got;
      err = err + 1;
    end
    got = got + 1;
    if (got == nbytes) stop <= 1;
  end
  task automatic read(input [31:0] blk, input [23:0] n, input integer hold_every);
    integer t;
    begin
      @(negedge clk); got = 0; first_err = -1; rd_blk = blk; stop = 0;
      frame = mk(6'd18, blk); nbytes = n; rd_go = 1; @(negedge clk); rd_go = 0;
      t = 0;
      while (!rd_done) begin
        @(negedge clk); t = t + 1;
        if (hold_every != 0) hold = ((t / hold_every) % 2 == 1);   // the consumer stalls now and then
      end
      hold = 0;
      if (got != n) begin err = err + 1; $display("read %0d bytes at block %0d: got %0d", n, blk, got); end
      if (first_err >= 0) $display("read at block %0d: first wrong byte %0d", blk, first_err);
      $display("read %0d bytes at block %0d (%s, hold %0d): %0d errors so far, crc_err %0d, blocks sent %0d",
               n, blk, wide ? "4-bit" : "1-bit", hold_every, err, crc_err, card.blocks_sent);
    end
  endtask

  integer i, tries;
  initial begin
    for (i = 0; i < 65536; i = i + 1) card.mem[i] = (i * 37 + (i >> 9) * 11) & 8'hFF;
    repeat (4) @(negedge clk); rst = 0;
    // ---- identification at a slow clock, as the host does it
    command(6'd0, 32'h0, 8'd0);
    command(6'd8, 32'h1AA, 8'd48);
    if (resp[19:8] !== 12'h1AA) begin err = err + 1; $display("CMD8 echo %03x", resp[19:8]); end
    tries = 0;
    do begin
      command(6'd55, 32'h0, 8'd48);
      command(6'd41, 32'h40FF8000, 8'd48);
      tries = tries + 1;
    end while (!resp[39] && tries < 10);
    if (!resp[39] || !resp[38]) begin err = err + 1; $display("ACMD41: not ready / not SDHC (%012x)", resp); end
    command(6'd2, 32'h0, 8'd136);
    command(6'd3, 32'h0, 8'd48);
    command(6'd7, {resp[39:24], 16'h0}, 8'd48);
    $display("card ready after %0d ACMD41s, RCA %04x, model errors %0d", tries, card.rca, card.errors);
    // ---- 1-bit reads at a faster clock
    div = 8'd2;
    read(32'd3, 24'd700, 0);                 // stops inside the second block
    // ---- 4-bit mode
    command(6'd55, {card.rca, 16'h0}, 8'd48);
    command(6'd6, 32'h2, 8'd48);
    wide = 1;
    read(32'd10, 24'd2048, 0);               // 4 whole blocks
    read(32'd20, 24'd1300, 0);               // 2.5 blocks
    read(32'd40, 24'd3000, 300);             // the consumer holds the clock between blocks
    div = 8'd1;
    read(32'd60, 24'd5000, 0);               // the fastest clock: half the system clock
    // ---- a corrupted bit must show up as a CRC error
    fork
      read(32'd80, 24'd512, 0);
      begin
        wait (card.k == 100); @(negedge sd_clk); #1 force card.dat_o[2] = ~card.dat_o[2];
        @(posedge sd_clk); #1 release card.dat_o[2];
      end
    join
    if (crc_err !== 8'd1) begin err = err + 1; $display("crc_err %0d after the corrupted block (want 1)", crc_err); end
    else err = err - (first_err >= 0 ? 1 : 0);   // the corrupted byte itself is expected to differ
    $display("%0d errors, card protocol errors %0d, crc_err %0d", err, card.errors, crc_err);
    if (err == 0 && card.errors == 0) $display("PASS"); else $display("FAIL");
    $finish;
  end
  initial begin #50_000_000; $display("TIMEOUT: reader st %0d", dut.st); $display("FAIL"); $finish; end
endmodule
