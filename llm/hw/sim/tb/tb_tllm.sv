// Full-chip test, resident model: loads the SDRAM image, program and prompt of
// a compiled llama2.c model (hw/sim/vectors/gen_sys_test.py) into the chip
// (hw/rtl/tllm_top.sv) and the SDRAM model, starts generation over the real
// UART and checks every token against the instruction-set simulator's.
// Run: make sim-resident.
`timescale 1ns/1ps
module tb;
  reg clk = 0; always #6.944 clk = ~clk;      // 72 MHz
  localparam integer BAUD = 8_000_000;
  localparam real BIT_NS = 1e9 / BAUD;
  reg rx = 1; wire tx; wire [5:0] led;
  wire sck, cke, cs, cas, ras, wen; wire [3:0] dqm; wire [10:0] a; wire [1:0] ba; wire [31:0] dq;
  tllm_top #(.PLL_MHZ(72), .BAUD(BAUD), .RD_LAT(2), .TX_GAP(20)) dut (
    .clk(clk), .uart_rx_in(rx), .uart_tx_out(tx), .led(led),
    .O_sdram_clk(sck), .O_sdram_cke(cke), .O_sdram_cs_n(cs), .O_sdram_cas_n(cas),
    .O_sdram_ras_n(ras), .O_sdram_wen_n(wen), .O_sdram_dqm(dqm), .O_sdram_addr(a),
    .O_sdram_ba(ba), .IO_sdram_dq(dq));
  sdram_model #(.T_AC(5.4)) mem (.clk(sck), .cke(cke), .cs_n(cs), .ras_n(ras), .cas_n(cas),
    .we_n(wen), .ba(ba), .a(a), .dqm(dqm), .dq(dq));
  task send(input [7:0] b); integer i; begin
    rx = 0; #(BIT_NS); for (i=0;i<8;i=i+1) begin rx = b[i]; #(BIT_NS); end rx = 1; #(BIT_NS);
  end endtask
  reg [7:0] got [0:4095]; integer ng = 0;
  initial begin : rxp
    integer i; reg [7:0] b;
    forever begin
      @(negedge tx); #(BIT_NS*1.5);
      for (i=0;i<8;i=i+1) begin b[i] = tx; #(BIT_NS); end
      got[ng] = b; ng = ng + 1;
      $display("[%0t us] rx byte %0d = %02h  (pos %0d, pc %0d)", $time/1000, ng, b, dut.u_ctrl.pos, dut.u_ctrl.pc); $fflush;
    end
  end
  initial begin : watchdog
    integer lastpc; integer same;
    #(`TIMEOUT_US * 1000.0);
    $display("TIMEOUT: ctrl st %0d pc %0d unit %0d pos %0d, mxu busy %0d dma st %0d vpu busy %0d",
             dut.u_ctrl.st, dut.u_ctrl.pc, dut.u_ctrl.unit, dut.u_ctrl.pos, dut.u_mxu.busy, dut.u_dma.st, dut.u_vpu.busy);
    $finish;
  end
  initial begin : progress
    forever begin
      #(2000000.0);
      $display("[%0t us] ctrl pc %0d unit %0d pos %0d running %0d", $time/1000, dut.u_ctrl.pc, dut.u_ctrl.unit, dut.u_ctrl.pos, dut.u_ctrl.running); $fflush;
    end
  end
  reg [15:0] tv [0:4095];
  integer plen, ngen, k, err, t0;
  initial begin
    mem.zero(); $readmemh("build/sys_t/sdram.hex", mem.mem);
    $readmemh("build/sys_t/imem0.hex", dut.imem0); $readmemh("build/sys_t/imem1.hex", dut.imem1);
    $readmemh("build/sys_t/imem2.hex", dut.imem2); $readmemh("build/sys_t/imem3.hex", dut.imem3);
    $readmemh("build/sys_t/test.hex", tv);
    plen = tv[0]; ngen = tv[1];
    #320000;                                   // SDRAM init (210 us)
    send("E"); wait (ng == 1);
    $display("alive: %c", got[0]);
    send("G"); send(plen[7:0]); send(plen[15:8]); send(ngen[7:0]); send(ngen[15:8]);
    for (k = 0; k < plen; k = k + 1) begin send(tv[2+k][7:0]); send(tv[2+k][15:8]); end
    t0 = $time;
    wait (ng == 1 + 2 * (ngen + 1));
    #1000;
    err = 0;
    for (k = 0; k < ngen; k = k + 1) begin
      $display("token %0d: got %0d exp %0d  (t=%0.1f us)", k, {got[2+2*k], got[1+2*k]}, tv[2+plen+k], 0.0);
      if ({got[2+2*k], got[1+2*k]} !== tv[2+plen+k]) err = err + 1;
    end
    $display("end marker %h%h, %0d token errors, sdram model errs %0d, %.1f us for prompt+gen",
             got[2+2*ngen], got[1+2*ngen], err, mem.errors, ($time - t0) / 1000.0);
    $display("cycles total %0d vpu %0d mxu %0d dma %0d", dut.cyc_total, dut.cyc_vpu, dut.cyc_mxu, dut.cyc_dma);
    if (err == 0 && mem.errors == 0) $display("PASS"); else $display("FAIL");
    $finish;
  end
endmodule
