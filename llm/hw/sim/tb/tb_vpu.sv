`timescale 1ns/1ps
// Testbench for hw/rtl/vpu/vpu.sv, driven by llm/hw/sim/test_vpu.py.
//   +SP=<hex>   8192 initial SCRATCH words      +XB=<hex>  16384 initial XBUF bytes
//   +CMD=<hex>  one command per line (38 hex digits):
//               op[8] dst[16] a[16] b[16] n[16] ds[4] as[4] bs[4] bswap[4] s[32] t[32]
//   +NCMD=<n>   +OUT=<bin>  +SEED=<int>
// Output (little-endian 32-bit words): per command r, cycles (start -> done),
// then a snapshot of SCRATCH (8192 words) and XBUF (16384 bytes = 4096 words).
// Checks the handshake: busy from start to done, done a 1-cycle pulse, no
// SCRATCH/XBUF traffic while idle, no read of an address being written.
`ifndef NCMDMAX
`define NCMDMAX 4096
`endif
module tb_vpu;
    reg clk = 1'b0;
    always #5 clk = ~clk;
    reg rst = 1'b1;

    reg  [31:0]  sp [0:8191];
    reg  [7:0]   xb [0:16383];
    reg  [151:0] cmd [0:`NCMDMAX-1];
    reg  [31:0]  sp_rdata = 32'd0;

    reg          start = 1'b0;
    reg  [5:0]   op = 6'd0;
    reg  [12:0]  dst = 13'd0, a = 13'd0, b = 13'd0;
    reg  [13:0]  n = 14'd0;
    reg  [1:0]   ds = 2'd0, as_ = 2'd0, bs = 2'd0;
    reg          bswap = 1'b0;
    reg  [31:0]  s = 32'd0, t = 32'd0;
    wire         busy, done;
    wire [31:0]  r;
    wire [12:0]  sp_raddr, sp_waddr;
    wire         sp_re, sp_we, xb_we;
    wire [31:0]  sp_wdata;
    wire [13:0]  xb_waddr;
    wire [7:0]   xb_wdata;

    vpu #(.AW(13)) dut (
        .clk(clk), .rst(rst), .start(start), .op(op), .dst(dst), .a(a), .b(b), .n(n),
        .ds(ds), .as_(as_), .bs(bs), .bswap(bswap), .s(s), .t(t),
        .busy(busy), .done(done), .r(r),
        .sp_raddr(sp_raddr), .sp_re(sp_re), .sp_rdata(sp_rdata),
        .sp_we(sp_we), .sp_waddr(sp_waddr), .sp_wdata(sp_wdata),
        .xb_we(xb_we), .xb_waddr(xb_waddr), .xb_wdata(xb_wdata));

    // memories: 1-cycle synchronous read, write port
    always @(posedge clk) begin
        if (sp_re) sp_rdata <= sp[sp_raddr];
        if (sp_we) sp[sp_waddr] <= sp_wdata;
        if (xb_we) xb[xb_waddr] <= xb_wdata;
    end

    // protocol checks
    integer errors = 0, rw_same = 0, dones = 0;
    reg     done_d = 1'b0;
    always @(posedge clk) if (!rst) begin
        if (done) dones = dones + 1;
        done_d <= done;
        if (done && done_d) begin errors = errors + 1; $display("ERR %0t: done longer than 1 cycle", $time); end
        if (done && busy) begin errors = errors + 1; $display("ERR %0t: done with busy", $time); end
        if (!busy && !done && (sp_we || sp_re || xb_we)) begin
            errors = errors + 1; $display("ERR %0t: memory traffic while idle", $time);
        end
        if (sp_re && sp_we && sp_raddr == sp_waddr) rw_same = rw_same + 1;
        if (busy && (^sp_raddr === 1'bx) && sp_re) begin errors = errors + 1; $display("ERR: X read address"); end
        if (sp_we && (^sp_wdata === 1'bx)) begin errors = errors + 1; $display("ERR %0t: X write data", $time); end
    end

    integer ncmd, ci, i, fd, seed, cyc, gap, lim;
    reg [1023:0] fsp, fxb, fcmd, fout;
    reg [151:0] c;
    reg [31:0] rr [0:`NCMDMAX-1];
    integer    cc [0:`NCMDMAX-1];
    initial begin
        if (!$value$plusargs("NCMD=%d", ncmd)) ncmd = 0;
        if (!$value$plusargs("SEED=%d", seed)) seed = 1;
        if (!$value$plusargs("SP=%s", fsp)) fsp = "sp.hex";
        if (!$value$plusargs("XB=%s", fxb)) fxb = "xb.hex";
        if (!$value$plusargs("CMD=%s", fcmd)) fcmd = "cmd.hex";
        if (!$value$plusargs("OUT=%s", fout)) fout = "out.bin";
        $readmemh(fsp, sp);
        $readmemh(fxb, xb);
        if (ncmd > 0) $readmemh(fcmd, cmd, 0, ncmd - 1);
        fd = $fopen(fout, "wb");
        repeat (3) @(posedge clk);
        rst <= 1'b0;
        @(posedge clk);
        for (ci = 0; ci < ncmd; ci = ci + 1) begin
            // 0..3 idle cycles (0 = start in the cycle right after done) with garbage inputs
            gap = {$random(seed)} % 4;
            repeat (gap) begin
                {op, dst, a, b} <= {$random(seed), $random(seed)};
                {n, ds, as_, bs, bswap} <= $random(seed);
                s <= $random(seed); t <= $random(seed);
                @(posedge clk);
            end
            c = cmd[ci];
            start <= 1'b1;
            op <= c[149:144]; dst <= c[140:128]; a <= c[124:112]; b <= c[108:96]; n <= c[93:80];
            ds <= c[77:76]; as_ <= c[73:72]; bs <= c[69:68]; bswap <= c[64]; s <= c[63:32]; t <= c[31:0];
            @(posedge clk);
            start <= 1'b0;
            {op, dst, a, b} <= {$random(seed), $random(seed)};
            {n, ds, as_, bs, bswap} <= $random(seed);
            s <= $random(seed); t <= $random(seed);
            cyc = 1;
            lim = 200 + 4 * c[93:80];
            while (!done && cyc < lim) begin
                @(posedge clk);
                cyc = cyc + 1;
                // a spurious start while certainly busy must be ignored
                start <= (cyc == 3 && c[93:80] >= 14'd16 && c[149:144] < 6'd32 && ({$random(seed)} % 2));
                if (!busy && !done) begin errors = errors + 1; $display("ERR cmd %0d: busy low before done", ci); end
            end
            start <= 1'b0;
            if (!done) begin errors = errors + 1; $display("ERR cmd %0d: timeout", ci); end
            rr[ci] = r;
            cc[ci] = cyc;
            // snapshot (the last write landed with the edge that raised done)
            $fwrite(fd, "%u%u", rr[ci], cc[ci]);
            for (i = 0; i < 8192; i = i + 1) $fwrite(fd, "%u", sp[i]);
            for (i = 0; i < 16384; i = i + 4) $fwrite(fd, "%u", {xb[i+3], xb[i+2], xb[i+1], xb[i]});
        end
        repeat (4) @(posedge clk);
        $fclose(fd);
        if (dones != ncmd) begin errors = errors + 1; $display("ERR: %0d done pulses for %0d commands", dones, ncmd); end
        $display("tb_vpu: %0d commands, %0d protocol errors, %0d same-address read/write cycles",
                 ncmd, errors, rw_same);
        $finish;
    end
endmodule
