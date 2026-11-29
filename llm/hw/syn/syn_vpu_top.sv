`default_nettype none
// Synthesis-only wrapper for a standalone resource / Fmax check of the VPU:
//   NOPACK=1 FREQ=100 SRCS="hw/syn/syn_vpu_top.sv hw/rtl/vpu/vpu.sv hw/rtl/vpu/fp32_units.sv hw/rtl/vpu/fp32_tables.sv hw/rtl/board/pll.sv" \
//     bash hw/build.sh syn_vpu_top vpu_syn
// The VPU is clocked from sys_pll (hw/rtl/board/pll.sv) like the real top level.
// Commands and SCRATCH read data come from xorshift generators, every output
// is folded into the LEDs, so nothing can be optimised away. No SCRATCH /
// XBUF memories are instantiated (those belong to the top level).
module syn_vpu_top #(parameter integer PLL_MHZ = 99) (
    input  wire       clk,
    input  wire       uart_rx_in,
    output wire       uart_tx_out,
    output wire [5:0] led
);
    wire sclk, lock;
    sys_pll #(.PLL_MHZ(PLL_MHZ)) u_pll (.clkin(clk), .clkout(sclk), .lock(lock));
    reg [63:0] x0 = 64'h9E3779B97F4A7C15, x1 = 64'hD1B54A32D192ED03, x2 = 64'h8CB92BA72F3D8DD7;
    always @(posedge sclk) begin
        x0 <= x0 ^ (x0 << 13) ^ ((x0 ^ (x0 << 13)) >> 7) ^ {63'd0, uart_rx_in};
        x1 <= x1 ^ (x1 << 17) ^ ((x1 ^ (x1 << 17)) >> 9);
        x2 <= x2 ^ (x2 << 11) ^ ((x2 ^ (x2 << 11)) >> 5);
    end
    reg [7:0] por = 8'd0;
    always @(posedge sclk) if (!(&por)) por <= por + 8'd1;
    wire rst = ~(&por) | ~lock;

    wire        busy, done, sp_re, sp_we, xb_we;
    wire [31:0] r, sp_wdata;
    wire [12:0] sp_raddr, sp_waddr;
    wire [13:0] xb_waddr;
    wire [7:0]  xb_wdata;
    vpu #(.AW(13)) u_vpu (
        .clk(sclk), .rst(rst), .start(x0[0] & ~busy), .op(x0[6:1]), .dst(x0[19:7]), .a(x0[32:20]),
        .b(x0[45:33]), .n(x0[59:46]), .ds(x1[1:0]), .as_(x1[3:2]), .bs(x1[5:4]), .bswap(x1[6]),
        .s(x1[38:7]), .t({x1[63:39], x2[6:0]}),
        .busy(busy), .done(done), .r(r),
        .sp_raddr(sp_raddr), .sp_re(sp_re), .sp_rdata(x2[63:32]),
        .sp_we(sp_we), .sp_waddr(sp_waddr), .sp_wdata(sp_wdata),
        .xb_we(xb_we), .xb_waddr(xb_waddr), .xb_wdata(xb_wdata));

    wire [119:0] all = {busy, done, sp_re, sp_we, xb_we, r, sp_wdata, sp_raddr, sp_waddr, xb_waddr, xb_wdata,
                        3'd0};
    reg  [5:0]   acc = 6'd0;
    integer i;
    reg  [5:0]   f;
    always @(*) begin
        f = 6'd0;
        for (i = 0; i < 120; i = i + 1) f[i % 6] = f[i % 6] ^ all[i];
    end
    always @(posedge sclk) acc <= acc ^ f;
    assign led = acc;
    assign uart_tx_out = ^acc;
endmodule
`default_nettype wire
