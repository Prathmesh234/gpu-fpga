`default_nettype none
`timescale 1ns/1ps

// 27 MHz crystal -> sys clock through the GW2A rPLL.
//   CLKOUT = 27 * (FBDIV+1)/(IDIV+1),  VCO = CLKOUT * ODIV  (500..1250 MHz)
// Presets (select with PLL_MHZ):
//   54 : 27*2/1, ODIV 16 (VCO 864)       -- the repo's proven-safe clock
//   67 : 27*5/2, ODIV 8  (VCO 540)       -- 67.5 MHz
//   72 : 27*8/3, ODIV 8  (VCO 576)       -- exact for 12/6/4/3/2/1 Mbaud
//   81 : 27*3/1, ODIV 8  (VCO 648)
//   90 : 27*10/3,ODIV 8  (VCO 720)
//   96 : 27*32/9,ODIV 8  (VCO 768)
//   99 : 27*11/3,ODIV 8  (VCO 792)
//  108 : 27*4/1, ODIV 8  (VCO 864)
// In simulation (no SYNTH) the module is a pass-through.
module sys_pll #(
    parameter integer PLL_MHZ = 72
) (
    input  wire clkin,
    output wire clkout,
    output wire lock
);
`ifdef SYNTH
    // PLL_MHZ 67 means 67.5 MHz (27 * 5/2)
    localparam integer IDIV = (PLL_MHZ == 72) ? 2 : (PLL_MHZ == 96) ? 8 :
                              (PLL_MHZ == 90) ? 2 : (PLL_MHZ == 99) ? 2 : (PLL_MHZ == 67) ? 1 : 0;
    localparam integer FBDIV = (PLL_MHZ == 54) ? 1 : (PLL_MHZ == 72) ? 7 :
                               (PLL_MHZ == 81) ? 2 : (PLL_MHZ == 96) ? 31 :
                               (PLL_MHZ == 90) ? 9 : (PLL_MHZ == 99) ? 10 :
                               (PLL_MHZ == 108) ? 3 : (PLL_MHZ == 67) ? 4 : 1;
    localparam integer ODIV = (PLL_MHZ == 54) ? 16 : 8;
    rPLL #(
        .FCLKIN("27"),
        .IDIV_SEL(IDIV),
        .FBDIV_SEL(FBDIV),
        .ODIV_SEL(ODIV),
        .DYN_IDIV_SEL("false"),
        .DYN_FBDIV_SEL("false"),
        .DYN_ODIV_SEL("false"),
        .PSDA_SEL("0000"),
        .DYN_DA_EN("false"),
        .DUTYDA_SEL("1000"),
        .CLKOUT_FT_DIR(1'b1),
        .CLKOUTP_FT_DIR(1'b1),
        .CLKOUT_DLY_STEP(0),
        .CLKOUTP_DLY_STEP(0),
        .CLKFB_SEL("internal"),
        .CLKOUT_BYPASS("false"),
        .CLKOUTP_BYPASS("false"),
        .CLKOUTD_BYPASS("false"),
        .DYN_SDIV_SEL(2),
        .CLKOUTD_SRC("CLKOUT"),
        .CLKOUTD3_SRC("CLKOUT"),
        .DEVICE("GW2A-18C")
    ) u_rpll (
        .CLKOUT(clkout), .LOCK(lock), .CLKOUTP(), .CLKOUTD(), .CLKOUTD3(),
        .RESET(1'b0), .RESET_P(1'b0), .CLKIN(clkin), .CLKFB(1'b0),
        .FBDSEL(6'b0), .IDSEL(6'b0), .ODSEL(6'b0), .PSDA(4'b0),
        .DUTYDA(4'b0), .FDLY(4'b0)
    );
`else
    assign clkout = clkin;
    assign lock   = 1'b1;
`endif
endmodule

// Power-on reset: held until the PLL locks plus 2^N cycles.
module por_reset #(parameter integer N = 8) (
    input  wire clk,
    input  wire lock,
    output reg  rst
);
    reg [N-1:0] c = 0;
    initial rst = 1'b1;
    always @(posedge clk) begin
        if (!lock) begin c <= 0; rst <= 1'b1; end
        else if (!(&c)) begin c <= c + 1'b1; rst <= 1'b1; end
        else rst <= 1'b0;
    end
endmodule
