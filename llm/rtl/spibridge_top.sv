`default_nettype none
`timescale 1ns/1ps

// Host-driven SPI bridge to the microSD slot (SD SPI mode), for probing
// whether a card is present and what it answers. Commands (8 Mbaud UART):
//   'L'            CS low (asserted)          -> 'l'
//   'H'            CS high                    -> 'h'
//   'D' div[2]     SPI half-period in clocks  -> 'd'
//   'X' n[2] b[n]  shift n bytes out (MSB first), reply the n bytes read
//   'P' n[2]       n bytes of 0xFF with CS high (power-up clocks)
// Pins (Tang Nano 20K TF slot): CLK 83, CMD/MOSI 82, DAT0/MISO 84, DAT3/CS 81.
module spibridge_top #(
    parameter integer PLL_MHZ = 72,
    parameter integer BAUD    = 8_000_000
) (
    input  wire       clk,
    input  wire       uart_rx_in,
    output wire       uart_tx_out,
    output wire [5:0] led,
    output reg        sd_clk,
    output reg        sd_cmd,
    input  wire       sd_dat0,
    output reg        sd_dat3
);
    localparam integer CLK_HZ = PLL_MHZ * 1_000_000;
    wire sclk, lock, rst;
    sys_pll #(.PLL_MHZ(PLL_MHZ)) u_pll (.clkin(clk), .clkout(sclk), .lock(lock));
    por_reset u_por (.clk(sclk), .lock(lock), .rst(rst));
    wire [7:0] urxd; wire urxv;
    uart_rx_fast #(.CLK_HZ(CLK_HZ), .BAUD(BAUD)) u_rx (
        .clk(sclk), .rst(rst), .rx(uart_rx_in), .data(urxd), .valid(urxv), .frame_err());
    // RX FIFO: the host sends a whole command at once, SPI consumes slowly
    wire [7:0] rxd; wire rxq_v; wire rxv;
    reg  rx_take;
    fifo_fwft #(.W(8), .AW(10)) u_rxf (.clk(sclk), .rst(rst), .wdata(urxd), .wvalid(urxv), .wready(),
        .rdata(rxd), .rvalid(rxq_v), .rready(rx_take), .count());
    assign rxv = rxq_v && rx_take;
    reg [7:0] txd; reg txv; wire txr;
    // reply bytes go through a FIFO so 'X' can return many bytes
    wire [7:0] fq; wire fv, fr;
    fifo_fwft #(.W(8), .AW(9)) u_f (.clk(sclk), .rst(rst), .wdata(txd), .wvalid(txv), .wready(),
        .rdata(fq), .rvalid(fv), .rready(fr), .count());
    tx_throttle #(.CLK_HZ(CLK_HZ), .BAUD(BAUD), .GAP(1000)) u_tx (
        .clk(sclk), .rst(rst), .in_data(fq), .in_valid(fv), .in_ready(fr), .tx(uart_tx_out));

    reg [2:0]  miso_s;
    always @(posedge sclk) miso_s <= {miso_s[1:0], sd_dat0};

    localparam C_CMD = 0, C_ARG = 1, C_DATA = 2, C_SHIFT = 3;
    reg [1:0]  cs;
    reg [7:0]  cmd;
    reg [1:0]  ai;
    reg [15:0] arg, cnt, div, tick;
    reg [7:0]  osr, isr;
    reg [3:0]  bitn;
    reg        phase, keep_cs_high;

    always @(*) rx_take = (cs == C_CMD) || (cs == C_ARG) || (cs == C_DATA);
    always @(posedge sclk) begin
        txv <= 1'b0;
        if (rst) begin
            cs <= C_CMD; sd_clk <= 1'b0; sd_cmd <= 1'b1; sd_dat3 <= 1'b1; div <= 16'd90;
        end else case (cs)
            C_CMD: if (rxv) begin
                cmd <= rxd; ai <= 0;
                case (rxd)
                    "L": begin sd_dat3 <= 1'b0; txd <= "l"; txv <= 1'b1; end
                    "H": begin sd_dat3 <= 1'b1; txd <= "h"; txv <= 1'b1; end
                    "D", "X", "P": cs <= C_ARG;
                    default: ;
                endcase
            end
            C_ARG: if (rxv) begin
                arg <= {rxd, arg[15:8]}; ai <= ai + 1'b1;
                if (ai == 2'd1) begin
                    if (cmd == "D") begin div <= {rxd, arg[15:8]}; txd <= "d"; txv <= 1'b1; cs <= C_CMD; end
                    else begin
                        cnt <= {rxd, arg[15:8]};
                        if (cmd == "P") begin keep_cs_high <= 1'b1; sd_dat3 <= 1'b1; osr <= 8'hFF;
                                              bitn <= 0; tick <= 0; phase <= 0;
                                              cs <= ({rxd, arg[15:8]} == 0) ? C_CMD : C_SHIFT; end
                        else begin keep_cs_high <= 1'b0; cs <= ({rxd, arg[15:8]} == 0) ? C_CMD : C_DATA; end
                    end
                end
            end
            C_DATA: if (rxv) begin osr <= rxd; bitn <= 0; tick <= 0; phase <= 0; cs <= C_SHIFT; end
            // mode 0: MOSI changes while SCK low, sampled on the rising edge
            C_SHIFT: begin
                sd_cmd <= osr[7];
                if (tick != div) tick <= tick + 1'b1;
                else begin
                    tick <= 0;
                    if (!phase) begin sd_clk <= 1'b1; isr <= {isr[6:0], miso_s[2]}; phase <= 1'b1; end
                    else begin
                        sd_clk <= 1'b0; phase <= 1'b0; osr <= {osr[6:0], 1'b1}; bitn <= bitn + 1'b1;
                        if (bitn == 4'd7) begin
                            cnt <= cnt - 1'b1;
                            if (!keep_cs_high) begin txd <= isr; txv <= 1'b1; end
                            if (cnt == 1) cs <= C_CMD;
                            else if (keep_cs_high) begin osr <= 8'hFF; bitn <= 0; end
                            else cs <= C_DATA;
                        end
                    end
                end
            end
        endcase
    end
    reg [23:0] hb;
    always @(posedge sclk) hb <= hb + 1'b1;
    assign led = ~{hb[23], ~sd_dat3, miso_s[2], 3'b000};
endmodule
