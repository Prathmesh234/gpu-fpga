module top (
    input  wire       clk,
    input  wire       uart_rx_in,
    output wire       uart_tx_out,
    output wire [5:0] debug_leds
);

    reg [3:0] por = 4'd0;
    wire rst = !(&por);

    always @(posedge clk) begin
        if (rst) begin
            por <= por + 1'b1;
        end
    end

    wire [7:0] rx_byte;
    wire rx_valid;
    wire [7:0] tx_byte;
    wire tx_send;
    wire tx_busy;
    wire [11:0] mem_addr;
    wire [15:0] mem_wdata;
    wire mem_we;
    wire [15:0] mem_rdata;
    wire gpu_start;

    reg [23:0] heartbeat;
    reg start_seen;

    uart_rx receiver (
        .clk(clk),
        .rst(rst),
        .rx(uart_rx_in),
        .byte_out(rx_byte),
        .byte_valid(rx_valid)
    );

    uart_tx transmitter (
        .clk(clk),
        .rst(rst),
        .byte_in(tx_byte),
        .send(tx_send),
        .tx(uart_tx_out),
        .busy(tx_busy)
    );

    dma loader (
        .clk(clk),
        .rst(rst),
        .rx_byte(rx_byte),
        .rx_valid(rx_valid),
        .tx_byte(tx_byte),
        .tx_send(tx_send),
        .tx_busy(tx_busy),
        .mem_addr(mem_addr),
        .mem_wdata(mem_wdata),
        .mem_we(mem_we),
        .mem_rdata(mem_rdata),
        .gpu_start(gpu_start),
        .core_busy(1'b0)
    );

    sram memory (
        .clk(clk),
        .addr(mem_addr),
        .wdata(mem_wdata),
        .we(mem_we),
        .rdata(mem_rdata)
    );

    always @(posedge clk) begin
        if (rst) begin
            heartbeat <= 24'd0;
            start_seen <= 1'b0;
        end else begin
            heartbeat <= heartbeat + 1'b1;
            if (gpu_start) begin
                start_seen <= 1'b1;
            end
        end
    end

    assign debug_leds =
        ~{2'b00, start_seen, mem_we, tx_busy, heartbeat[23]};

endmodule
