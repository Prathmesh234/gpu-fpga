module uart_echo #(
    parameter integer IDLE_GAP_CYCLES = 2_700_000
) (
    input  wire       clk,
    input  wire       uart_rx_in,
    output wire       uart_tx_out,
    output wire [5:0] debug_leds
);

    localparam [1:0] RECEIVE = 2'd0, LAUNCH = 2'd1,
                     WAIT_BUSY = 2'd2, WAIT_DONE = 2'd3;

    reg [3:0] por = 4'd0;
    wire rst = !(&por);

    always @(posedge clk) begin
        if (rst) begin
            por <= por + 1'b1;
        end
    end

    wire [7:0] rx_byte;
    wire rx_valid;
    wire tx_busy;
    reg [7:0] tx_byte;
    reg tx_send;

    reg [7:0] reply_fifo [0:1023];
    reg [9:0] write_pointer;
    reg [9:0] read_pointer;
    reg [10:0] queued_bytes;
    reg [21:0] idle_counter;
    reg [1:0] state;
    reg rx_seen;
    reg tx_seen;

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

    always @(posedge clk) begin
        if (rst) begin
            tx_byte <= 8'd0;
            tx_send <= 1'b0;
            write_pointer <= 10'd0;
            read_pointer <= 10'd0;
            queued_bytes <= 11'd0;
            idle_counter <= 22'd0;
            state <= RECEIVE;
            rx_seen <= 1'b0;
            tx_seen <= 1'b0;
        end else begin
            tx_send <= 1'b0;

            case (state)
                RECEIVE: begin
                    if (rx_valid) begin
                        reply_fifo[write_pointer] <= rx_byte + 1'b1;
                        write_pointer <= write_pointer + 1'b1;
                        queued_bytes <= queued_bytes + 1'b1;
                        idle_counter <= 22'd0;
                        rx_seen <= 1'b1;
                    end else if (queued_bytes != 11'd0) begin
                        if (idle_counter == IDLE_GAP_CYCLES - 1) begin
                            idle_counter <= 22'd0;
                            state <= LAUNCH;
                        end else begin
                            idle_counter <= idle_counter + 1'b1;
                        end
                    end
                end

                LAUNCH: begin
                    if (!tx_busy && (queued_bytes != 11'd0)) begin
                        tx_byte <= reply_fifo[read_pointer];
                        tx_send <= 1'b1;
                        read_pointer <= read_pointer + 1'b1;
                        queued_bytes <= queued_bytes - 1'b1;
                        tx_seen <= 1'b1;
                        state <= WAIT_BUSY;
                    end
                end

                WAIT_BUSY: begin
                    if (tx_busy) begin
                        state <= WAIT_DONE;
                    end
                end

                WAIT_DONE: begin
                    if (!tx_busy) begin
                        if (queued_bytes != 11'd0) begin
                            state <= LAUNCH;
                        end else begin
                            state <= RECEIVE;
                        end
                    end
                end

                default: state <= RECEIVE;
            endcase
        end
    end

    assign debug_leds = ~{3'b000, tx_busy, tx_seen, rx_seen};

endmodule
