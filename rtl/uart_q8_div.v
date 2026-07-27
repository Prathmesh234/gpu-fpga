module uart_q8_div (
    input  wire       clk,
    input  wire       uart_rx_in,
    output wire       uart_tx_out,
    output wire [5:0] debug_leds
);

    localparam [3:0] RECEIVE = 4'd0, START_DIV = 4'd1,
                     WAIT_DIV = 4'd2, SEND_HIGH = 4'd3,
                     WAIT_HIGH_BUSY = 4'd4, WAIT_HIGH_DONE = 4'd5,
                     SEND_LOW = 4'd6, WAIT_LOW_BUSY = 4'd7,
                     WAIT_LOW_DONE = 4'd8;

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
    wire divider_busy;
    wire divider_done;
    wire divide_by_zero;
    wire overflow;
    wire [15:0] quotient;

    reg [1:0] input_index;
    reg [15:0] dividend;
    reg [15:0] divisor;
    reg divider_start;
    reg [7:0] tx_byte;
    reg tx_send;
    reg [3:0] state;

    uart_rx receiver (
        .clk(clk),
        .rst(rst),
        .rx(uart_rx_in),
        .byte_out(rx_byte),
        .byte_valid(rx_valid)
    );

    q8_divider divider (
        .clk(clk),
        .rst(rst),
        .start(divider_start),
        .dividend(dividend),
        .divisor(divisor),
        .quotient(quotient),
        .busy(divider_busy),
        .done(divider_done),
        .divide_by_zero(divide_by_zero),
        .overflow(overflow)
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
            input_index <= 2'd0;
            dividend <= 16'd0;
            divisor <= 16'd0;
            divider_start <= 1'b0;
            tx_byte <= 8'd0;
            tx_send <= 1'b0;
            state <= RECEIVE;
        end else begin
            divider_start <= 1'b0;
            tx_send <= 1'b0;

            case (state)
                RECEIVE: begin
                    if (rx_valid) begin
                        case (input_index)
                            2'd0: dividend[15:8] <= rx_byte;
                            2'd1: dividend[7:0] <= rx_byte;
                            2'd2: divisor[15:8] <= rx_byte;
                            2'd3: begin
                                divisor[7:0] <= rx_byte;
                                state <= START_DIV;
                            end
                        endcase
                        input_index <= input_index + 1'b1;
                    end
                end

                START_DIV: begin
                    divider_start <= 1'b1;
                    state <= WAIT_DIV;
                end

                WAIT_DIV: begin
                    if (divider_done) begin
                        state <= SEND_HIGH;
                    end
                end

                SEND_HIGH: begin
                    if (!tx_busy) begin
                        tx_byte <= quotient[15:8];
                        tx_send <= 1'b1;
                        state <= WAIT_HIGH_BUSY;
                    end
                end

                WAIT_HIGH_BUSY: begin
                    if (tx_busy) begin
                        state <= WAIT_HIGH_DONE;
                    end
                end

                WAIT_HIGH_DONE: begin
                    if (!tx_busy) begin
                        state <= SEND_LOW;
                    end
                end

                SEND_LOW: begin
                    if (!tx_busy) begin
                        tx_byte <= quotient[7:0];
                        tx_send <= 1'b1;
                        state <= WAIT_LOW_BUSY;
                    end
                end

                WAIT_LOW_BUSY: begin
                    if (tx_busy) begin
                        state <= WAIT_LOW_DONE;
                    end
                end

                WAIT_LOW_DONE: begin
                    if (!tx_busy) begin
                        input_index <= 2'd0;
                        state <= RECEIVE;
                    end
                end

                default: state <= RECEIVE;
            endcase
        end
    end

    assign debug_leds =
        ~{1'b0, overflow, divide_by_zero, divider_busy, tx_busy, rx_valid};

endmodule
