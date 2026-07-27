module uart_rx #(
    parameter CLK_FREQ = 27_000_000,
    parameter BAUD_RATE = 115_200
) (
    input  wire       clk,
    input  wire       rst,
    input  wire       rx,
    output reg  [7:0] byte_out,
    output reg        byte_valid
);

    localparam integer BIT_TICK = CLK_FREQ / BAUD_RATE;
    localparam integer HALF_TICK = BIT_TICK / 2;
    localparam [1:0] IDLE = 2'd0, START = 2'd1, DATA = 2'd2, STOP = 2'd3;

    reg [1:0] state;
    reg [15:0] tick;
    reg [2:0] bit_index;
    reg [7:0] shift_reg;
    reg rx_meta;
    reg rx_sync;

    always @(posedge clk) begin
        if (rst) begin
            rx_meta <= 1'b1;
            rx_sync <= 1'b1;
            state <= IDLE;
            tick <= 16'd0;
            bit_index <= 3'd0;
            shift_reg <= 8'd0;
            byte_out <= 8'd0;
            byte_valid <= 1'b0;
        end else begin
            rx_meta <= rx;
            rx_sync <= rx_meta;
            byte_valid <= 1'b0;

            case (state)
                IDLE: begin
                    tick <= 16'd0;
                    if (!rx_sync) begin
                        state <= START;
                    end
                end

                START: begin
                    if (tick == HALF_TICK) begin
                        tick <= 16'd0;
                        if (!rx_sync) begin
                            bit_index <= 3'd0;
                            state <= DATA;
                        end else begin
                            state <= IDLE;
                        end
                    end else begin
                        tick <= tick + 1'b1;
                    end
                end

                DATA: begin
                    if (tick == BIT_TICK - 1) begin
                        tick <= 16'd0;
                        shift_reg[bit_index] <= rx_sync;

                        if (bit_index == 3'd7) begin
                            state <= STOP;
                        end else begin
                            bit_index <= bit_index + 1'b1;
                        end
                    end else begin
                        tick <= tick + 1'b1;
                    end
                end

                STOP: begin
                    if (tick == BIT_TICK - 1) begin
                        tick <= 16'd0;
                        state <= IDLE;
                        byte_out <= shift_reg;
                        byte_valid <= 1'b1;
                    end else begin
                        tick <= tick + 1'b1;
                    end
                end

                default: state <= IDLE;
            endcase
        end
    end

endmodule
