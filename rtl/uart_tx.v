module uart_tx #(
    parameter BAUD_LIMIT = 234
) (
    input  wire       clk,
    input  wire       rst,
    input  wire [7:0] byte_in,
    input  wire       send,
    output reg        tx,
    output reg        busy
);

    localparam [1:0] IDLE = 2'd0, START = 2'd1, DATA = 2'd2, STOP = 2'd3;

    reg [1:0] state;
    reg [15:0] clock_count;
    reg [2:0] bit_index;
    reg [7:0] shift_register;

    always @(posedge clk) begin
        if (rst) begin
            state <= IDLE;
            tx <= 1'b1;
            busy <= 1'b0;
            clock_count <= 16'd0;
            bit_index <= 3'd0;
            shift_register <= 8'd0;
        end else begin
            case (state)
                IDLE: begin
                    tx <= 1'b1;
                    busy <= 1'b0;
                    clock_count <= 16'd0;
                    bit_index <= 3'd0;

                    if (send) begin
                        shift_register <= byte_in;
                        busy <= 1'b1;
                        state <= START;
                    end
                end

                START: begin
                    tx <= 1'b0;
                    if (clock_count < BAUD_LIMIT - 1) begin
                        clock_count <= clock_count + 1'b1;
                    end else begin
                        clock_count <= 16'd0;
                        state <= DATA;
                    end
                end

                DATA: begin
                    tx <= shift_register[bit_index];
                    if (clock_count < BAUD_LIMIT - 1) begin
                        clock_count <= clock_count + 1'b1;
                    end else begin
                        clock_count <= 16'd0;
                        if (bit_index < 3'd7) begin
                            bit_index <= bit_index + 1'b1;
                        end else begin
                            state <= STOP;
                        end
                    end
                end

                STOP: begin
                    tx <= 1'b1;
                    if (clock_count < BAUD_LIMIT - 1) begin
                        clock_count <= clock_count + 1'b1;
                    end else begin
                        clock_count <= 16'd0;
                        state <= IDLE;
                    end
                end

                default: state <= IDLE;
            endcase
        end
    end

endmodule
