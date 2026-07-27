module q8_divider (
    input  wire        clk,
    input  wire        rst,
    input  wire        start,
    input  wire [15:0] dividend,
    input  wire [15:0] divisor,
    output reg  [15:0] quotient,
    output reg         busy,
    output reg         done,
    output reg         divide_by_zero,
    output reg         overflow
);

    reg [23:0] numerator;
    reg [15:0] denominator;
    reg [16:0] remainder;
    reg [23:0] quotient_magnitude;
    reg [4:0] iterations_remaining;
    reg negative_result;

    wire [15:0] dividend_magnitude =
        dividend[15] ? (~dividend + 1'b1) : dividend;
    wire [15:0] divisor_magnitude =
        divisor[15] ? (~divisor + 1'b1) : divisor;
    wire [16:0] shifted_remainder = {remainder[15:0], numerator[23]};
    wire quotient_bit =
        shifted_remainder >= {1'b0, denominator};
    wire [16:0] next_remainder =
        quotient_bit
            ? shifted_remainder - {1'b0, denominator}
            : shifted_remainder;
    wire [23:0] next_quotient_magnitude =
        {quotient_magnitude[22:0], quotient_bit};

    always @(posedge clk) begin
        if (rst) begin
            quotient <= 16'd0;
            busy <= 1'b0;
            done <= 1'b0;
            divide_by_zero <= 1'b0;
            overflow <= 1'b0;
            numerator <= 24'd0;
            denominator <= 16'd0;
            remainder <= 17'd0;
            quotient_magnitude <= 24'd0;
            iterations_remaining <= 5'd0;
            negative_result <= 1'b0;
        end else begin
            done <= 1'b0;

            if (start && !busy) begin
                divide_by_zero <= 1'b0;
                overflow <= 1'b0;

                if (divisor == 16'd0) begin
                    quotient <= 16'd0;
                    divide_by_zero <= 1'b1;
                    done <= 1'b1;
                end else begin
                    numerator <= {dividend_magnitude, 8'd0};
                    denominator <= divisor_magnitude;
                    remainder <= 17'd0;
                    quotient_magnitude <= 24'd0;
                    iterations_remaining <= 5'd24;
                    negative_result <= dividend[15] ^ divisor[15];
                    busy <= 1'b1;
                end
            end else if (busy) begin
                numerator <= {numerator[22:0], 1'b0};
                remainder <= next_remainder;
                quotient_magnitude <= next_quotient_magnitude;

                if (iterations_remaining == 5'd1) begin
                    busy <= 1'b0;
                    done <= 1'b1;
                    iterations_remaining <= 5'd0;

                    if (negative_result) begin
                        if (next_quotient_magnitude > 24'd32768) begin
                            quotient <= 16'h8000;
                            overflow <= 1'b1;
                        end else begin
                            quotient <=
                                (~next_quotient_magnitude[15:0]) + 1'b1;
                        end
                    end else if (next_quotient_magnitude > 24'd32767) begin
                        quotient <= 16'h7FFF;
                        overflow <= 1'b1;
                    end else begin
                        quotient <= next_quotient_magnitude[15:0];
                    end
                end else begin
                    iterations_remaining <= iterations_remaining - 1'b1;
                end
            end
        end
    end

endmodule
