`timescale 1ns/1ps

module tb_q8_divider;

    reg clk = 1'b0;
    reg rst = 1'b1;
    reg start = 1'b0;
    reg [15:0] dividend = 16'd0;
    reg [15:0] divisor = 16'd0;

    wire [15:0] quotient;
    wire busy;
    wire done;
    wire divide_by_zero;
    wire overflow;

    q8_divider dut (
        .clk(clk),
        .rst(rst),
        .start(start),
        .dividend(dividend),
        .divisor(divisor),
        .quotient(quotient),
        .busy(busy),
        .done(done),
        .divide_by_zero(divide_by_zero),
        .overflow(overflow)
    );

    always #5 clk = ~clk;

    task divide_and_expect;
        input [15:0] input_dividend;
        input [15:0] input_divisor;
        input [15:0] expected_quotient;
        input expected_zero;
        input expected_overflow;
        begin
            while (busy) @(posedge clk);
            @(negedge clk);
            dividend = input_dividend;
            divisor = input_divisor;
            start = 1'b1;
            @(negedge clk);
            start = 1'b0;

            while (!done) @(posedge clk);
            if (
                quotient !== expected_quotient ||
                divide_by_zero !== expected_zero ||
                overflow !== expected_overflow
            ) begin
                $fatal(
                    1,
                    "FAIL: %04x / %04x returned %04x zero=%b overflow=%b",
                    input_dividend,
                    input_divisor,
                    quotient,
                    divide_by_zero,
                    overflow
                );
            end
        end
    endtask

    initial begin
        $dumpfile("build/q8_divider.vcd");
        $dumpvars(0, tb_q8_divider);

        repeat (4) @(posedge clk);
        @(negedge clk);
        rst = 1'b0;

        divide_and_expect(16'h0580, 16'h0200, 16'h02C0, 1'b0, 1'b0);
        divide_and_expect(16'hFD00, 16'h0200, 16'hFE80, 1'b0, 1'b0);
        divide_and_expect(16'h0100, 16'h0300, 16'h0055, 1'b0, 1'b0);
        divide_and_expect(16'h6400, 16'h0080, 16'h7FFF, 1'b0, 1'b1);
        divide_and_expect(16'h9C00, 16'h0080, 16'h8000, 1'b0, 1'b1);
        divide_and_expect(16'h0100, 16'h0000, 16'h0000, 1'b1, 1'b0);

        $display("PASS: signed Q8.8 divider handles normal, signed, overflow, and zero cases");
        $finish;
    end

    initial begin
        repeat (1_000) @(posedge clk);
        $fatal(1, "FAIL: watchdog timeout");
    end

endmodule
