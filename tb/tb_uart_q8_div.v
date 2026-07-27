`timescale 1ns/1ps

module tb_uart_q8_div;

    reg clk = 1'b0;
    reg host_send = 1'b0;
    reg [7:0] host_byte = 8'd0;

    wire host_tx_line;
    wire host_tx_busy;
    wire fpga_tx_line;
    wire [5:0] debug_leds;
    wire [7:0] reply_byte;
    wire reply_valid;

    uart_tx host_tx (
        .clk(clk),
        .rst(1'b0),
        .byte_in(host_byte),
        .send(host_send),
        .tx(host_tx_line),
        .busy(host_tx_busy)
    );

    uart_q8_div dut (
        .clk(clk),
        .uart_rx_in(host_tx_line),
        .uart_tx_out(fpga_tx_line),
        .debug_leds(debug_leds)
    );

    uart_rx host_rx (
        .clk(clk),
        .rst(1'b0),
        .rx(fpga_tx_line),
        .byte_out(reply_byte),
        .byte_valid(reply_valid)
    );

    always #5 clk = ~clk;

    task send_byte;
        input [7:0] value;
        begin
            while (host_tx_busy) @(posedge clk);
            @(negedge clk);
            host_byte = value;
            host_send = 1'b1;
            @(negedge clk);
            host_send = 1'b0;
        end
    endtask

    task divide_and_expect;
        input [15:0] input_dividend;
        input [15:0] input_divisor;
        input [15:0] expected_quotient;
        reg [15:0] actual_quotient;
        begin
            send_byte(input_dividend[15:8]);
            send_byte(input_dividend[7:0]);
            send_byte(input_divisor[15:8]);
            send_byte(input_divisor[7:0]);

            while (!reply_valid) @(posedge clk);
            actual_quotient[15:8] = reply_byte;
            @(posedge clk);
            while (!reply_valid) @(posedge clk);
            actual_quotient[7:0] = reply_byte;

            if (actual_quotient !== expected_quotient) begin
                $fatal(
                    1,
                    "FAIL: %04x / %04x expected %04x, received %04x",
                    input_dividend,
                    input_divisor,
                    expected_quotient,
                    actual_quotient
                );
            end
        end
    endtask

    initial begin
        $dumpfile("build/uart_q8_div.vcd");
        $dumpvars(0, tb_uart_q8_div);

        repeat (20) @(posedge clk);

        divide_and_expect(16'h0580, 16'h0200, 16'h02C0);
        divide_and_expect(16'hFD00, 16'h0200, 16'hFE80);
        divide_and_expect(16'h0100, 16'h0300, 16'h0055);

        $display("PASS: UART transported signed Q8.8 division requests and replies");
        $finish;
    end

    initial begin
        repeat (300_000) @(posedge clk);
        $fatal(1, "FAIL: watchdog timeout");
    end

endmodule
