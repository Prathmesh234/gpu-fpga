`timescale 1ns/1ps

module tb_uart_echo;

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

    uart_echo #(
        .IDLE_GAP_CYCLES(8)
    ) dut (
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

    task send_and_expect_increment;
        input [7:0] value;
        begin
            while (host_tx_busy) @(posedge clk);

            @(negedge clk);
            host_byte = value;
            host_send = 1'b1;
            @(negedge clk);
            host_send = 1'b0;

            while (!reply_valid) @(posedge clk);
            if (reply_byte !== value + 1'b1) begin
                $fatal(
                    1,
                    "FAIL: sent 0x%02x, expected 0x%02x, received 0x%02x",
                    value,
                    value + 1'b1,
                    reply_byte
                );
            end
        end
    endtask

    integer i;

    initial begin
        $dumpfile("build/uart_echo.vcd");
        $dumpvars(0, tb_uart_echo);

        repeat (20) @(posedge clk);

        send_and_expect_increment(8'd41);
        send_and_expect_increment(8'h00);
        send_and_expect_increment(8'hFE);
        send_and_expect_increment(8'hFF);

        for (i = 0; i < 16; i = i + 1) begin
            send_and_expect_increment(i[7:0]);
        end

        $display("PASS: UART hardware top echoes every byte plus one");
        $finish;
    end

    initial begin
        repeat (400_000) @(posedge clk);
        $fatal(1, "FAIL: watchdog timeout");
    end

endmodule
