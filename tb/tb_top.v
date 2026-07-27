`timescale 1ns/1ps

module tb_top;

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

    top dut (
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

    task send_header;
        input [7:0] command;
        input [15:0] address;
        input [15:0] length;
        begin
            send_byte(8'hA5);
            send_byte(command);
            send_byte(address[15:8]);
            send_byte(address[7:0]);
            send_byte(length[15:8]);
            send_byte(length[7:0]);
        end
    endtask

    task receive_and_expect;
        input [7:0] expected;
        begin
            while (!reply_valid) @(posedge clk);
            if (reply_byte !== expected) begin
                $fatal(
                    1,
                    "FAIL: expected reply 0x%02x, received 0x%02x",
                    expected,
                    reply_byte
                );
            end
            @(posedge clk);
        end
    endtask

    initial begin
        $dumpfile("build/top.vcd");
        $dumpvars(0, tb_top);

        repeat (20) @(posedge clk);

        send_header(8'h01, 16'h0200, 16'd2);
        send_byte(8'hDE);
        send_byte(8'hAD);
        send_byte(8'hBE);
        send_byte(8'hEF);

        send_header(8'h02, 16'h0200, 16'd2);
        receive_and_expect(8'hDE);
        receive_and_expect(8'hAD);
        receive_and_expect(8'hBE);
        receive_and_expect(8'hEF);

        send_header(8'h03, 16'h0000, 16'd0);
        wait (dut.start_seen);
        if (!dut.start_seen) begin
            $fatal(1, "FAIL: START command was not visible at top level");
        end

        $display("PASS: top-level UART DMA round trip and START command");
        $finish;
    end

    initial begin
        repeat (300_000) @(posedge clk);
        $fatal(1, "FAIL: watchdog timeout");
    end

endmodule
