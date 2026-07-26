`timescale 1ns/1ps

module tb_uart_loopback;

    localparam integer BAUD_DIV = 234;

    reg clk = 1'b0;
    reg rst = 1'b1;
    reg send = 1'b0;
    reg [7:0] byte_in = 8'd0;

    wire serial_line;
    wire tx_busy;
    wire [7:0] byte_out;
    wire byte_valid;

    uart_tx tx_dut (
        .clk(clk),
        .rst(rst),
        .byte_in(byte_in),
        .send(send),
        .tx(serial_line),
        .busy(tx_busy)
    );

    uart_rx rx_dut (
        .clk(clk),
        .rst(rst),
        .rx(serial_line),
        .byte_out(byte_out),
        .byte_valid(byte_valid)
    );

    always #5 clk = ~clk;

    task send_and_expect;
        input [7:0] value;
        begin
            while (tx_busy) @(posedge clk);

            @(negedge clk);
            byte_in = value;
            send = 1'b1;
            @(negedge clk);
            send = 1'b0;

            while (!byte_valid) @(posedge clk);
            if (byte_out !== value) begin
                $fatal(
                    1,
                    "FAIL: sent 0x%02x, received 0x%02x",
                    value,
                    byte_out
                );
            end
        end
    endtask

    integer i;

    initial begin
        $dumpfile("build/uart_loopback.vcd");
        $dumpvars(0, tb_uart_loopback);

        repeat (4) @(posedge clk);
        @(negedge clk);
        rst = 1'b0;

        send_and_expect(8'h00);
        send_and_expect(8'h29);
        send_and_expect(8'hA5);
        send_and_expect(8'hFF);

        for (i = 0; i < 32; i = i + 1) begin
            send_and_expect(i[7:0]);
        end

        $display("PASS: UART loopback preserved directed and back-to-back bytes");
        $finish;
    end

    initial begin
        repeat (100_000) @(posedge clk);
        $fatal(1, "FAIL: watchdog timeout");
    end

endmodule
