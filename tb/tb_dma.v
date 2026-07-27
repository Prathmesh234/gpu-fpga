`timescale 1ns/1ps

module tb_dma;

    reg clk = 1'b0;
    reg rst = 1'b1;
    reg [7:0] rx_byte = 8'd0;
    reg rx_valid = 1'b0;
    reg tx_busy = 1'b0;

    wire [7:0] tx_byte;
    wire tx_send;
    wire [11:0] mem_addr;
    wire [15:0] mem_wdata;
    wire mem_we;
    wire [15:0] mem_rdata;
    wire gpu_start;

    reg [2:0] tx_busy_count = 3'd0;
    reg [7:0] transmitted [0:15];
    integer transmitted_count = 0;
    integer start_count = 0;

    dma dut (
        .clk(clk),
        .rst(rst),
        .rx_byte(rx_byte),
        .rx_valid(rx_valid),
        .tx_byte(tx_byte),
        .tx_send(tx_send),
        .tx_busy(tx_busy),
        .mem_addr(mem_addr),
        .mem_wdata(mem_wdata),
        .mem_we(mem_we),
        .mem_rdata(mem_rdata),
        .gpu_start(gpu_start),
        .core_busy(1'b0)
    );

    sram memory (
        .clk(clk),
        .addr(mem_addr),
        .wdata(mem_wdata),
        .we(mem_we),
        .rdata(mem_rdata)
    );

    always #5 clk = ~clk;

    always @(posedge clk) begin
        if (rst) begin
            tx_busy <= 1'b0;
            tx_busy_count <= 3'd0;
            transmitted_count <= 0;
            start_count <= 0;
        end else begin
            if (gpu_start) begin
                start_count <= start_count + 1;
            end

            if (tx_busy_count != 3'd0) begin
                tx_busy_count <= tx_busy_count - 1'b1;
                if (tx_busy_count == 3'd1) begin
                    tx_busy <= 1'b0;
                end
            end else if (tx_send) begin
                transmitted[transmitted_count] <= tx_byte;
                transmitted_count <= transmitted_count + 1;
                tx_busy <= 1'b1;
                tx_busy_count <= 3'd3;
            end
        end
    end

    task send_byte;
        input [7:0] value;
        begin
            @(negedge clk);
            rx_byte = value;
            rx_valid = 1'b1;
            @(negedge clk);
            rx_valid = 1'b0;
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

    initial begin
        $dumpfile("build/dma.vcd");
        $dumpvars(0, tb_dma);

        repeat (4) @(posedge clk);
        @(negedge clk);
        rst = 1'b0;

        send_byte(8'h00);
        send_header(8'h01, 16'h0123, 16'd2);
        send_byte(8'hAB);
        send_byte(8'hCD);
        send_byte(8'h12);
        send_byte(8'h34);
        repeat (4) @(posedge clk);

        if (
            memory.mem[12'h123] !== 16'hABCD ||
            memory.mem[12'h124] !== 16'h1234
        ) begin
            $fatal(1, "FAIL: WRITE command did not populate SRAM correctly");
        end

        send_header(8'h02, 16'h0123, 16'd2);
        wait (transmitted_count == 4);
        wait (!tx_busy);
        repeat (3) @(posedge clk);
        #1;
        if (
            transmitted[0] !== 8'hAB ||
            transmitted[1] !== 8'hCD ||
            transmitted[2] !== 8'h12 ||
            transmitted[3] !== 8'h34
        ) begin
            $fatal(1, "FAIL: READ command returned incorrect byte order/data");
        end

        send_header(8'h03, 16'h0000, 16'd0);
        repeat (3) @(posedge clk);
        if (start_count !== 1) begin
            $fatal(1, "FAIL: START command produced %0d pulses", start_count);
        end

        send_header(8'h7F, 16'h0000, 16'd0);
        send_header(8'h02, 16'h0124, 16'd1);
        wait (transmitted_count == 6);
        wait (!tx_busy);
        repeat (3) @(posedge clk);
        #1;
        if (
            transmitted[4] !== 8'h12 ||
            transmitted[5] !== 8'h34
        ) begin
            $fatal(1, "FAIL: DMA did not resynchronize after unknown command");
        end

        $display("PASS: DMA WRITE, READ, START, byte order, and resynchronization");
        $finish;
    end

    initial begin
        repeat (2_000) @(posedge clk);
        $fatal(1, "FAIL: watchdog timeout");
    end

endmodule
