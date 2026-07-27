`timescale 1ns/1ps

module tb_sram;

    reg clk = 1'b0;
    reg [11:0] addr = 12'd0;
    reg [15:0] wdata = 16'd0;
    reg we = 1'b0;
    wire [15:0] rdata;

    sram dut (
        .clk(clk),
        .addr(addr),
        .wdata(wdata),
        .we(we),
        .rdata(rdata)
    );

    always #5 clk = ~clk;

    task write_word;
        input [11:0] write_addr;
        input [15:0] write_data;
        begin
            @(negedge clk);
            addr = write_addr;
            wdata = write_data;
            we = 1'b1;
            @(posedge clk);
            #1;
            if (rdata !== write_data) begin
                $fatal(1, "FAIL: write-first rdata was 0x%04x", rdata);
            end
            @(negedge clk);
            we = 1'b0;
        end
    endtask

    task read_and_expect;
        input [11:0] read_addr;
        input [15:0] expected;
        begin
            @(negedge clk);
            addr = read_addr;
            @(posedge clk);
            #1;
            if (rdata !== expected) begin
                $fatal(
                    1,
                    "FAIL: address 0x%03x returned 0x%04x, expected 0x%04x",
                    read_addr,
                    rdata,
                    expected
                );
            end
        end
    endtask

    initial begin
        $dumpfile("build/sram.vcd");
        $dumpvars(0, tb_sram);

        write_word(12'h123, 16'hABCD);
        write_word(12'hFFF, 16'h55AA);
        read_and_expect(12'h123, 16'hABCD);
        read_and_expect(12'hFFF, 16'h55AA);

        $display("PASS: SRAM provides 4096x16 synchronous write-first storage");
        $finish;
    end

    initial begin
        repeat (100) @(posedge clk);
        $fatal(1, "FAIL: watchdog timeout");
    end

endmodule
