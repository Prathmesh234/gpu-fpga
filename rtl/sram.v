module sram (
    input  wire        clk,
    input  wire [11:0] addr,
    input  wire [15:0] wdata,
    input  wire        we,
    output reg  [15:0] rdata
);

    reg [15:0] mem [0:4095];

    always @(posedge clk) begin
        if (we) begin
            mem[addr] <= wdata;
            rdata <= wdata;
        end else begin
            rdata <= mem[addr];
        end
    end

endmodule
