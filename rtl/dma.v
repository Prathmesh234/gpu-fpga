module dma (
    input  wire        clk,
    input  wire        rst,
    input  wire [7:0]  rx_byte,
    input  wire        rx_valid,
    output reg  [7:0]  tx_byte,
    output reg         tx_send,
    input  wire        tx_busy,
    output reg  [11:0] mem_addr,
    output reg  [15:0] mem_wdata,
    output reg         mem_we,
    input  wire [15:0] mem_rdata,
    output reg         gpu_start,
    input  wire        core_busy
);

    localparam [7:0] MAGIC = 8'hA5;
    localparam [7:0] CMD_WRITE = 8'h01;
    localparam [7:0] CMD_READ = 8'h02;
    localparam [7:0] CMD_START = 8'h03;

    localparam [4:0] WAIT_MAGIC = 5'd0, COMMAND = 5'd1,
                     ADDR_HIGH = 5'd2, ADDR_LOW = 5'd3,
                     LENGTH_HIGH = 5'd4, LENGTH_LOW = 5'd5,
                     WRITE_HIGH = 5'd6, WRITE_LOW = 5'd7,
                     READ_WAIT = 5'd8, READ_CAPTURE = 5'd9,
                     SEND_HIGH = 5'd10, WAIT_HIGH_BUSY = 5'd11,
                     WAIT_HIGH_DONE = 5'd12, SEND_LOW = 5'd13,
                     WAIT_LOW_BUSY = 5'd14, WAIT_LOW_DONE = 5'd15;

    reg [4:0] state;
    reg [7:0] command;
    reg [7:0] address_high;
    reg [7:0] length_high;
    reg [7:0] payload_high;
    reg [11:0] current_addr;
    reg [15:0] words_remaining;
    reg [15:0] read_word;

    always @(posedge clk) begin
        if (rst) begin
            state <= WAIT_MAGIC;
            command <= 8'd0;
            address_high <= 8'd0;
            length_high <= 8'd0;
            payload_high <= 8'd0;
            current_addr <= 12'd0;
            words_remaining <= 16'd0;
            read_word <= 16'd0;
            tx_byte <= 8'd0;
            tx_send <= 1'b0;
            mem_addr <= 12'd0;
            mem_wdata <= 16'd0;
            mem_we <= 1'b0;
            gpu_start <= 1'b0;
        end else begin
            tx_send <= 1'b0;
            mem_we <= 1'b0;
            gpu_start <= 1'b0;

            case (state)
                WAIT_MAGIC: begin
                    if (rx_valid && !core_busy && (rx_byte == MAGIC)) begin
                        state <= COMMAND;
                    end
                end

                COMMAND: begin
                    if (core_busy) begin
                        state <= WAIT_MAGIC;
                    end else if (rx_valid) begin
                        if (
                            (rx_byte == CMD_WRITE) ||
                            (rx_byte == CMD_READ) ||
                            (rx_byte == CMD_START)
                        ) begin
                            command <= rx_byte;
                            state <= ADDR_HIGH;
                        end else begin
                            state <= WAIT_MAGIC;
                        end
                    end
                end

                ADDR_HIGH: begin
                    if (rx_valid) begin
                        address_high <= rx_byte;
                        state <= ADDR_LOW;
                    end
                end

                ADDR_LOW: begin
                    if (rx_valid) begin
                        current_addr <= {address_high[3:0], rx_byte};
                        state <= LENGTH_HIGH;
                    end
                end

                LENGTH_HIGH: begin
                    if (rx_valid) begin
                        length_high <= rx_byte;
                        state <= LENGTH_LOW;
                    end
                end

                LENGTH_LOW: begin
                    if (rx_valid) begin
                        words_remaining <= {length_high, rx_byte};

                        if (command == CMD_START) begin
                            gpu_start <= 1'b1;
                            state <= WAIT_MAGIC;
                        end else if ({length_high, rx_byte} == 16'd0) begin
                            state <= WAIT_MAGIC;
                        end else if (command == CMD_WRITE) begin
                            state <= WRITE_HIGH;
                        end else begin
                            mem_addr <= current_addr;
                            state <= READ_WAIT;
                        end
                    end
                end

                WRITE_HIGH: begin
                    if (rx_valid) begin
                        payload_high <= rx_byte;
                        state <= WRITE_LOW;
                    end
                end

                WRITE_LOW: begin
                    if (rx_valid) begin
                        mem_addr <= current_addr;
                        mem_wdata <= {payload_high, rx_byte};
                        mem_we <= 1'b1;
                        current_addr <= current_addr + 1'b1;

                        if (words_remaining == 16'd1) begin
                            words_remaining <= 16'd0;
                            state <= WAIT_MAGIC;
                        end else begin
                            words_remaining <= words_remaining - 1'b1;
                            state <= WRITE_HIGH;
                        end
                    end
                end

                READ_WAIT: begin
                    state <= READ_CAPTURE;
                end

                READ_CAPTURE: begin
                    read_word <= mem_rdata;
                    state <= SEND_HIGH;
                end

                SEND_HIGH: begin
                    if (!tx_busy) begin
                        tx_byte <= read_word[15:8];
                        tx_send <= 1'b1;
                        state <= WAIT_HIGH_BUSY;
                    end
                end

                WAIT_HIGH_BUSY: begin
                    if (tx_busy) begin
                        state <= WAIT_HIGH_DONE;
                    end
                end

                WAIT_HIGH_DONE: begin
                    if (!tx_busy) begin
                        state <= SEND_LOW;
                    end
                end

                SEND_LOW: begin
                    if (!tx_busy) begin
                        tx_byte <= read_word[7:0];
                        tx_send <= 1'b1;
                        state <= WAIT_LOW_BUSY;
                    end
                end

                WAIT_LOW_BUSY: begin
                    if (tx_busy) begin
                        state <= WAIT_LOW_DONE;
                    end
                end

                WAIT_LOW_DONE: begin
                    if (!tx_busy) begin
                        if (words_remaining == 16'd1) begin
                            words_remaining <= 16'd0;
                            state <= WAIT_MAGIC;
                        end else begin
                            words_remaining <= words_remaining - 1'b1;
                            current_addr <= current_addr + 1'b1;
                            mem_addr <= current_addr + 1'b1;
                            state <= READ_WAIT;
                        end
                    end
                end

                default: state <= WAIT_MAGIC;
            endcase
        end
    end

endmodule
