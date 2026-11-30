`default_nettype none
`timescale 1ns/1ps

// microSD card reader, SD bus mode (docs/microsd.md). Small by design: the host
// does the card's setup (it sends each 48-bit command frame with its CRC7
// already computed and reads the response back), the hardware only does what
// must be fast - streaming blocks off the data lines.
//
//   cmd_go    send cmd_frame on CMD; if resp_len != 0, wait for a response of
//             resp_len bits (48 or 136) and keep its last 48 in `resp`;
//             cmd_done pulses (resp = all ones after a timeout)
//   rd_go     send cmd_frame (a CMD18 at the first block), then deliver the
//             blocks that follow as byte_d/byte_v until `stop` (the consumer has
//             all it needs): the block in progress is read to its end, then
//             CMD12, then the card's busy signal; rd_done pulses. `hold` stops
//             the SD clock between blocks (the card waits). crc_err counts
//             blocks whose CRC16 (per data line) was wrong.
//   wide      4 data lines (after ACMD6), else DAT0 only
//   div       SD clock half-period in system clocks (>= 1): ~400 kHz for the
//             card's identification, then fast
//
// Timing: the card drives CMD and DAT after the falling SD clock edge, the
// reader samples them (registered once) just before the rising edge and drives
// CMD after the falling edge.
module sd_reader (
    input  wire        clk,
    input  wire        rst,
    input  wire [7:0]  div,
    input  wire        wide,
    input  wire        cmd_go,
    input  wire        rd_go,
    input  wire [47:0] cmd_frame,
    input  wire [7:0]  resp_len,
    input  wire        stop,
    input  wire        hold,
    output reg  [47:0] resp,
    output reg         cmd_done,
    output reg         rd_done,
    output reg  [7:0]  byte_d,
    output reg         byte_v,
    output reg  [7:0]  crc_err,
    output wire        busy,
    // pins
    output reg         sd_clk,
    output wire        sd_cmd_o,
    output wire        sd_cmd_oe,
    input  wire        sd_cmd_i,
    input  wire [3:0]  sd_dat_i
);
    localparam [47:0] CMD12 = 48'h4C_00000000_61;        // STOP_TRANSMISSION, CRC7 0x30

    localparam S_IDLE = 4'd0, S_TX = 4'd1, S_RESP = 4'd2, S_DSTART = 4'd3, S_DATA = 4'd4,
               S_CRC = 4'd5, S_GAP = 4'd6, S_STOPR = 4'd8, S_BUSY = 4'd9, S_HOLD = 4'd10;
    reg [3:0]  st;
    reg        reading;          // this command is a block read
    reg        stopping;         // the frame in flight is the read's CMD12
    assign busy = (st != S_IDLE);

    // ---- SD clock: toggles every `div` system clocks while running
    reg        run;              // clock enabled
    reg [7:0]  dcnt;
    wire       tick = run && (dcnt == 8'd0);
    wire       rise = tick && !sd_clk;      // sd_clk goes high this cycle: sample
    wire       fall = tick && sd_clk;       // sd_clk goes low this cycle: drive
    always @(posedge clk) begin
        if (rst) begin sd_clk <= 1'b0; dcnt <= 8'd0; end
        else if (run) begin
            dcnt <= (dcnt == 8'd0) ? div - 8'd1 : dcnt - 8'd1;
            if (tick) sd_clk <= !sd_clk;
        end
    end

    // inputs registered once
    reg       cmd_r;
    reg [3:0] dat_r;
    always @(posedge clk) begin cmd_r <= sd_cmd_i; dat_r <= sd_dat_i; end

    // ---- CMD out
    reg [47:0] sh;
    reg        cmd_drive;
    assign sd_cmd_o  = sh[47];
    assign sd_cmd_oe = cmd_drive;

    reg [8:0]  cnt;              // bits of the frame / response / nibbles of a block
    reg [7:0]  rlen;
    reg [6:0]  wait_cnt;         // N_CR timeout
    reg        nib_hi;           // 4-bit: the high nibble of a byte is in `half`
    reg [3:0]  half;
    reg [2:0]  bitn;             // 1-bit: bits of the current byte so far
    reg [15:0] crc [0:3];        // CRC16 per data line over the block's bits
    reg        crc_bad;
    integer    l;

    function automatic [15:0] crc16_step(input [15:0] c, input b);    // x^16 + x^12 + x^5 + 1
        crc16_step = {c[14:0], 1'b0} ^ ((b ^ c[15]) ? 16'h1021 : 16'h0000);
    endfunction

    always @(posedge clk) begin
        cmd_done <= 1'b0; rd_done <= 1'b0; byte_v <= 1'b0;
        if (rst) begin
            st <= S_IDLE; run <= 1'b0; cmd_drive <= 1'b0; sh <= {48{1'b1}}; crc_err <= 8'd0;
        end else case (st)
            S_IDLE: if (cmd_go || rd_go) begin
                sh <= cmd_frame; cnt <= 9'd48; rlen <= resp_len; reading <= rd_go;
                stopping <= 1'b0; run <= 1'b1; st <= S_TX;
            end
            // shift the frame out, one bit per falling edge (the first bit goes
            // out at the first falling edge, then each following one)
            S_TX: if (fall) begin
                if (!cmd_drive) cmd_drive <= 1'b1;               // bit 47 is on the line now
                else begin
                    sh <= {sh[46:0], 1'b1};
                    cnt <= cnt - 9'd1;
                    if (cnt == 9'd1) begin
                        cmd_drive <= 1'b0; wait_cnt <= 7'd0; cnt <= {1'b0, rlen};
                        resp <= {48{1'b1}};
                        if (stopping) begin cnt <= 9'd48; st <= S_STOPR; end      // CMD12 sent
                        else if (reading) begin
                            nib_hi <= 1'b0; bitn <= 3'd0; st <= S_DSTART;
                        end else if (rlen == 8'd0) begin run <= 1'b0; cmd_done <= 1'b1; st <= S_IDLE; end
                        else st <= S_RESP;
                    end
                end
            end
            // response: wait for its start bit (CMD low), then rlen bits in all
            S_RESP: if (rise) begin
                if (cnt == {1'b0, rlen} && cmd_r) begin
                    wait_cnt <= wait_cnt + 7'd1;
                    if (wait_cnt == 7'd127) begin run <= 1'b0; cmd_done <= 1'b1; st <= S_IDLE; end
                end else begin
                    resp <= {resp[46:0], cmd_r};
                    cnt <= cnt - 9'd1;
                    if (cnt == 9'd1) begin run <= 1'b0; cmd_done <= 1'b1; st <= S_IDLE; end
                end
            end
            // ---- a block read: the card's response on CMD is not needed
            S_DSTART: if (rise && !dat_r[0]) begin                // start bit
                cnt <= 9'd511;                                   // bytes of the block, counted down
                for (l = 0; l < 4; l = l + 1) crc[l] <= 16'd0;
                crc_bad <= 1'b0;
                st <= S_DATA;
            end
            S_DATA: if (rise) begin
                for (l = 0; l < 4; l = l + 1)
                    if (wide || l == 0) crc[l] <= crc16_step(crc[l], dat_r[l]);
                if (wide) begin
                    nib_hi <= !nib_hi;
                    if (!nib_hi) half <= dat_r;
                    else begin
                        byte_d <= {half, dat_r}; byte_v <= 1'b1;
                        cnt <= cnt - 9'd1;
                        if (cnt == 9'd0) begin cnt <= 9'd15; st <= S_CRC; end
                    end
                end else begin
                    half <= {half[2:0], dat_r[0]};
                    bitn <= bitn + 3'd1;
                    if (bitn == 3'd3) byte_d[7:4] <= {half[2:0], dat_r[0]};
                    if (bitn == 3'd7) begin
                        byte_d <= {byte_d[7:4], half[2:0], dat_r[0]}; byte_v <= 1'b1;
                        cnt <= cnt - 9'd1;
                        if (cnt == 9'd0) begin cnt <= 9'd15; st <= S_CRC; end
                    end
                end
            end
            // the CRC16 of each line, MSB first, against the computed one; then the end bit
            S_CRC: if (rise) begin
                for (l = 0; l < 4; l = l + 1)
                    if ((wide || l == 0) && dat_r[l] != crc[l][15]) crc_bad <= 1'b1;
                for (l = 0; l < 4; l = l + 1) crc[l] <= {crc[l][14:0], 1'b0};
                cnt <= cnt - 9'd1;
                if (cnt == 9'd0) st <= S_GAP;                    // this rise samples the end bit next
            end
            S_GAP: if (rise) begin                               // end bit
                if (crc_bad && crc_err != 8'hFF) crc_err <= crc_err + 8'd1;
                if (stop) begin sh <= CMD12; cnt <= 9'd48; stopping <= 1'b1; st <= S_TX; end
                else if (hold) begin run <= 1'b0; st <= S_HOLD; end   // the card waits while its clock is stopped
                else st <= S_DSTART;
            end
            S_HOLD: if (!hold) begin run <= 1'b1; st <= S_DSTART; end
            // CMD12's R1b response, then the busy signal on DAT0
            S_STOPR: if (rise) begin
                if (cnt == 9'd48 && cmd_r) begin
                    wait_cnt <= wait_cnt + 7'd1;
                    if (wait_cnt == 7'd127) st <= S_BUSY;
                end else begin
                    resp <= {resp[46:0], cmd_r};
                    cnt <= cnt - 9'd1;
                    if (cnt == 9'd1) st <= S_BUSY;
                end
            end
            S_BUSY: if (rise && dat_r[0]) begin run <= 1'b0; rd_done <= 1'b1; st <= S_IDLE; end
            default: st <= S_IDLE;
        endcase
    end
endmodule
