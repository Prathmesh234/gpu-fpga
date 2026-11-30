`timescale 1ns/1ps
// Behavioural microSD card in SD bus mode, enough of the SD Physical Layer
// spec to verify the chip's card reader (docs/microsd.md):
//   - commands on CMD: 48-bit frames (start 0, transmission 1, index, argument,
//     CRC7, end 1), sampled on the rising clock edge; a bad CRC7 or framing is
//     counted in `errors` and not answered
//   - responses R1/R1b/R3/R6/R7 (48 bits) and R2 (136 bits), driven after the
//     falling edge, CRC7 as specified (R3 and R2's CRC field per the spec)
//   - initialisation: CMD0, CMD8, CMD55 + ACMD41 (busy for the first two tries,
//     then ready, SDHC), CMD2, CMD3, CMD7, CMD55 + ACMD6 (bus width 1 or 4)
//   - reads: CMD17 (one block), CMD18 (blocks until CMD12); SDHC block
//     addressing; per block a start bit on the data lines, 512 bytes (4-bit
//     mode: a nibble per clock, high nibble first, DAT3 = MSB), a CRC16 per
//     line, an end bit; CMD12 ends a multi-block read at once
// Data comes from `mem`, loaded by the testbench ($readmemh, one byte a line).
// The card only advances on clock edges, so the host may stop the clock
// between blocks (or anywhere) to throttle it.
module sd_card_model #(
    parameter integer BYTES = 1 << 20
) (
    input  wire       clk,
    inout  wire       cmd,
    inout  wire [3:0] dat
);
    reg [7:0] mem [0:BYTES-1];
    integer errors = 0;
    integer blocks_sent = 0;

    reg       cmd_oe = 1'b0, cmd_o = 1'b1;
    reg [3:0] dat_oe = 4'b0, dat_o = 4'hF;
    assign cmd = cmd_oe ? cmd_o : 1'bz;
    genvar g;
    generate for (g = 0; g < 4; g = g + 1) begin : d
        assign dat[g] = dat_oe[g] ? dat_o[g] : 1'bz;
    end endgenerate

    // ---------------------------------------------------------------- CRCs
    // CRC7 (x^7 + x^3 + 1) of the top n bits of `bits`, MSB first
    function automatic [6:0] crc7_n(input [119:0] bits, input integer n);
        integer i; reg [6:0] c; reg fb;
        begin
            c = 7'd0;
            for (i = n - 1; i >= 0; i = i - 1) begin
                fb = bits[i] ^ c[6];
                c = {c[5:0], 1'b0};
                if (fb) c = c ^ 7'h09;
            end
            crc7_n = c;
        end
    endfunction
    function automatic [6:0] crc7(input [39:0] bits);          // a command / 48-bit response
        crc7 = crc7_n({80'd0, bits}, 40);
    endfunction

    function automatic [15:0] crc16_step(input [15:0] c, input b);   // x^16 + x^12 + x^5 + 1
        reg fb;
        begin
            fb = b ^ c[15];
            crc16_step = {c[14:0], 1'b0} ^ (fb ? 16'h1021 : 16'h0000);
        end
    endfunction

    // ---------------------------------------------------------------- state
    reg        app = 1'b0;            // the next command is an application command
    reg        wide = 1'b0;           // 4 data lines (after ACMD6 with argument 2)
    reg        selected = 1'b0;
    reg [15:0] rca = 16'hB368;
    integer    acmd41_tries = 0;
    reg        reading = 1'b0;        // a block read is running on the data lines
    reg        multi = 1'b0;          // CMD18: until CMD12
    reg [31:0] rd_block;

    task automatic send_bits(input integer n, input [135:0] bits);   // MSB first, bits[n-1] first
        integer i;
        begin
            for (i = n - 1; i >= 0; i = i - 1) begin
                @(negedge clk); cmd_oe = 1'b1; cmd_o = bits[i];
            end
            @(negedge clk); cmd_oe = 1'b0; cmd_o = 1'b1;
        end
    endtask

    task automatic respond48(input [5:0] idx, input [31:0] payload, input crc_ok);
        reg [39:0] head;
        begin
            repeat (2) @(posedge clk);                   // N_CR
            head = {1'b0, 1'b0, idx, payload};
            send_bits(48, {88'd0, head, crc_ok ? crc7(head) : 7'h7F, 1'b1});
        end
    endtask

    task automatic respond136(input [119:0] reg_body);   // R2: CID or CSD with its internal CRC7
        begin
            repeat (2) @(posedge clk);
            send_bits(136, {1'b0, 1'b0, 6'b111111, reg_body, crc7_n(reg_body, 120), 1'b1});
        end
    endtask

    // R1 card status: READY_FOR_DATA, state = tran (4) when selected, else stby (3)
    function automatic [31:0] status;
        input dummy;
        status = {19'd0, (selected ? 4'd4 : 4'd3), 1'b1, 2'b00, app, 5'd0};
    endfunction

    // ---------------------------------------------------------------- commands
    reg [47:0] f;
    integer i;
    initial begin : commands
        forever begin
            @(posedge clk);
            if (cmd !== 1'b0) continue;                   // wait for a start bit
            f[47] = 1'b0;
            for (i = 46; i >= 0; i = i - 1) begin @(posedge clk); f[i] = cmd; end
            if (f[46] !== 1'b1 || f[0] !== 1'b1 || f[7:1] !== crc7(f[47:8])) begin
                errors = errors + 1;
                $display("[%0t] sd_card_model: bad command frame %012x (crc7 want %02x)", $time, f, crc7(f[47:8]));
                continue;
            end
            dispatch(f[45:40], f[39:8]);
        end
    end

    task automatic dispatch(input [5:0] idx, input [31:0] arg);
        reg was_app;
        begin
            was_app = app; app = 1'b0;
            if (was_app) case (idx)
                6'd41: begin                                       // ACMD41: OCR, busy twice
                    acmd41_tries = acmd41_tries + 1;
                    respond48(6'b111111, {(acmd41_tries > 2), 1'b1, 6'd0, 24'hFF8000}, 1'b0);
                end
                6'd6:  begin wide = (arg[1:0] == 2'b10); respond48(idx, status(0), 1'b1); end
                default: begin errors = errors + 1; $display("sd_card_model: ACMD%0d not modelled", idx); end
            endcase
            else case (idx)
                6'd0:  begin selected = 1'b0; wide = 1'b0; acmd41_tries = 0; reading = 1'b0; end
                6'd8:  respond48(idx, {20'd0, arg[11:0]}, 1'b1);   // echo voltage + check pattern
                6'd55: begin respond48(idx, status(0) | 32'h20, 1'b1); app = 1'b1; end
                6'd2:  respond136({8'h03, "SD", "TLLM0", 8'h10, 32'h12345678, 4'd0, 12'h1A1});
                6'd3:  respond48(idx, {rca, 16'h0500}, 1'b1);
                6'd7:  begin selected = (arg[31:16] == rca); respond48(idx, status(0), 1'b1); end
                6'd16: respond48(idx, status(0), 1'b1);           // SDHC: block length is fixed
                6'd17, 6'd18: begin
                    respond48(idx, status(0), 1'b1);
                    rd_block = arg; multi = (idx == 6'd18); reading = 1'b1;
                end
                6'd12: begin reading = 1'b0; respond48(idx, status(0), 1'b1); end
                default: begin errors = errors + 1; $display("sd_card_model: CMD%0d not modelled", idx); end
            endcase
        end
    endtask

    // ---------------------------------------------------------------- data
    reg [15:0] crc [0:3];
    reg [7:0]  b;
    integer    k, l, n, nlines;
    initial begin : data
        forever begin
            wait (reading);
            repeat (2) @(negedge clk);                           // N_AC
            while (reading) begin
                nlines = wide ? 4 : 1;
                for (l = 0; l < 4; l = l + 1) crc[l] = 16'd0;
                @(negedge clk); dat_oe = wide ? 4'hF : 4'h1; dat_o = 4'h0;           // start bit
                for (k = 0; k < 512 && reading; k = k + 1) begin
                    b = mem[(rd_block * 512 + k) % BYTES];
                    if (wide) begin
                        for (n = 1; n >= 0 && reading; n = n - 1) begin              // high nibble first
                            @(negedge clk); dat_o = b[4*n +: 4];
                            for (l = 0; l < 4; l = l + 1) crc[l] = crc16_step(crc[l], b[4*n + l]);
                        end
                    end else begin
                        for (n = 7; n >= 0 && reading; n = n - 1) begin
                            @(negedge clk); dat_o = {3'b111, b[n]};
                            crc[0] = crc16_step(crc[0], b[n]);
                        end
                    end
                end
                for (n = 15; n >= 0 && reading; n = n - 1) begin                     // CRC16 per line
                    @(negedge clk);
                    for (l = 0; l < 4; l = l + 1) dat_o[l] = crc[l][n];
                end
                if (reading) begin @(negedge clk); dat_o = 4'hF; end                 // end bit
                @(negedge clk); dat_oe = 4'h0;
                if (reading) blocks_sent = blocks_sent + 1;
                rd_block = rd_block + 1;
                if (!multi) reading = 1'b0;
                repeat (2) @(negedge clk);                                           // gap to the next block
            end
            dat_oe = 4'h0;
        end
    end
endmodule
