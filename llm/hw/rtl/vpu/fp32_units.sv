`default_nettype none
// ============================================================================
// TLLM fp32 arithmetic units. Bit-exact with llm/tllm/arith/fp32.py and
// llm/tllm/iss/vpu.py (IEEE binary32, RNE, flush-to-zero on inputs and results,
// canonical NaN 0x7FC00000). All units are fully pipelined (one operation per
// cycle, no stalls, no valid signals): an output is valid exactly LATENCY
// cycles after its operands were presented on the inputs.
//
//   fp32_add    z = x + y                         latency 7
//   fp32_mul    z = x * y                         latency 5
//               raw_* = 1.mx * log2(e) for exp     latency 3 (lmode = 1)
//   fp32_itof   z = float(int32 i)                latency 5
//   fp32_ftoi8  q = clamp(rint(v), -127, 127)     combinational
//   fp32_sfu    exp / recip / rsqrt               latency 5 from the core input
//               (exp: present the fp32_mul raw outputs, assert go_exp in the
//               next cycle; recip/rsqrt: present w with go_exp = 0)
// ============================================================================

// ---------------------------------------------------------------------------
// Leading-zero count of a 32-bit word (32 for zero).
// ---------------------------------------------------------------------------
module fp32_lzc32 (input wire [31:0] v, output wire [5:0] n);
    wire        z16 = (v[31:16] == 16'd0);
    wire [15:0] v16 = z16 ? v[15:0] : v[31:16];
    wire        z8  = (v16[15:8] == 8'd0);
    wire [7:0]  v8  = z8 ? v16[7:0] : v16[15:8];
    wire        z4  = (v8[7:4] == 4'd0);
    wire [3:0]  v4  = z4 ? v8[3:0] : v8[7:4];
    wire        z2  = (v4[3:2] == 2'd0);
    wire [1:0]  v2  = z2 ? v4[1:0] : v4[3:2];
    wire        z1  = ~v2[1];
    assign n = (v == 32'd0) ? 6'd32 : {1'b0, z16, z8, z4, z2, z1};
endmodule

// ---------------------------------------------------------------------------
// fp32_add: z = x + y, latency 7.
// ---------------------------------------------------------------------------
module fp32_add (
    input  wire        clk,
    input  wire [31:0] x,
    input  wire [31:0] y,
    output reg  [31:0] z
);
    // ---- S0: operand registers
    reg [31:0] x0, y0;
    always @(posedge clk) begin x0 <= x; y0 <= y; end

    // ---- S1: FTZ, order by magnitude, exponent difference, specials
    wire [7:0]  xe = x0[30:23], ye = y0[30:23];
    wire        xz = (xe == 8'd0), yz = (ye == 8'd0);
    wire        xmax = (xe == 8'hFF), ymax = (ye == 8'hFF);
    wire        xmz = (x0[22:0] == 23'd0), ymz = (y0[22:0] == 23'd0);
    wire [30:0] xm = xz ? 31'd0 : x0[30:0];
    wire [30:0] ym = yz ? 31'd0 : y0[30:0];
    wire        xge = (xm >= ym);
    wire [7:0]  dxy = xe - ye, dyx = ye - xe;
    reg  [7:0]  s1_eb, s1_d;
    reg  [23:0] s1_mb, s1_ms;
    reg         s1_sub, s1_sb, s1_zs, s1_nan, s1_inf, s1_is;
    always @(posedge clk) begin
        s1_eb  <= xge ? xe : ye;
        s1_d   <= xge ? dxy : dyx;
        s1_mb  <= xge ? {~xz, xm[22:0]} : {~yz, ym[22:0]};
        s1_ms  <= xge ? {~yz, ym[22:0]} : {~xz, xm[22:0]};
        s1_sub <= x0[31] ^ y0[31];
        s1_sb  <= xge ? x0[31] : y0[31];             // sign of the larger magnitude
        s1_zs  <= x0[31] & y0[31];                   // sign of an exact zero sum
        s1_nan <= (xmax & ~xmz) | (ymax & ~ymz) | (xmax & xmz & ymax & ymz & (x0[31] ^ y0[31]));
        s1_inf <= (xmax & xmz) | (ymax & ymz);
        s1_is  <= (xmax & xmz) ? x0[31] : y0[31];
    end

    // ---- S2: align the smaller significand (3 extra bits: guard, round, sticky)
    wire [26:0] ms_ext = {s1_ms, 3'b000};
    wire [4:0]  dsat = (s1_d > 8'd26) ? 5'd27 : s1_d[4:0];
    wire [26:0] ms_sh = ms_ext >> dsat;
    wire [26:0] lomask = ~(27'h7FFFFFF << dsat);
    wire        st2 = |(ms_ext & lomask);
    reg  [26:0] s2_mb, s2_ms;
    reg  [7:0]  s2_eb;
    reg         s2_sub, s2_sb, s2_zs, s2_nan, s2_inf, s2_is;
    always @(posedge clk) begin
        s2_mb  <= {s1_mb, 3'b000};
        s2_ms  <= {ms_sh[26:1], ms_sh[0] | st2};
        s2_eb  <= s1_eb;
        s2_sub <= s1_sub; s2_sb <= s1_sb; s2_zs <= s1_zs;
        s2_nan <= s1_nan; s2_inf <= s1_inf; s2_is <= s1_is;
    end

    // ---- S3: add / subtract (|big| >= |small| so the difference is >= 0)
    reg  [27:0] s3_sum;
    reg  [7:0]  s3_eb;
    reg         s3_sb, s3_zs, s3_nan, s3_inf, s3_is;
    always @(posedge clk) begin
        s3_sum <= s2_sub ? ({1'b0, s2_mb} - {1'b0, s2_ms}) : ({1'b0, s2_mb} + {1'b0, s2_ms});
        s3_eb  <= s2_eb;
        s3_sb <= s2_sb; s3_zs <= s2_zs; s3_nan <= s2_nan; s3_inf <= s2_inf; s3_is <= s2_is;
    end

    // ---- S4: leading-zero count
    wire [5:0]  lz4;
    fp32_lzc32 u_lzc (.v({s3_sum[26:0], 5'b11111}), .n(lz4));
    reg  [27:0] s4_sum;
    reg  [4:0]  s4_lz;
    reg  [7:0]  s4_eb;
    reg         s4_zero, s4_sb, s4_zs, s4_nan, s4_inf, s4_is;
    always @(posedge clk) begin
        s4_sum  <= s3_sum;
        s4_lz   <= lz4[4:0];                         // <= 27 (low pad bits are ones)
        s4_eb   <= s3_eb;
        s4_zero <= (s3_sum == 28'd0);
        s4_sb <= s3_sb; s4_zs <= s3_zs; s4_nan <= s3_nan; s4_inf <= s3_inf; s4_is <= s3_is;
    end

    // ---- S5: normalise
    wire [26:0] nsh = s4_sum[26:0] << s4_lz;
    reg  [26:0] s5_n;
    reg  signed [9:0] s5_e;
    reg         s5_zero, s5_sb, s5_zs, s5_nan, s5_inf, s5_is;
    always @(posedge clk) begin
        if (s4_sum[27]) begin
            s5_n <= {s4_sum[27:2], s4_sum[1] | s4_sum[0]};
            s5_e <= $signed({2'b00, s4_eb}) + 10'sd1;
        end else begin
            s5_n <= nsh;
            s5_e <= $signed({2'b00, s4_eb}) - $signed({5'b00000, s4_lz});
        end
        s5_zero <= s4_zero; s5_sb <= s4_sb; s5_zs <= s4_zs;
        s5_nan <= s4_nan; s5_inf <= s4_inf; s5_is <= s4_is;
    end

    // ---- S6: round to nearest even, pack, flush / overflow / specials
    wire        inc6 = s5_n[2] & (s5_n[1] | s5_n[0] | s5_n[3]);
    wire [24:0] sr6  = {1'b0, s5_n[26:3]} + {24'd0, inc6};
    wire signed [9:0] er6 = s5_e + {9'd0, sr6[24]};
    always @(posedge clk) begin
        if (s5_nan)               z <= 32'h7FC00000;
        else if (s5_inf)          z <= {s5_is, 8'hFF, 23'd0};
        else if (s5_zero)         z <= {s5_zs, 31'd0};
        else if (er6 <= 10'sd0)   z <= {s5_sb, 31'd0};
        else if (er6 >= 10'sd255) z <= {s5_sb, 8'hFF, 23'd0};
        else                      z <= {s5_sb, er6[7:0], sr6[22:0]};
    end
endmodule

// ---------------------------------------------------------------------------
// fp32_mul: z = x * y, latency 5.
// lmode = 1: the y significand is replaced by L = round(log2(e) * 2^26)
// (27 bits); raw_p = (1.mx * L) >> 17 (1.mx = 0 for x = +-0) with raw_e /
// raw_s / raw_nan describing x, valid 3 cycles after the inputs. z is
// meaningless in lmode. The significand product uses four registered DSP
// tiles (18x18, 18x9, 6x18, 6x9) summed in the fabric.
// ---------------------------------------------------------------------------
module fp32_mul (
    input  wire        clk,
    input  wire [31:0] x,
    input  wire [31:0] y,
    input  wire        lmode,
    output reg  [31:0] z,
    output wire [33:0] raw_p,
    output wire [7:0]  raw_e,
    output wire        raw_s,
    output wire        raw_nan
);
    localparam [26:0] LOG2E = 27'd96817625;

    // ---- S0: unpack into DSP operands
    wire [7:0] xe = x[30:23], ye = y[30:23];
    wire       xz = (xe == 8'd0), yz = (ye == 8'd0);
    reg [23:0] s0_mx;
    reg [26:0] s0_my;
    reg [7:0]  s0_xe, s0_ye;
    reg        s0_s, s0_xs, s0_xz, s0_yz, s0_xinf, s0_yinf, s0_xnan, s0_ynan;
    always @(posedge clk) begin
        s0_mx   <= xz ? 24'd0 : {1'b1, x[22:0]};
        s0_my   <= lmode ? LOG2E : (yz ? 27'd0 : {1'b1, y[22:0], 3'b000});
        s0_xe   <= xe; s0_ye <= ye;
        s0_s    <= x[31] ^ y[31];
        s0_xs   <= x[31];
        s0_xz   <= xz; s0_yz <= yz;
        s0_xinf <= (xe == 8'hFF) & (x[22:0] == 23'd0);
        s0_yinf <= (ye == 8'hFF) & (y[22:0] == 23'd0);
        s0_xnan <= (xe == 8'hFF) & (x[22:0] != 23'd0);
        s0_ynan <= (ye == 8'hFF) & (y[22:0] != 23'd0);
    end

    // ---- S1: DSP tiles
    reg [35:0] s1_p00;
    reg [26:0] s1_p01;
    reg [23:0] s1_p10;
    reg [14:0] s1_p11;
    reg signed [9:0] s1_e;
    reg [7:0]  s1_xe;
    reg        s1_s, s1_xs, s1_zero, s1_inf, s1_nan, s1_xnan;
    always @(posedge clk) begin
        s1_p00  <= s0_mx[17:0]  * s0_my[17:0];
        s1_p01  <= s0_mx[17:0]  * s0_my[26:18];
        s1_p10  <= s0_mx[23:18] * s0_my[17:0];
        s1_p11  <= s0_mx[23:18] * s0_my[26:18];
        s1_e    <= $signed({2'b00, s0_xe}) + $signed({2'b00, s0_ye}) - 10'sd127;
        s1_xe   <= s0_xe;
        s1_s    <= s0_s; s1_xs <= s0_xs; s1_xnan <= s0_xnan;
        s1_zero <= s0_xz | s0_yz;
        s1_inf  <= s0_xinf | s0_yinf;
        s1_nan  <= s0_xnan | s0_ynan | (s0_xinf & s0_yz) | (s0_yinf & s0_xz);
    end

    // ---- S2: sum the partial products
    wire [27:0] mid2 = {1'b0, s1_p01} + {4'd0, s1_p10};
    reg  [50:0] s2_p;
    reg  signed [9:0] s2_e;
    reg  [7:0]  s2_xe;
    reg         s2_s, s2_xs, s2_zero, s2_inf, s2_nan, s2_xnan;
    always @(posedge clk) begin
        s2_p    <= {s1_p11, s1_p00} + {5'd0, mid2, 18'd0};
        s2_e    <= s1_e; s2_xe <= s1_xe;
        s2_s    <= s1_s; s2_xs <= s1_xs; s2_xnan <= s1_xnan;
        s2_zero <= s1_zero; s2_inf <= s1_inf; s2_nan <= s1_nan;
    end
    assign raw_p   = s2_p[50:17];
    assign raw_e   = s2_xe;
    assign raw_s   = s2_xs;
    assign raw_nan = s2_xnan;

    // ---- S3: normalise (product of significands in [1, 4)), round bit, sticky
    // normal mode: P = 8 * (Mx * My), so the 48-bit product is P[50:3]
    wire hi3 = s2_p[50];
    reg  [23:0] s3_sig;
    reg         s3_inc;
    reg  signed [9:0] s3_e;
    reg         s3_s, s3_zero, s3_inf, s3_nan;
    always @(posedge clk) begin
        if (hi3) begin
            s3_sig <= s2_p[50:27];
            s3_inc <= s2_p[26] & ((|s2_p[25:0]) | s2_p[27]);
        end else begin
            s3_sig <= s2_p[49:26];
            s3_inc <= s2_p[25] & ((|s2_p[24:0]) | s2_p[26]);
        end
        s3_e <= s2_e + {9'd0, hi3};
        s3_s <= s2_s; s3_zero <= s2_zero; s3_inf <= s2_inf; s3_nan <= s2_nan;
    end

    // ---- S4: round, pack, flush / overflow / specials
    wire [24:0] sr4 = {1'b0, s3_sig} + {24'd0, s3_inc};
    wire signed [9:0] er4 = s3_e + {9'd0, sr4[24]};
    always @(posedge clk) begin
        if (s3_nan)               z <= 32'h7FC00000;
        else if (s3_inf)          z <= {s3_s, 8'hFF, 23'd0};
        else if (s3_zero)         z <= {s3_s, 31'd0};
        else if (er4 <= 10'sd0)   z <= {s3_s, 31'd0};
        else if (er4 >= 10'sd255) z <= {s3_s, 8'hFF, 23'd0};
        else                      z <= {s3_s, er4[7:0], sr4[22:0]};
    end
endmodule

// ---------------------------------------------------------------------------
// fp32_itof: z = (float) i, int32 -> fp32 RNE, latency 5.
// ---------------------------------------------------------------------------
module fp32_itof (
    input  wire        clk,
    input  wire [31:0] i,
    output reg  [31:0] z
);
    reg [31:0] s0_i;
    always @(posedge clk) s0_i <= i;
    reg [31:0] s1_a;
    reg        s1_s;
    always @(posedge clk) begin
        s1_a <= s0_i[31] ? (32'd0 - s0_i) : s0_i;    // |INT_MIN| = 2^31 fits unsigned
        s1_s <= s0_i[31];
    end
    wire [5:0] lz1;
    fp32_lzc32 u_lzc (.v(s1_a), .n(lz1));
    reg [31:0] s2_a;
    reg [5:0]  s2_lz;
    reg        s2_s;
    always @(posedge clk) begin s2_a <= s1_a; s2_lz <= lz1; s2_s <= s1_s; end
    reg [31:0] s3_n;
    reg [5:0]  s3_lz;
    reg        s3_s, s3_zero;
    always @(posedge clk) begin
        s3_n <= s2_a << s2_lz[4:0];
        s3_lz <= s2_lz; s3_s <= s2_s; s3_zero <= s2_lz[5];
    end
    wire        inc = s3_n[7] & ((|s3_n[6:0]) | s3_n[8]);
    wire [24:0] sr  = {1'b0, s3_n[31:8]} + {24'd0, inc};
    wire [7:0]  e   = 8'd158 - {2'b00, s3_lz} + {7'd0, sr[24]};
    always @(posedge clk) z <= s3_zero ? 32'd0 : {s3_s, e, sr[22:0]};
endmodule

// ---------------------------------------------------------------------------
// fp32_ftoi8: q = clamp(rint(v), -127, 127) (QUANT8), combinational.
// rint ties to even; FTZ input; NaN -> 0; +-Inf -> +-127.
// ---------------------------------------------------------------------------
module fp32_ftoi8 (
    input  wire [31:0] v,
    output reg  [7:0]  q
);
    wire [7:0]  e = v[30:23];
    wire [23:0] M = {1'b1, v[22:0]};
    wire [2:0]  k = e[2:0] + 3'd2;                    // e - 126 for e in [126, 133]
    wire [7:0]  ip = M[23:16] >> (4'd8 - {1'b0, k});    // = M >> (24 - k), integer part
    wire        hb = M[5'd23 - {2'b00, k}];            // the 0.5 bit
    wire [22:0] lo = M[22:0] & ~(23'h7FFFFF << (5'd23 - {2'b00, k}));
    wire        st = |lo;                              // bits below 0.5
    wire [8:0]  mag = {1'b0, ip} + {8'd0, hb & (st | ip[0])};
    wire [7:0]  sat = (mag > 9'd127) ? 8'd127 : mag[7:0];
    always @(*) begin
        if (e == 8'hFF && v[22:0] != 23'd0) q = 8'd0;           // NaN
        else if (e >= 8'd134)               q = v[31] ? 8'h81 : 8'h7F;
        else if (e < 8'd126)                q = 8'd0;
        else                                q = v[31] ? (8'd0 - sat) : sat;
    end
endmodule

// ---------------------------------------------------------------------------
// fp32_sfu: exp / recip / rsqrt by table + linear interpolation (tllm/iss/vpu.py).
// Core input cycle k (go_exp selects the source):
//   go_exp = 1: exp of the fp32_mul raw outputs (lmode) presented in cycle k-1
//   go_exp = 0: fn_rsq ? rsqrt(w) : recip(w), w presented in cycle k
// z is valid in cycle k + 5.
// ---------------------------------------------------------------------------
module fp32_sfu (
    input  wire        clk,
    input  wire [33:0] p34,
    input  wire [7:0]  pe,
    input  wire        ps,
    input  wire        pnan,
    input  wire        go_exp,
    input  wire [31:0] w,
    input  wire        fn_rsq,
    output reg  [31:0] z
);
    // ---- E1: |x|*log2(e) as fixed point, 26 fraction bits (always running)
    wire [7:0]  sh = 8'd133 - pe;
    reg  [33:0] e1_y;
    reg         e1_s, e1_nan, e1_sat;
    always @(posedge clk) begin
        e1_y   <= (pe >= 8'd100 && pe <= 8'd133) ? (p34 >> sh[5:0]) : 34'd0;
        e1_s   <= ps;
        e1_nan <= pnan;
        e1_sat <= (pe >= 8'd134);
    end

    // ---- core input (combinational): table index, fraction T, exponent base
    wire [34:0] ys   = e1_s ? (35'd0 - {1'b0, e1_y}) : {1'b0, e1_y};
    wire [7:0]  we   = w[30:23];
    wire [22:0] wm   = (we == 8'd0) ? 23'd0 : w[22:0];
    wire        wnan = (we == 8'hFF) & (wm != 23'd0);
    wire [9:0]  rs_e = (10'd380 - {2'b00, we}) >> 1;      // rsqrt exponent base
    reg  [8:0]  idx;
    reg  [16:0] tin;
    reg  signed [9:0] e0in;
    reg  [1:0]  fnin;                                  // 0 exp, 1 recip, 2 rsqrt
    reg         nanin, zeroin, infin, sgnin;
    always @(*) begin
        if (go_exp) begin
            idx = ys[25:17]; tin = ys[16:0];
            e0in = $signed(ys[34:26]) + 10'sd127;
            fnin = 2'd0; nanin = e1_nan; zeroin = e1_sat & e1_s; infin = e1_sat & ~e1_s; sgnin = 1'b0;
        end else if (fn_rsq) begin
            idx = {~we[0], wm[22:15]}; tin = {wm[14:0], 2'b00};
            e0in = $signed(rs_e);
            fnin = 2'd2; nanin = wnan | (w[31] & (we != 8'd0));
            zeroin = ~w[31] & (we == 8'hFF) & (wm == 23'd0); infin = 1'b0; sgnin = 1'b0;
        end else begin
            idx = wm[22:14]; tin = {wm[13:0], 3'b000};
            e0in = 10'sd253 - $signed({2'b00, we});
            fnin = 2'd1; nanin = wnan; zeroin = 1'b0; infin = 1'b0; sgnin = w[31];
        end
    end

    wire [35:0] q_exp, q_rcp, q_rsq;
    fp32_sfu_rom u_rom (.clk(clk), .addr(idx), .q_exp(q_exp), .q_rcp(q_rcp), .q_rsq(q_rsq));

    reg  [16:0] c_t;
    reg  signed [9:0] c_e0;
    reg  [1:0]  c_fn;
    reg         c_nan, c_zero, c_inf, c_sgn;
    always @(posedge clk) begin
        c_t <= tin; c_e0 <= e0in; c_fn <= fnin;
        c_nan <= nanin; c_zero <= zeroin; c_inf <= infin; c_sgn <= sgnin;
    end

    // ---- F1: table word -> base (rounding constant folded in), slope
    wire [35:0] q  = (c_fn == 2'd0) ? q_exp : (c_fn == 2'd1) ? q_rcp : q_rsq;
    wire        add1 = (c_fn == 2'd0);
    reg  [27:0] f1_base;
    reg  [11:0] f1_c1;
    reg  [16:0] f1_t;
    reg  signed [9:0] f1_e0;
    reg         f1_add, f1_nan, f1_zero, f1_inf, f1_sgn;
    always @(posedge clk) begin
        f1_base <= add1 ? (28'h4000004 + {2'b00, q[23:0], 2'b00})
                        : (28'h8000004 - {2'b00, q[23:0], 2'b00});
        f1_c1 <= q[35:24]; f1_t <= c_t; f1_e0 <= c_e0; f1_add <= add1;
        f1_nan <= c_nan; f1_zero <= c_zero; f1_inf <= c_inf; f1_sgn <= c_sgn;
    end

    // ---- F2: interpolation product (DSP)
    reg  [28:0] f2_prod;
    reg  [27:0] f2_base;
    reg  signed [9:0] f2_e0;
    reg         f2_add, f2_nan, f2_zero, f2_inf, f2_sgn;
    always @(posedge clk) begin
        f2_prod <= f1_c1 * f1_t;
        f2_base <= f1_base; f2_e0 <= f1_e0; f2_add <= f1_add;
        f2_nan <= f1_nan; f2_zero <= f1_zero; f2_inf <= f1_inf; f2_sgn <= f1_sgn;
    end

    // ---- F3: y = base +- (prod >> 11), significand = y >> 3 (y in [2^26, 2^27])
    wire [27:0] y3 = f2_add ? (f2_base + {10'd0, f2_prod[28:11]}) : (f2_base - {10'd0, f2_prod[28:11]});
    reg  [22:0] f3_m;
    reg         f3_c;
    reg  signed [9:0] f3_e0;
    reg         f3_nan, f3_zero, f3_inf, f3_sgn;
    always @(posedge clk) begin
        f3_m <= y3[25:3];                              // 0 when y rounded up to 2.0
        f3_c <= y3[27];
        f3_e0 <= f2_e0;
        f3_nan <= f2_nan; f3_zero <= f2_zero; f3_inf <= f2_inf; f3_sgn <= f2_sgn;
    end

    // ---- F4: exponent, flush / overflow / specials
    wire signed [9:0] e4 = f3_e0 + {9'd0, f3_c};
    always @(posedge clk) begin
        if (f3_nan)              z <= 32'h7FC00000;
        else if (f3_inf)         z <= 32'h7F800000;
        else if (f3_zero)        z <= 32'h00000000;
        else if (e4 <= 10'sd0)   z <= {f3_sgn, 31'd0};
        else if (e4 >= 10'sd255) z <= {f3_sgn, 8'hFF, 23'd0};
        else                     z <= {f3_sgn, e4[7:0], f3_m};
    end
endmodule

// ---------------------------------------------------------------------------
// Standalone units with the port names used by mxu_post.sv / dma.sv.
// Latencies: fp32_lat.svh (`FP_ADD_LAT 7, `FP_MUL_LAT 5, `FP_ITOF_LAT 5).
// ---------------------------------------------------------------------------
module fp32_add_p (input wire clk, input wire [31:0] a, input wire [31:0] b, output wire [31:0] y);
    fp32_add u (.clk(clk), .x(a), .y(b), .z(y));
`ifndef SYNTH
`ifdef FP_ADD_LAT
    initial if (`FP_ADD_LAT != 7) $error("fp32_add_p: latency is 7, FP_ADD_LAT = %0d", `FP_ADD_LAT);
`endif
`endif
endmodule

module fp32_mul_p (input wire clk, input wire [31:0] a, input wire [31:0] b, output wire [31:0] y);
    fp32_mul u (.clk(clk), .x(a), .y(b), .lmode(1'b0), .z(y),
                .raw_p(), .raw_e(), .raw_s(), .raw_nan());
`ifndef SYNTH
`ifdef FP_MUL_LAT
    initial if (`FP_MUL_LAT != 5) $error("fp32_mul_p: latency is 5, FP_MUL_LAT = %0d", `FP_MUL_LAT);
`endif
`endif
endmodule

module fp32_itof_p (input wire clk, input wire [31:0] a, output wire [31:0] y);
    fp32_itof u (.clk(clk), .i(a), .z(y));
`ifndef SYNTH
`ifdef FP_ITOF_LAT
    initial if (`FP_ITOF_LAT != 5) $error("fp32_itof_p: latency is 5, FP_ITOF_LAT = %0d", `FP_ITOF_LAT);
`endif
`endif
endmodule
`default_nettype wire
