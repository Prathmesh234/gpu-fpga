`default_nettype none
// ============================================================================
// TLLM VPU: fp32 vector unit over SCRATCH (commands: docs/isa.md; exact
// arithmetic and microarchitecture: docs/vpu.md).
// Bit-exact model: llm/tllm/iss/vpu.py (numerics: llm/tllm/arith/fp32.py).
//
// Datapath: one fp32_add (latency 7), one fp32_mul (5; also forms
// |x|*log2(e) for exp), one fp32_sfu (exp / recip / rsqrt, 5), fp32_ftoi8,
// a MAX comparator and an 8-slot accumulation ring (fadd + 1 register).
//
// Static schedule: elements are issued every II cycles (II = 1 unary ops and
// reductions, 2 binary ops, 3 SILUMUL). sh[k] = "an element was issued k
// cycles ago"; every per-element action happens at a fixed tap k of sh.
// Operands are (re-)read from SCRATCH exactly when they are needed, so no
// operand delay lines are required. Reads: address register loaded at tap k,
// presented in k+1, sp_rdata in k+2, registered copy opA in k+3.
// Writes: data captured at the write tap, presented one cycle later.
//
//   op        II  reads (tap)        result tap  units (tap)
//   ADD/SUB   2   A 0, B 1           10          fadd(opA, rdata) 3
//   MUL       2   A 0, B 1            8          fmul(opA, rdata) 3
//   MULS      1   A 0                 8          fmul(opA, s) 3
//   ADDS      1   A 0                10          fadd(opA, s) 3
//   EXPS      1   A 0                19          fadd(opA,-s) 3, fmul lmode 10, sfu exp 14
//   MULADD    2   A 0, B 5           15          fmul(opA, s) 3, fadd(prod, opA=B) 8
//   SILUMUL   3   A 0, A 23, B 28    36          fmul lmode(-A) 3, exp 7, fadd(1,e) 12,
//                                                recip 20, fmul(A, r) 26, fmul(silu, B) 31
//   QUANT8    1   A 0                 8 (xbuf)   fmul(opA, s) 3, ftoi8 8
//   SUM       1   A 0                ring        ring input 3
//   SUMSQ     1   A 0                ring        fmul(opA, opA) 3, ring input 8
//   MAX/ABSMAX 1  A 0                 -          compare 3
//   SRSQRT/SRECIP     -               5          sfu 0
//   SMUL / SADD       -             5 / 7        fmul / fadd 0
// A read and the write of the same element never collide; exact in-place
// operation (dst = a or dst = b, same stride, with or without bswap) is safe.
//
// SUM/SUMSQ ring: the fadd output, delayed one cycle (ro), feeds back to its
// y input, so the ring holds NACC = 8 partial sums; slot j accumulates
// elements j, j+8, ... (starting from -0). After the last element the slots
// are folded sequentially, r = (((p0 + p1) + p2) ... + p7), each step one
// trip around the ring (9 cycles).
// ============================================================================
module vpu #(parameter integer AW = 13) (
    input  wire          clk,
    input  wire          rst,
    input  wire          start,            // 1-cycle pulse; command fields valid this cycle
    input  wire [5:0]    op,
    input  wire [AW-1:0] dst, a, b,        // SCRATCH word addresses
    input  wire [13:0]   n,                // element count (ignored for scalar ops)
    input  wire [1:0]    ds, as_, bs,      // strides: 0, 1, 2
    input  wire          bswap,            // operand B index ^= 1
    input  wire [31:0]   s, t,             // fp32 scalars
    output reg           busy,
    output reg           done,             // 1-cycle pulse when the command has fully finished
    output reg  [31:0]   r,                // scalar result (reductions, scalar ops), valid with done
    output wire [AW-1:0] sp_raddr,
    output wire          sp_re,
    input  wire [31:0]   sp_rdata,
    output wire          sp_we,
    output wire [AW-1:0] sp_waddr,
    output wire [31:0]   sp_wdata,
    output wire          xb_we,
    output wire [13:0]   xb_waddr,
    output wire [7:0]    xb_wdata
);
    // ---- opcodes
    localparam [5:0] O_ADD = 6'd0, O_SUB = 6'd1, O_MUL = 6'd2, O_MULS = 6'd3, O_ADDS = 6'd4,
                     O_EXPS = 6'd5, O_SILU = 6'd6, O_MULADD = 6'd7,
                     O_SUM = 6'd16, O_SUMSQ = 6'd17, O_MAX = 6'd18, O_ABSMAX = 6'd19,
                     O_QUANT8 = 6'd24,
                     O_SRSQRT = 6'd32, O_SRECIP = 6'd33, O_SMUL = 6'd34, O_SADD = 6'd35;
    // ---- unit latencies (must match hw/rtl/vpu/fp32_units.sv)
    localparam integer LA = 7, LM = 5, LMR = 3, LS = 5;
    localparam integer NACC = 8;               // ring slots = LA + 1
    // ---- schedule taps
    localparam integer T_OP  = 3;              // opA valid for a read issued at tap 0
    localparam integer T_ADD_WR = T_OP + LA;                    // 10
    localparam integer T_MUL_WR = T_OP + LM;                    // 8
    localparam integer T_EXP_M  = T_OP + LA;                    // 10: fmul lmode input
    localparam integer T_EXP_WR = T_EXP_M + LMR + 1 + LS;       // 19
    localparam integer T_MA_RB  = (T_OP + LM) - T_OP;           // 5: B read (odd) -> opA at tap 8
    localparam integer T_MA_WR  = T_OP + LM + LA;               // 15
    localparam integer S_C1  = T_OP;                            // 3: fmul lmode (-A)
    localparam integer S_D1  = S_C1 + LMR + 1;                  // 7: sfu exp
    localparam integer S_FA  = S_D1 + LS;                       // 12: fadd(1, e)
    localparam integer S_D2  = S_FA + LA + 1;                   // 20: sfu recip (fadd_d1)
    localparam integer S_C2  = S_D2 + LS + 1;                   // 26: fmul(A, r) (sfu_d1)
    localparam integer S_RA2 = S_C2 - T_OP;                     // 23: A re-read
    localparam integer S_C3  = S_C2 + LM;                       // 31: fmul(silu, B)
    localparam integer S_RB  = S_C3 - T_OP;                     // 28: B read
    localparam integer S_WR  = S_C3 + LM;                       // 36
    localparam integer T_Q_XB = T_OP + LM;                      // 8
    localparam integer T_SUM_X = T_OP, T_SQ_X = T_OP + LM;      // ring inputs 3 / 8
    localparam integer SHN = S_WR + 1;                          // sh[1..SHN]
    localparam [31:0] SIGN = 32'h80000000, NEG0 = 32'h80000000, ONE = 32'h3F800000,
                      NEG_INF = 32'hFF800000;

    // ---- command registers
    reg [5:0]    c_op;
    reg [AW-1:0] c_b;
    reg [1:0]    c_ds, c_as, c_bs;
    reg          c_bswap;
    reg [31:0]   c_s;                          // s (SFU operand, SMUL x)
    reg [31:0]   fa_xs, fa_ys, fm_ys;          // per-op scalar operands (fixed for the command)
    reg [13:0]   n_eff, issued;
    reg [1:0]    iic, c_ii;
    reg          running;
    reg [SHN:1]  sh;                           // sh[k]: an element was issued k cycles ago
    reg [5:0]    since, last;                  // cycles since the last issue / op's last tap
    reg [AW-1:0] cnt_a1, cnt_a2, cnt_b, cnt_d;
    reg [13:0]   cnt_x;

    wire is_add  = (c_op == O_ADD) | (c_op == O_SUB);
    wire is_mul  = (c_op == O_MUL);
    wire is_muls = (c_op == O_MULS);
    wire is_adds = (c_op == O_ADDS);
    wire is_exps = (c_op == O_EXPS);
    wire is_silu = (c_op == O_SILU);
    wire is_mada = (c_op == O_MULADD);
    wire is_sum  = (c_op == O_SUM);
    wire is_sq   = (c_op == O_SUMSQ);
    wire is_max  = (c_op == O_MAX) | (c_op == O_ABSMAX);
    wire is_q8   = (c_op == O_QUANT8);
    wire is_srsq = (c_op == O_SRSQRT);
    wire is_srcp = (c_op == O_SRECIP);
    wire is_smul = (c_op == O_SMUL);
    wire is_sadd = (c_op == O_SADD);
    wire is_ring = is_sum | is_sq;
    wire is_scal = is_srsq | is_srcp | is_smul | is_sadd;

    function automatic [1:0] ii_of(input [5:0] o);
        case (o)
            O_ADD, O_SUB, O_MUL, O_MULADD: ii_of = 2'd2;
            O_SILU:                        ii_of = 2'd3;
            default:                       ii_of = 2'd1;
        endcase
    endfunction
    function automatic [5:0] last_of(input [5:0] o);     // last per-element tap of op o
        case (o)
            O_ADD, O_SUB, O_ADDS: last_of = T_ADD_WR;
            O_MUL, O_MULS:        last_of = T_MUL_WR;
            O_EXPS:               last_of = T_EXP_WR;
            O_MULADD:             last_of = T_MA_WR;
            O_SILU:               last_of = S_WR;
            O_QUANT8:             last_of = T_Q_XB;
            O_MAX, O_ABSMAX:      last_of = T_OP;
            O_SUM:                last_of = T_SUM_X;
            O_SUMSQ:              last_of = T_SQ_X;
            O_SRSQRT, O_SRECIP, O_SMUL: last_of = LS;
            O_SADD:               last_of = LA;
            default:              last_of = 6'd0;
        endcase
    endfunction
    function automatic known_op(input [5:0] o);
        case (o)
            O_ADD, O_SUB, O_MUL, O_MULS, O_ADDS, O_EXPS, O_SILU, O_MULADD,
            O_SUM, O_SUMSQ, O_MAX, O_ABSMAX, O_QUANT8: known_op = 1'b1;
            default: known_op = 1'b0;
        endcase
    endfunction
    function automatic scalar_op(input [5:0] o);
        scalar_op = (o == O_SRSQRT) | (o == O_SRECIP) | (o == O_SMUL) | (o == O_SADD);
    endfunction

    wire iss = running & (issued != n_eff) & (iic == 2'd0);

    // ---- datapath registers
    reg  [31:0] opA, fadd_d1, fadd_d2, sfu_d1;
    wire [31:0] fadd_out, fmul_out, sfu_out;
    wire [33:0] raw_p;
    wire [7:0]  raw_e, q8;
    wire        raw_s, raw_nan;
    always @(posedge clk) begin
        opA <= sp_rdata;
        fadd_d1 <= fadd_out;                    // ring output ro (NACC = LA + 1)
        fadd_d2 <= fadd_d1;                     // ro one cycle later (combine operand H)
        sfu_d1 <= sfu_out;
    end

    // ---- reduction ring control
    reg  signed [15:0] rk;                      // ring cycle: 0 = element 0 at the ring input
    reg  [14:0] k0;                             // first slot-0 time after the last element
    reg         cb_on;
    reg  [3:0]  cb_s;                           // 0..8 within a combine step
    reg  [2:0]  cb_j;                           // combine step 0..6
    wire        cb_iss = cb_on & (cb_s == 4'd0) & (cb_j <= 3'd6);
    wire        cb_fin = cb_on & (cb_j == 3'd6) & (cb_s == LA[3:0]);
    wire        ring_y_on = (rk >= 16'sd8);
    wire        ring_tap = (is_sum & sh[T_SUM_X]) | (is_sq & sh[T_SQ_X]);

    // ---- unit input selection: one-hot selects (static per op, registered at
    //      start) plus the dynamic ring / SILUMUL terms, AND-OR multiplexed
    reg  sx_opa, sx_fm, sx_sc, sy_rd, sy_sub, sy_opa, sy_sfu, sy_sc;
    reg  mx_opa, mx_fa, mx_s, my_rd, my_sc, my_opa, r_fa, r_sfu, r_fm;
    wire u3  = is_silu & sh[S_C3];              // SILUMUL fmul(silu, B)
    wire sxa = sx_opa | (is_sum & sh[T_SUM_X]);
    wire sxf = sx_fm  | (is_sq & sh[T_SQ_X]);
    wire sxh = is_ring & cb_iss;
    wire sxn = is_ring & ~ring_tap & ~cb_iss;
    wire syq = is_ring & ring_y_on;
    wire syn = is_ring & ~ring_y_on;
    wire mxa = mx_opa & ~u3;
    wire myo = my_opa | u3;
    wire myu = is_silu & ~u3;
    wire flip = is_silu & sh[S_C1];             // exp(-A)
    wire [31:0] fa_x = ({32{sxa}} & opA) | ({32{sxf}} & fmul_out) | ({32{sx_sc}} & fa_xs) |
                       ({32{sxh}} & fadd_d2) | {sxn, 31'd0};
    wire [31:0] fa_y = ({32{sy_rd}} & (sp_rdata ^ {sy_sub, 31'd0})) | ({32{sy_opa}} & opA) |
                       ({32{sy_sfu}} & sfu_out) | ({32{sy_sc}} & fa_ys) | ({32{syq}} & fadd_d1) | {syn, 31'd0};
    wire [31:0] fm_x = ({32{mxa}} & {opA[31] ^ flip, opA[30:0]}) | ({32{mx_fa}} & fadd_out) |
                       ({32{u3}} & fmul_out) | ({32{mx_s}} & c_s);
    wire [31:0] fm_y = ({32{my_rd}} & sp_rdata) | ({32{my_sc}} & fm_ys) | ({32{myo}} & opA) |
                       ({32{myu}} & sfu_d1);
    wire        fm_l = is_exps | flip;
    wire        sfu_go = is_exps | (is_silu & sh[S_D1]);
    wire [31:0] sfu_w = is_silu ? fadd_d1 : c_s;
    wire [31:0] res = ({32{r_fa}} & fadd_out) | ({32{r_sfu}} & sfu_out) | ({32{r_fm}} & fmul_out);

    fp32_add u_add (.clk(clk), .x(fa_x), .y(fa_y), .z(fadd_out));
    fp32_mul u_mul (.clk(clk), .x(fm_x), .y(fm_y), .lmode(fm_l), .z(fmul_out),
                    .raw_p(raw_p), .raw_e(raw_e), .raw_s(raw_s), .raw_nan(raw_nan));
    fp32_sfu u_sfu (.clk(clk), .p34(raw_p), .pe(raw_e), .ps(raw_s), .pnan(raw_nan),
                    .go_exp(sfu_go), .w(sfu_w), .fn_rsq(is_srsq), .z(sfu_out));
    fp32_ftoi8 u_q8 (.v(fmul_out), .q(q8));

    // ---- per-element events
    wire ev_ra1 = iss & ~is_scal;
    wire ev_ra2 = is_silu & sh[S_RA2];
    wire ev_rb  = ((is_add | is_mul) & sh[1]) | (is_mada & sh[T_MA_RB]) | (is_silu & sh[S_RB]);
    wire ev_wr  = ((is_add | is_adds) & sh[T_ADD_WR]) | ((is_mul | is_muls) & sh[T_MUL_WR]) |
                  (is_exps & sh[T_EXP_WR]) | (is_mada & sh[T_MA_WR]) | (is_silu & sh[S_WR]);
    wire ev_xb  = is_q8 & sh[T_Q_XB];
    wire ev_cmp = is_max & sh[T_OP];
    wire ev_rc  = ((is_srsq | is_srcp | is_smul) & sh[LS]) | (is_sadd & sh[LA]);

    // MAX / ABSMAX: total order on FTZ'd bit patterns
    reg  [31:0] acc;
    reg         c_abs;
    wire [31:0] xf = (opA[30:23] == 8'd0) ? {opA[31], 31'd0} : opA;
    wire [31:0] xc = {xf[31] & ~c_abs, xf[30:0]};
    wire        gt = (xc[31] != acc[31]) ? acc[31]
                   : (xc[31] ? (xc[30:0] < acc[30:0]) : (xc[30:0] > acc[30:0]));

    // ---- output registers
    reg          re_q, we_q, xwe_q;
    reg [AW-1:0] ra_q, wa_q;
    reg [31:0]   wd_q;
    reg [13:0]   xa_q;
    reg [7:0]    xd_q;
    assign sp_re = re_q;   assign sp_raddr = ra_q;
    assign sp_we = we_q;   assign sp_waddr = wa_q;   assign sp_wdata = wd_q;
    assign xb_we = xwe_q;  assign xb_waddr = xa_q;   assign xb_wdata = xd_q;

    wire [AW-1:0] b_addr = c_b + (cnt_b ^ {{(AW-1){1'b0}}, c_bswap});
    wire          el_fin = running & ~is_ring & (issued == n_eff) & ~iss & (since > last);
    wire          finish = el_fin | (running & is_ring & cb_fin);
    wire [AW+13:0] dst_ext = {14'd0, dst};
    wire          op_sum = (op == O_ADD) | (op == O_SUB) | (op == O_ADDS) | (op == O_MULADD) | (op == O_SADD);
    wire          op_sfu = (op == O_EXPS) | (op == O_SRSQRT) | (op == O_SRECIP);

    always @(posedge clk) begin
        done  <= 1'b0;
        re_q  <= ev_ra1 | ev_ra2 | ev_rb;
        ra_q  <= ev_ra2 ? cnt_a2 : ev_rb ? b_addr : cnt_a1;
        we_q  <= ev_wr;
        wa_q  <= cnt_d;
        wd_q  <= res;
        xwe_q <= ev_xb;
        xa_q  <= cnt_x;
        xd_q  <= q8;
        if (ev_ra1) cnt_a1 <= cnt_a1 + {{(AW-2){1'b0}}, c_as};
        if (ev_ra2) cnt_a2 <= cnt_a2 + {{(AW-2){1'b0}}, c_as};
        if (ev_rb)  cnt_b  <= cnt_b  + {{(AW-2){1'b0}}, c_bs};
        if (ev_wr)  cnt_d  <= cnt_d  + {{(AW-2){1'b0}}, c_ds};
        if (ev_xb)  cnt_x  <= cnt_x  + 14'd1;
        if (ev_cmp && gt) acc <= xc;
        if (ev_rc) r <= res;
        sh <= {sh[SHN-1:1], iss};
        if (iss) since <= 6'd1;
        else if (since != 6'h3F) since <= since + 6'd1;
        if (iss) begin
            issued <= issued + 14'd1;
            iic <= (c_ii == 2'd1) ? 2'd0 : 2'd1;
        end else if (iic != 2'd0)
            iic <= (iic == c_ii - 2'd1) ? 2'd0 : iic + 2'd1;
        // ring
        rk <= rk + 16'sd1;
        if (running && is_ring && rk == $signed({1'b0, k0})) begin
            cb_on <= 1'b1; cb_s <= 4'd0; cb_j <= 3'd0;
        end else if (cb_on) begin
            if (cb_s == 4'd8) begin cb_s <= 4'd0; cb_j <= cb_j + 3'd1; end
            else cb_s <= cb_s + 4'd1;
        end
        if (finish) begin
            running <= 1'b0;
            busy <= 1'b0;
            done <= 1'b1;
            cb_on <= 1'b0;
            if (is_ring) r <= fadd_out;
            else if (is_max) r <= acc;
        end
        if (start && !busy) begin
            busy    <= 1'b1;
            running <= 1'b1;
            c_op <= op; c_b <= b; c_ds <= ds; c_as <= as_; c_bs <= bs; c_bswap <= bswap;
            c_s <= s; c_abs <= (op == O_ABSMAX);
            fa_xs <= (op == O_SILU) ? ONE : s;
            fa_ys <= (op == O_SADD) ? t : (op == O_EXPS) ? (s ^ SIGN) : s;
            fm_ys <= (op == O_SMUL) ? t : s;
            sx_opa <= (op == O_ADD) | (op == O_SUB) | (op == O_ADDS) | (op == O_EXPS);
            sx_fm  <= (op == O_MULADD);
            sx_sc  <= (op == O_SADD) | (op == O_SILU);
            sy_rd  <= (op == O_ADD) | (op == O_SUB);
            sy_sub <= (op == O_SUB);
            sy_opa <= (op == O_MULADD);
            sy_sfu <= (op == O_SILU);
            sy_sc  <= (op == O_ADDS) | (op == O_EXPS) | (op == O_SADD);
            mx_opa <= (op == O_MUL) | (op == O_MULS) | (op == O_MULADD) | (op == O_QUANT8) |
                      (op == O_SUMSQ) | (op == O_SILU);
            mx_fa  <= (op == O_EXPS);
            mx_s   <= (op == O_SMUL);
            my_rd  <= (op == O_MUL);
            my_sc  <= (op == O_MULS) | (op == O_MULADD) | (op == O_QUANT8) | (op == O_SMUL);
            my_opa <= (op == O_SUMSQ);
            r_fa   <= op_sum;
            r_sfu  <= op_sfu;
            r_fm   <= ~op_sum & ~op_sfu;
            c_ii <= ii_of(op);
            last <= last_of(op);
            since <= 6'h3F;
            n_eff <= scalar_op(op) ? 14'd1 : known_op(op) ? n : 14'd0;
            issued <= 14'd0; iic <= 2'd0;
            cnt_a1 <= a; cnt_a2 <= a; cnt_b <= {AW{1'b0}}; cnt_d <= dst; cnt_x <= dst_ext[13:0];
            r <= 32'd0;
            acc <= (op == O_MAX) ? NEG_INF : 32'd0;
            rk <= (op == O_SUMSQ) ? -16'sd8 : -16'sd3;
            k0 <= (n <= 14'd8) ? 15'd8 : (({1'b0, n} + 15'd7) & 15'h7FF8);
            cb_on <= 1'b0;
            sh <= {SHN{1'b0}};                  // drop the previous command's pulses
        end
        if (rst) begin
            busy <= 1'b0; done <= 1'b0; running <= 1'b0; sh <= {SHN{1'b0}};
            re_q <= 1'b0; we_q <= 1'b0; xwe_q <= 1'b0; cb_on <= 1'b0; c_op <= 6'h3F;
            n_eff <= 14'd0; issued <= 14'd0; iic <= 2'd0; since <= 6'h3F; last <= 6'd0;
        end
    end

`ifndef SYNTH
    // schedule self-checks (cannot fire unless a unit latency changes)
    always @(posedge clk) if (!rst && running) begin
        if ((ev_ra1 + ev_ra2 + ev_rb) > 1) $error("vpu: SCRATCH read port conflict");
        if (is_silu && (sh[S_C1] + sh[S_C2] + sh[S_C3]) > 1) $error("vpu: SILUMUL fmul conflict");
        if (is_silu && (sh[S_D1] + sh[S_D2]) > 1) $error("vpu: SILUMUL sfu conflict");
    end
    initial begin
        if (NACC != LA + 1) $error("vpu: ring length NACC must be LA + 1");
        if (T_MA_RB % 2 != 1) $error("vpu: MULADD B read must be at an odd tap");
        if (S_C1 % 3 == S_C2 % 3 || S_C1 % 3 == S_C3 % 3 || S_C2 % 3 == S_C3 % 3 || S_D1 % 3 == S_D2 % 3 ||
            S_RA2 % 3 == 0 || S_RB % 3 == 0 || S_RA2 % 3 == S_RB % 3)
            $error("vpu: SILUMUL schedule residues collide");
    end
`endif
endmodule
`default_nettype wire
