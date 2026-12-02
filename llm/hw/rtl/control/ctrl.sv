`default_nettype none
`timescale 1ns/1ps
`include "isa_fields.svh"

// ============================================================================
// TLLM controller: executes the 128-bit program in IMEM once per *run* - one
// weight pass over a batch of 1..8 positions (instruction set: docs/isa.md,
// batches and drafts: docs/speculative.md).
//
// Per instruction: fetch (S_FETCH, S_FETCH2, S_ADDR), resolve the
// POS/TOK/H/L/K-relative fields and products (S_PREP), start the unit (VPU,
// MXU or DMA), wait for its `done` (S_ISSUE, S_WAIT), write back scalar
// results, advance the pc honouring the active loops:
//   LOOP  : H = 0..count-1          (heads, chunks)
//   LOOPL : L = 0..count-1          (layers; may contain a LOOP)
//   LOOPK : K = 0..BATCH-1          (positions of the batch; rewinds the weight
//                                    ring each iteration, `pred` skips positions
//                                    whose next token is not needed)
//   SETH / SETK : strides for loop-relative addressing / the batch limit KMAX
// Units run one at a time.
//
// Per run (OP_END -> S_END):
//   * a prefill batch that does not reach the end of the prompt: read the next
//     prompt token (S_ENDTOK, S_ENDTOK2), size the next batch, rerun;
//   * a token-emitting run: accept the drafts that equal the chip's own argmax
//     one position earlier (S_ACC; per-position best (key, index) and the
//     drafts live in LUT RAM), emit them and the argmax after them (S_EMIT),
//     continue at the newest token (S_NEXT). In speculative mode (host 'V 1')
//     each such run first waits for the host's drafts: S_WAITD for generation
//     runs, S_WAITK (at SETK) for the run that ends the prompt.
//     With 'V 3' (long-context mode) every prefill run waits at SETK too and
//     ends with a 0xFFFE marker, so the host can load the next run's program
//     and read the finished positions' K/V while the chip waits.
//   * after NGEN tokens: send 0xFFFF (S_STOPW, S_STOP).
// ============================================================================
module ctrl #(
    parameter integer IMEM_AW = 10,
    parameter integer PR_AW   = 10
) (
    input  wire        clk,
    input  wire        rst,

    input  wire        run_start,
    input  wire [15:0] run_plen,
    input  wire [15:0] run_ngen,
    output reg         running,

    output reg  [PR_AW-1:0]   pr_raddr,
    input  wire [15:0]        pr_rdata,
    output reg  [IMEM_AW-1:0] im_raddr,
    input  wire [127:0]       im_rdata,

    output reg         tok_valid,
    output reg  [15:0] tok_out,

    // VPU
    output reg         v_start,
    output reg  [5:0]  v_op,
    output reg  [12:0] v_dst, v_a, v_b,
    output reg  [13:0] v_n,
    output reg  [1:0]  v_ds, v_as, v_bs,
    output reg         v_bswap,
    output reg  [31:0] v_s, v_t,
    input  wire        v_done,
    input  wire [31:0] v_r,
    // MXU
    output reg         m_start,
    output reg  [20:0] m_base,
    output reg  [15:0] m_rows,
    output reg  [9:0]  m_rwords,
    output reg  [15:0] m_rstride,
    output reg  [1:0]  m_fmt,
    output reg         m_hdr,
    output reg  [31:0] m_xscale, m_rscale,
    output reg  [9:0]  m_xbase,
    output reg  [12:0] m_out,
    output reg         m_argmax, m_accum,
    output reg  [13:0] m_ncols,
    output reg         m_ring,
    input  wire        m_done,
    input  wire [15:0] m_samp,
    input  wire [31:0] m_samp_key,
    // speculative verification: drafts from the host
    input  wire        spec_en,
    input  wire        spec_all,        // wait for 'D' before every run, prefill runs too
    input  wire        tree_en,         // tree verification: emit every slot's prediction,
    input  wire [15:0] run_pos,         //   start each run at run_pos ('P'; 0xFFFF: stop)

    input  wire        dr_we,
    input  wire [3:0]  dr_waddr,
    input  wire [15:0] dr_wdata,
    input  wire        dr_valid,        // a full set of drafts has been written
    input  wire [3:0]  dr_nd,
    // DMA
    output reg         d_start,
    output reg  [3:0]  d_mode,
    output reg  [20:0] d_addr,
    output reg  [13:0] d_local,
    output reg  [13:0] d_n,
    output reg  [15:0] d_stride,
    output reg  [1:0]  d_fmt,
    output reg  [31:0] d_sval,
    output wire [15:0] d_pos,
    output reg         d_ring,
    input  wire        d_done,

    output reg         ring_mark,       // LOOPK entry: remember the ring read position
    output reg         ring_rewind,     // LOOPK rw=1 next iteration: back to the mark
    output reg         in_loopk,        // ring credits are held while set
    output reg  [1:0]  unit,            // 0 none, 1 VPU, 2 MXU, 3 DMA
    output reg  [31:0] cyc_total, cyc_vpu, cyc_mxu, cyc_dma,
    output reg  [15:0] pos
);
    localparam OP_NOP = 8'h00, OP_VOP = 8'h01, OP_MXU = 8'h02, OP_DMA = 8'h03,
               OP_SETS = 8'h04, OP_END = 8'h05, OP_SETH = 8'h06, OP_LOOP = 8'h07, OP_LOOPL = 8'h08,
               OP_LOOPK = 8'h09, OP_SETK = 8'h0A;
    localparam [20:0] RING = 21'h1FFFFF;
    localparam VOP_QUANT8 = 6'd24;
    localparam DMA_XROW = 4'd3, DMA_SCATTER = 4'd4;

    // Scalar registers s0..s15 in LUT RAM (two copies, one per read port, written
    // together): no reset - they are zero from configuration and keep their
    // values across runs, as the reset-only register file did - which lets
    // synthesis map them to RAM16SDP4 instead of 512 flip-flops with 16:1 read
    // muxes: ~1,290 fewer LUT positions (docs/ablations/area.md). s0 is never
    // written, so it reads 0.
    reg [31:0] sreg [0:15];
    integer si;
    initial for (si = 0; si < 16; si = si + 1) sreg[si] = 32'd0;
    reg [15:0] tok, plen, ngen, emitted, samp;
    reg [IMEM_AW-1:0] pc;
    reg [127:0] ins;

    // POS/TOK products, registered in S_PREP (one cycle before S_ISSUE)
    reg [20:0] p_mul, t_mul;
    reg [15:0] p_stride;        // the instruction's POS stride, selected a state before p_mul
    // head loop
    reg        in_loop, in_loopl;
    reg [IMEM_AW-1:0] lp_start, lp_end, ll_start, ll_end;
    reg [15:0] lp_count, H, ll_count, L;
    reg [12:0] hs_scr, hs_xb;
    reg [20:0] hs_sd, ls_sd;
    reg [2:0]  kvshift;
    reg [12:0] h_scr, h_xb;     // registered H*stride products
    reg [20:0] h_sd;            // (H >> kvshift)*hs_sd + L*ls_sd
    // Operands of the address multipliers are registers: nextpnr does not time
    // paths through multipliers (DSP blocks), so none may have logic in front of
    // or behind it that could make it miss the clock (docs/bringup.md).
    reg  [15:0] hkv;            // the KV head H >> kvshift
    reg [20:0] hk_prod, l_prod;
    // prefill position loop
    reg [3:0]  kmax, batch, K;   // KMAX <= 15 (per-position state is 16 deep)
    reg [IMEM_AW-1:0] lk_start, lk_end;
    reg        lk_rw;
    reg [20:0] ks_sd, k_sd;     // K*ks_sd: the position's slot
    reg  [15:0] pe;             // effective position POS + K (POS and K are stable for the
                                // fetch cycles between a change and the first use)
    // drafts and per-position predictions (KMAX <= 15), in LUT RAM (16-entry
    // primitives): one write and one (asynchronous) read port each; only one
    // entry is read per state
    reg [15:0] draft [0:15];
    reg [3:0]  nd, nd_run;
    reg        draft_ok;
    reg [47:0] best [0:15];     // {key[31:0], index[15:0]}
    reg [15:0] bv;
    reg        b_we;
    reg [3:0]  b_wa;
    reg [47:0] b_wd;
    // The LUT RAMs read asynchronously, and nextpnr does not time that read:
    // read address -> data -> the 32-bit argmax compare -> state was an untimed
    // path of ~6 LUT levels and 36 carry cells (hw/syn/dsp_paths.py --ram) that
    // 72 MHz placements failed on. Both reads are registered: the data of
    // address a is there one cycle after a was presented.
    wire [3:0] b_ra;            // set below, after the state register
    reg  [47:0] b_rd;
    wire [31:0] bkey_r = b_rd[47:16];
    wire [15:0] bidx_r = b_rd[15:0];
    wire [3:0] d_ra;
    reg  [15:0] draft_r;
    reg        rd_ok;           // S_ACC / S_EMIT: the registered reads hold this step's address
    always @(posedge clk) if (b_we) best[b_wa] <= b_wd;
    reg [15:0] h_arg;           // H*hs_scr for argmax row offsets (16 bits)
    reg [3:0]  acc;
    reg [3:0]  emi;
    always @(posedge clk) begin
        if (dr_we) draft[dr_waddr] <= dr_wdata;
        b_rd <= best[b_ra];
        draft_r <= draft[d_ra];
    end
    assign d_pos = pe;
    always @(posedge clk) begin
        pe      <= pos + K;
        hkv     <= H >> kvshift;
        h_scr   <= H[12:0] * hs_scr;
        h_xb    <= H[12:0] * hs_xb;
        hk_prod <= hkv[12:0] * hs_sd;
        l_prod  <= L[12:0] * ls_sd;
        h_sd    <= hk_prod + l_prod;
        k_sd    <= K * ks_sd;
        h_arg   <= H * {3'b000, hs_scr};
    end
    wire [15:0] left_in_prompt = plen - pos;
    wire [3:0]  setk_kmax = (ins[`K_KMAX] == 0) ? 4'd1 : ins[`K_KMAX] ;  // truncated: KMAX <= 15 (compiler asserts)
    wire [4:0]  setk_pf   = {1'b0, left_in_prompt[3:0]} + {1'b0, nd_run};  // prompt end + drafts
    wire [3:0]  setk_batch = (pos >= plen) ? (4'd1 + nd_run) :
                             ({12'd0, setk_kmax} < left_in_prompt) ? setk_kmax :
                             (setk_pf < {1'b0, setk_kmax}) ? setk_pf[3:0] : setk_kmax;
    wire [15:0] batch_for = (pos < plen) ? ((kmax < left_in_prompt) ? kmax : left_in_prompt) : 16'd1;

    wire [7:0] op   = ins[`C_OP];
    wire       skip = ins[`C_SKIP] && ((pos + batch) < plen);
    // two scalar-register read ports, selected by opcode, read in S_PREP:
    //   A = VOP s | MXU scale | DMA sreg,   B = VOP t | MXU rscale
    reg [31:0] rdA, rdB;
    wire [3:0] sidx_a = (op == OP_VOP) ? ins[`V_S] : (op == OP_MXU) ? ins[`M_SCALE] : ins[`D_SREG];
    wire [3:0] sidx_b = (op == OP_VOP) ? ins[`V_T] : ins[`M_RSCALE];

    localparam S_IDLE = 5'd0, S_TOK0 = 5'd1, S_TOK0B = 5'd2, S_FETCH = 5'd3, S_FETCH2 = 5'd4,
               S_ADDR = 5'd5, S_ISSUE = 5'd6, S_WAIT = 5'd7, S_END = 5'd8, S_ENDTOK = 5'd9,
               S_ENDTOK2 = 5'd10, S_STOP = 5'd11, S_STOPW = 5'd12, S_PREP = 5'd13,
               S_WAITD = 5'd14, S_ACC = 5'd15, S_EMIT = 5'd16, S_NEXT = 5'd17, S_WAITK = 5'd18;
    reg [4:0] st;
    integer i;
    // acceptance reads the predictions from aoff on: the current token's position
    // within the batch (0 in generation; plen-1-pos in the run that ends the prompt)
    reg [3:0] aoff;
    reg       pf_got;       // drafts for the prompt-finishing run received
    // S_ACC compares best[aoff+acc]; tree mode's S_EMIT sends best[aoff+emi]
    assign b_ra = (st == S_ACC) ? (aoff + acc) : (st == S_EMIT && tree_en) ? (aoff + emi) : K;
    assign d_ra = (st == S_ACC) ? acc : emi;

    // advance the pc, honouring an active head loop
    // inner loop closes first; when it is done (or absent) the outer loop is checked
    task automatic advance;
        begin
            if (in_loopk && pc == lk_end && ({1'b0, K} + 5'd1 < {1'b0, batch})) begin
                K <= K + 4'd1; pc <= lk_start; ring_rewind <= lk_rw;
            end else if (in_loopk && pc == lk_end && !(in_loop && pc == lp_end && lp_start > lk_start)) begin
                in_loopk <= 1'b0; K <= batch - 4'd1;
                // the K loop was the innermost: continue with the enclosing loops
                if (in_loop && pc == lp_end && (H + 16'd1 < lp_count)) begin H <= H + 16'd1; pc <= lp_start; end
                else begin
                    if (in_loop && pc == lp_end) begin in_loop <= 1'b0; H <= 16'd0; end
                    if (in_loopl && pc == ll_end && (L + 16'd1 < ll_count)) begin L <= L + 16'd1; pc <= ll_start; end
                    else begin
                        if (in_loopl && pc == ll_end) begin in_loopl <= 1'b0; L <= 16'd0; end
                        pc <= pc + 1'b1;
                    end
                end
            end else if (in_loop && pc == lp_end && (H + 16'd1 < lp_count)) begin
                H <= H + 16'd1; pc <= lp_start;
            end else begin
                if (in_loop && pc == lp_end) begin in_loop <= 1'b0; H <= 16'd0; end
                if (in_loopl && pc == ll_end && (L + 16'd1 < ll_count)) begin
                    L <= L + 16'd1; pc <= ll_start;
                end else begin
                    if (in_loopl && pc == ll_end) begin in_loopl <= 1'b0; L <= 16'd0; end
                    pc <= pc + 1'b1;
                end
            end
            st <= S_FETCH;
        end
    endtask

    always @(posedge clk) begin
        v_start <= 1'b0; m_start <= 1'b0; d_start <= 1'b0; tok_valid <= 1'b0;
        ring_mark <= 1'b0; ring_rewind <= 1'b0; b_we <= 1'b0;
        if (dr_valid) begin draft_ok <= 1'b1; nd <= dr_nd; end
        if (rst) begin
            draft_ok <= 1'b0; nd <= 4'd0; bv <= 16'd0; pf_got <= 1'b0; aoff <= 4'd0;
            in_loopk <= 1'b0; K <= 0; kmax <= 16'd1; batch <= 16'd1; ks_sd <= 0;
            st <= S_IDLE; running <= 1'b0; unit <= 2'd0; in_loop <= 1'b0; H <= 0;
            in_loopl <= 1'b0; L <= 0; ls_sd <= 0;
            hs_scr <= 0; hs_xb <= 0; hs_sd <= 0; kvshift <= 0;
            cyc_total <= 0; cyc_vpu <= 0; cyc_mxu <= 0; cyc_dma <= 0; pos <= 0;
        end else begin
            if (running) begin
                cyc_total <= cyc_total + 1'b1;
                // (VPU and DMA busy counters dropped for area; RTL simulation gives the breakdown)
                if (unit == 2'd2) cyc_mxu <= cyc_mxu + 1'b1;
            end
            case (st)
                S_IDLE: if (run_start) begin
                    running <= 1'b1; pos <= 0; plen <= run_plen; ngen <= run_ngen; emitted <= 0;
                    cyc_total <= 0; cyc_vpu <= 0; cyc_mxu <= 0; cyc_dma <= 0;
                    in_loop <= 1'b0; H <= 0; in_loopl <= 1'b0; L <= 0;
                    in_loopk <= 1'b0; kmax <= 16'd1; batch <= 16'd1; K <= 16'd0;
                    bv <= 16'd0; draft_ok <= 1'b0; nd_run <= 4'd0; pf_got <= 1'b0;
                    pr_raddr <= 0; st <= S_TOK0;
                end
                S_TOK0:  st <= S_TOK0B;
                S_TOK0B: begin tok <= pr_rdata; pc <= 0; st <= S_FETCH; end

                S_FETCH:  begin im_raddr <= pc; st <= S_FETCH2; end
                S_FETCH2: st <= S_ADDR;                 // IMEM data valid next cycle
                S_ADDR:   begin
                    ins <= im_rdata;
                    p_stride <= (im_rdata[`C_OP] == OP_MXU) ? im_rdata[`M_PSTRIDE] : im_rdata[`D_PSTRIDE];
                    st <= S_PREP;
                end
                S_PREP: begin
                    p_mul <= pe * p_stride;
                    t_mul <= (ins[`D_T_IS_H] ? H : tok) * ins[`D_TSTRIDE];
                    rdA <= sreg[sidx_a];
                    rdB <= sreg[sidx_b];
                    st <= S_ISSUE;
                end
                S_ISSUE: begin
                    if (skip || op == OP_NOP) advance();
                    else case (op)
                        OP_SETS: begin
                            if (ins[`S_R] != 0) sreg[ins[`S_R]] <= ins[`S_IMM];
                            advance();
                        end
                        OP_SETH: begin
                            hs_scr <= ins[`H_HS_SCR]; hs_xb <= ins[`H_HS_XB];
                            hs_sd <= ins[`H_HS_SD]; kvshift <= ins[`H_KVSHIFT]; ls_sd <= ins[`H_LS_SD];
                            ks_sd <= ins[`H_KS_SD];
                            advance();
                        end
                        OP_SETK: begin
                            // first instruction of the program: fixes this run's batch.
                            // Speculative mode: the run that ends the prompt also carries
                            // drafts (after the prompt's last tokens), so wait for them
                            // first; SETK then executes again (pc unchanged).
                            kmax <= setk_kmax;
                            if (spec_en && pos < plen && (spec_all || left_in_prompt <= {12'd0, setk_kmax}) && !pf_got)
                                st <= S_WAITK;
                            else begin
                                batch <= setk_batch; K <= setk_batch - 4'd1;
                                advance();
                            end
                        end
                        OP_LOOPK: begin
                            in_loopk <= (ins[`L_LEN] != 0);
                            // pred: start at the first position whose next token matters
                            // (< KMAX whenever the loop body runs: the prompt-ending run)
                            K <= (ins[`L_PRED] && pos < plen) ? (plen[3:0] - 4'd1 - pos[3:0]) : 4'd0;
                            lk_rw <= ins[`L_RW];
                            lk_start <= pc + 1'b1; lk_end <= pc + ins[`L_LEN];
                            ring_mark <= 1'b1;
                            pc <= pc + 1'b1; st <= S_FETCH;
                        end
                        OP_LOOP: begin
                            in_loop <= (ins[`L_COUNT] != 0) && (ins[`L_LEN] != 0);
                            H <= 16'd0; lp_count <= ins[`L_COUNT];
                            lp_start <= pc + 1'b1; lp_end <= pc + ins[`L_LEN];
                            pc <= pc + 1'b1; st <= S_FETCH;
                        end
                        OP_LOOPL: begin
                            in_loopl <= (ins[`L_COUNT] != 0) && (ins[`L_LEN] != 0);
                            L <= 16'd0; ll_count <= ins[`L_COUNT];
                            ll_start <= pc + 1'b1; ll_end <= pc + ins[`L_LEN];
                            pc <= pc + 1'b1; st <= S_FETCH;
                        end
                        OP_END: st <= S_END;
                        OP_VOP: begin
                            v_start <= 1'b1; unit <= 2'd1;
                            v_op  <= ins[`V_VOP];
                            v_dst <= ins[`V_DST] + (ins[`V_DST_H] ? ((ins[`V_VOP] == VOP_QUANT8) ? h_xb : h_scr) : 13'd0);
                            v_a   <= ins[`V_A] + (ins[`V_A_H] ? h_scr : 13'd0);
                            v_b   <= ins[`V_B] + (ins[`V_B_H] ? h_scr : 13'd0);
                            v_n   <= ins[`V_NFP] ? (pe[13:0] + ins[`V_N]) : ins[`V_N];
                            v_ds  <= ins[`V_DS]; v_as <= ins[`V_AS]; v_bs <= ins[`V_BS];
                            v_bswap <= ins[`V_BSWAP];
                            v_s <= rdA; v_t <= rdB;
                            st <= S_WAIT;
                        end
                        OP_MXU: begin
                            m_start  <= 1'b1; unit <= 2'd2;
                            m_base   <= ins[`M_BASE] + p_mul + (ins[`M_BASE_KV] ? h_sd : 21'd0);
                            m_rows   <= ins[`M_RFP] ? (pe + ins[`M_ROWS]) : ins[`M_ROWS];
                            m_rwords <= ins[`M_RWFP] ? ((pe + 16'd4) >> 2) : ins[`M_RWORDS];
                            m_ncols  <= ins[`M_RWFP] ? (pe[13:0] + 14'd1) : 14'd0;
                            m_rstride <= ins[`M_RSTRIDE];
                            m_fmt <= ins[`M_FMT]; m_hdr <= ins[`M_HDR];
                            m_xscale <= rdA;
                            m_rscale <= (ins[`M_RSCALE] == 0) ? 32'h3F800000 : rdB;
                            m_xbase <= ins[`M_XBASE] + (ins[`M_HEAD_H] ? h_xb[12:4] : 9'd0);
                            m_out   <= ins[`M_OUT] + (ins[`M_HEAD_H] ? h_scr : 13'd0);
                            m_argmax <= ins[`M_ARGMAX]; m_accum <= ins[`M_ACCUM];
                            m_ring <= (ins[`M_BASE] == RING);
                            st <= S_WAIT;
                        end
                        OP_DMA: begin
                            d_start <= 1'b1; unit <= 2'd3;
                            d_mode  <= ins[`D_MODE];
                            d_addr  <= ins[`D_BASE] + p_mul + t_mul + (ins[`D_BASE_KV] ? h_sd : 21'd0)
                                       + (ins[`D_BASE_K] ? k_sd : 21'd0);
                            d_local <= ins[`D_LOCAL] + (ins[`D_LOCAL_H] ?
                                       (((ins[`D_MODE] == DMA_XROW) || (ins[`D_MODE] == DMA_SCATTER)) ? {1'b0, h_xb} : {1'b0, h_scr}) : 14'd0);
                            d_n     <= ins[`D_NFP] ? (pe[13:0] + ins[`D_N]) : ins[`D_N];
                            d_stride <= ins[`D_STRIDE]; d_fmt <= ins[`D_FMT];
                            d_sval  <= rdA;
                            d_ring  <= (ins[`D_BASE] == RING);
                            st <= S_WAIT;
                        end
                        default: advance();
                    endcase
                end
                S_WAIT: begin
                    if ((unit == 2'd1 && v_done) || (unit == 2'd2 && m_done) || (unit == 2'd3 && d_done)) begin
                        if (unit == 2'd1 && ins[`V_R] != 0) sreg[ins[`V_R]] <= v_r;
                        if (unit == 2'd2 && ins[`M_ARGMAX]) begin
                            // per-position best, first maximum in row order wins
                            if (!bv[K] || m_samp_key > bkey_r) begin
                                b_we <= 1'b1; b_wa <= K;
                                b_wd <= {m_samp_key, m_samp + (ins[`M_HEAD_H] ? h_arg : 16'd0)};
                                bv[K] <= 1'b1;
                            end
                        end
                        unit <= 2'd0;
                        advance();
                    end
                end
                S_END: begin
                    in_loop <= 1'b0; H <= 0; in_loopl <= 1'b0; L <= 0; in_loopk <= 1'b0;
                    if ((pos + batch) < plen) begin
                        pr_raddr <= pos[PR_AW-1:0] + {{(PR_AW-4){1'b0}}, batch}; st <= S_ENDTOK;
                    end else begin
                        // a token-emitting run: the one that ends the prompt (current
                        // token = the prompt's last, at batch index plen-1-pos) or a
                        // generation run (current token at index 0)
                        aoff <= (pos < plen) ? (plen[3:0] - 4'd1 - pos[3:0]) : 4'd0;
                        acc <= 4'd0; emi <= 4'd0; st <= S_ACC; rd_ok <= 1'b0;
                        // tree mode: no verification here - every slot's prediction from
                        // the current token on goes to the host, which walks the tree
                        if (tree_en) begin
                            acc <= batch[3:0] - 4'd1 - ((pos < plen) ? (plen[3:0] - 4'd1 - pos[3:0]) : 4'd0);
                            samp <= 16'd0;      // no current token of its own: the host picks it
                            st <= S_EMIT;       // (rd_ok cleared above)
                        end
                    end
                end
                // count the drafts that equal the chip's own prediction one position
                // earlier (two cycles a step: the reads of best / draft are registered)
                S_ACC: if (!rd_ok) rd_ok <= 1'b1;
                else begin
                    rd_ok <= 1'b0;
                    if (acc < nd_run && ({1'b0, aoff} + {1'b0, acc} + 5'd1 < {1'b0, batch}) && bidx_r == draft_r)
                        acc <= acc + 4'd1;
                    else begin samp <= bidx_r; emi <= 4'd0; st <= S_EMIT; end
                end
                // emit the accepted drafts, then the prediction after them (two cycles a token)
                S_EMIT: if (!rd_ok) rd_ok <= 1'b1;
                else begin
                    rd_ok <= 1'b0;
                    tok_valid <= 1'b1;
                    tok_out <= tree_en ? bidx_r : (emi < acc) ? draft_r : samp;
                    emitted <= emitted + 1'b1;
                    if (emi == acc) st <= S_NEXT;
                    else emi <= emi + 4'd1;
                end
                S_NEXT: begin
                    tok <= samp; bv <= 16'd0;
                    // speculative mode: mark the end of this run's tokens so the host
                    // knows how many drafts were accepted before choosing new ones
                    if (spec_en) begin tok_valid <= 1'b1; tok_out <= 16'hFFFE; end
                    if (emitted >= ngen && !tree_en) st <= S_STOPW;   // tree mode: the host stops ('P' 0xFFFF)
                    else begin
                        // the newest token (samp) is the next run's current token
                        pos <= ((pos < plen) ? (plen - 16'd1) : pos) + {12'd0, acc} + 16'd1;
                        batch <= 16'd1; K <= 16'd0; pc <= 0;
                        st <= spec_en ? S_WAITD : S_FETCH;
                    end
                end
                // the run that ends the prompt: its drafts (speculative mode)
                S_WAITK: if (draft_ok) begin
                    draft_ok <= 1'b0; nd_run <= nd; pf_got <= 1'b1;
                    st <= S_FETCH;
                    if (tree_en) begin                  // the host's position for this run
                        if (run_pos == 16'hFFFF) st <= S_STOPW;
                        else pos <= run_pos;
                    end
                end
                // generation with drafts: wait for the host's drafts for this run
                S_WAITD: if (draft_ok) begin
                    draft_ok <= 1'b0; nd_run <= nd;
                    st <= S_FETCH;
                    if (tree_en) begin
                        if (run_pos == 16'hFFFF) st <= S_STOPW;
                        else pos <= run_pos;
                    end
                end
                S_ENDTOK:  st <= S_ENDTOK2;
                S_ENDTOK2: begin
                    tok <= pr_rdata; pos <= pos + batch; pc <= 0; st <= S_FETCH; bv <= 16'd0;
                    pf_got <= 1'b0;                     // the next prompt run may wait for 'D' again
                    if (spec_all) begin tok_valid <= 1'b1; tok_out <= 16'hFFFE; end
                    // next run's batch (programs without SETK keep 1)
                    batch <= ((kmax < (plen - pos - batch)) ? kmax : (plen - pos - batch));
                    K <= ((kmax < (plen - pos - batch)) ? kmax : (plen - pos - batch)) - 16'd1;
                end
                // two idle cycles so host_if has sent the token's high byte
                S_STOPW: st <= S_STOP;
                S_STOP: begin
                    tok_valid <= 1'b1; tok_out <= 16'hFFFF; running <= 1'b0; st <= S_IDLE;
                end
                default: st <= S_IDLE;
            endcase
        end
    end
endmodule
