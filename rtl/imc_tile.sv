// One compute tile: address generator, double input buffer, IMC macro,
// shift-and-add and an output register that is committed to the PB.
//
// For every output pixel the tile gathers nkh x nkw words from the global
// buffer, then feeds them to the array bit by bit, 16 rows (two words) at a
// time. Fetching pixel n+1 overlaps computing pixel n.
`default_nettype none
module imc_tile (
    input  wire          clk, rst_n,
    input  wire          start,
    input  wire  [127:0] body,
    output logic         done,
    output wire          busy,
    // global buffer read port, data one cycle after grant
    output wire          gb_req,
    output wire  [11:0]  gb_addr,
    input  wire          gb_gnt,
    input  wire  [63:0]  gb_rdata,
    // accumulate port of the partial-sum buffer
    output logic         pb_req,
    output logic [7:0]   pb_addr,
    output logic [16*24-1:0] pb_data,
    input  wire          pb_gnt,
    // weight write port
    input  wire          we,
    input  wire          wctx,
    input  wire  [6:0]   waddr,
    input  wire  [63:0]  wdata,
    // activity
    output wire          ev_eval,
    output wire  [4:0]   ev_rows
);
    `include "npu_defs.svh"
    mvm_t d;
    assign d = body;
    mvm_t i;
    logic active;
    assign busy = active;
    wire unused = &{1'b0, d.pad, d.rsvd, d.unit, d.op, i.pad, i.rsvd, i.unit, i.op, i.pb, i.psy, i.base};

    // ------------------------------------------------------------ fetch
    logic        f_run;
    logic [6:0]  fx, fy;
    logic [2:0]  fk;
    logic [4:0]  fw;
    logic [3:0]  fidx;
    logic [11:0] a_row, a_pix, a_ker;
    logic        fbuf, cbuf;
    logic [1:0]  full;                       // buffer holds a complete pixel
    logic [63:0] ibuf [0:1][0:15];
    logic        r_v, r_buf, r_last;
    logic [3:0]  r_idx;

    // r_last covers the cycle in which the final word of this buffer lands
    assign gb_req  = f_run && !full[fbuf] && !(r_v && r_last && r_buf == fbuf);
    assign gb_addr = a_ker + {7'd0, fw};
    wire w_end = fw == i.nkw - 5'd1;
    wire k_end = fk == i.nkh - 3'd1;
    wire x_end = fx == i.nx - 7'd1;
    wire y_end = fy == i.ny - 7'd1;
    logic c_release;                         // compute has finished with cbuf

    always_ff @(posedge clk) begin
        if (r_v) ibuf[r_buf][r_idx] <= gb_rdata;
        if (!rst_n) begin
            f_run <= 1'b0; full <= '0; fbuf <= 1'b0; r_v <= 1'b0;
        end else begin
            r_v    <= gb_req && gb_gnt;
            r_buf  <= fbuf; r_idx <= fidx; r_last <= w_end && k_end;
            if (r_v && r_last) full[r_buf] <= 1'b1;
            if (c_release)     full[cbuf]  <= 1'b0;
            if (start) begin
                f_run <= 1'b1; {fx, fy, fk, fw, fidx} <= '0;
                a_row <= d.base; a_pix <= d.base; a_ker <= d.base;
            end else if (gb_req && gb_gnt) begin
                fidx <= fidx + 4'd1; fw <= fw + 5'd1;
                if (w_end) begin
                    fw <= '0; fk <= fk + 3'd1; a_ker <= a_ker + i.ksy;
                    if (k_end) begin
                        fk <= '0; fidx <= '0; fbuf <= !fbuf; fx <= fx + 7'd1;
                        a_pix <= a_pix + {6'd0, i.isx}; a_ker <= a_pix + {6'd0, i.isx};
                        if (x_end) begin
                            fx <= '0; fy <= fy + 7'd1;
                            a_row <= a_row + i.isy; a_pix <= a_row + i.isy; a_ker <= a_row + i.isy;
                            if (y_end) f_run <= 1'b0;
                        end
                    end
                end
            end
        end
    end

    // ------------------------------------------------------------ compute
    logic [2:0] bitn, grp;
    logic [5:0] nwords;                      // nkh * nkw, at most 16
    wire  [2:0] last_grp = 3'((nwords - 6'd1) >> 1);
    wire  [2:0] last_bit = i.nonneg ? 3'd6 : 3'd7;
    wire        g_end = grp == last_grp;
    wire        b_end = bitn == last_bit;
    logic       s1_v, s1_first, s1_last, s1_neg;
    logic [2:0] s1_bit;
    logic       fin;                         // accumulator holds a finished pixel
    // Only the step that finishes a pixel can stall, and only while an older
    // result still waits for the partial-sum buffer.
    wire        stall = fin && pb_req && !pb_gnt;
    wire        eval  = active && full[cbuf] && !stall && !(s1_v && s1_last && pb_req && !pb_gnt);
    assign c_release  = eval && g_end && b_end;

    logic [15:0] rwl;
    always_comb
        for (int r = 0; r < 16; r++)
            rwl[r] = ibuf[cbuf][{grp, r[3]}][{r[2:0], bitn}] &&
                     ({2'b0, grp, r[3]} < nwords);
    assign ev_eval = eval;
    assign ev_rows = eval ? 5'($countones(rwl)) : 5'd0;

    wire [64*5-1:0] count;
    imc_macro u_macro (.clk, .we, .wctx, .waddr, .wdata, .eval, .ctx(i.ctx), .group(grp), .rwl, .count);

    logic signed [23:0] acc [0:15], term [0:15];
    always_comb
        for (int l = 0; l < 16; l++) begin : lane
            logic signed [8:0] s;
            s = $signed({4'b0, count[20*l +: 5]}) + $signed({3'b0, count[20*l+5 +: 5], 1'b0})
              + $signed({2'b0, count[20*l+10 +: 5], 2'b0}) - $signed({1'b0, count[20*l+15 +: 5], 3'b0});
            term[l] = 24'(s) <<< s1_bit;
            if (s1_neg) term[l] = -term[l];
        end

    logic [6:0] cx, cy;
    logic [7:0] p_row, p_pix;
    wire last_pix = cx == i.nx - 7'd1 && cy == i.ny - 7'd1;
    logic all_out;                           // last pixel is in the output register

    always_ff @(posedge clk) begin
        done <= 1'b0;
        if (s1_v) for (int l = 0; l < 16; l++) acc[l] <= s1_first ? term[l] : acc[l] + term[l];
        if (!rst_n) begin
            active <= 1'b0; s1_v <= 1'b0; fin <= 1'b0; pb_req <= 1'b0; cbuf <= 1'b0; all_out <= 1'b0;
            {bitn, grp} <= '0;
        end else begin
            s1_v <= eval;
            if (eval) begin
                s1_first <= bitn == 0 && grp == 0; s1_last <= g_end && b_end;
                s1_bit <= bitn; s1_neg <= !i.nonneg && bitn == 3'd7;
                grp <= grp + 3'd1;
                if (g_end) begin grp <= '0; bitn <= bitn + 3'd1; end
                if (g_end && b_end) begin bitn <= '0; cbuf <= !cbuf; end
            end
            if (pb_gnt) pb_req <= 1'b0;
            if (s1_v && s1_last) fin <= 1'b1;
            else if (fin && !stall) fin <= 1'b0;
            if (fin && !stall) begin
                pb_req <= 1'b1; pb_addr <= p_pix;
                for (int l = 0; l < 16; l++) pb_data[24*l +: 24] <= acc[l];
                all_out <= last_pix;
                cx <= cx + 7'd1; p_pix <= p_pix + 8'd1;
                if (cx == i.nx - 7'd1) begin
                    cx <= '0; cy <= cy + 7'd1; p_row <= p_row + i.psy; p_pix <= p_row + i.psy;
                end
            end
            if (pb_req && pb_gnt && all_out) begin
                active <= 1'b0; done <= 1'b1; all_out <= 1'b0;
            end
            if (start) begin
                i <= d; active <= 1'b1; {cx, cy} <= '0; p_row <= d.pb; p_pix <= d.pb;
                nwords <= 6'(d.nkh) * 6'(d.nkw);
            end
        end
    end
endmodule
`default_nettype wire
