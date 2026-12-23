// Vector unit. Everything digital that is not a matrix-vector product:
//   ACC   PB[p] += mult * GB[g]   (or max): residual add, max and average pooling
//   RQ    GB[g]  = clamp(((PB[p] + bias) * mult + round) >> shift), clears PB[p]
//   FILL  GB[g]  = 0: feature-map borders
// Each walks an ny x nx grid. A pixel is one PB entry and one or two GB words.
`default_nettype none
module vector_unit (
    input  wire          clk, rst_n,
    input  wire          start,
    input  wire  [127:0] body,
    output logic         done,
    output wire          busy,
    output wire          gb_req, gb_we,
    output wire  [11:0]  gb_addr,
    output wire  [63:0]  gb_wdata,
    input  wire          gb_gnt,
    input  wire  [63:0]  gb_rdata,
    output wire          pb_req, pb_rd, pb_max,
    output wire  [7:0]   pb_addr,
    output wire  [383:0] pb_data,
    input  wire          pb_gnt,
    input  wire  [383:0] pb_rdata,
    // requantisation table write port
    input  wire          q_we,
    input  wire  [8:0]   q_addr,           // {entry, lane}
    input  wire  [39:0]  q_data            // {mult[15:0], bias[23:0]}
);
    `include "npu_defs.svh"
    vec_t d;
    assign d = body;
    vec_t i;
    logic active;
    assign busy = active;
    wire unused = &{1'b0, d.pad, d.rsvd, d.unit, i.pad, i.rsvd, i.unit, i.gb, i.pb};
    wire is_acc = i.op == OP_ACC, is_rq = i.op == OP_RQ;

    // Two address walkers: one on the global-buffer side, one on the PB side.
    logic        g_run, p_run, gw;
    logic [6:0]  gx, gy, px, py;
    logic [11:0] g_row, g_pix;
    logic [7:0]  p_row, p_pix;
    wire g_last = gx == i.nx - 7'd1 && gy == i.ny - 7'd1 && gw == i.nw2;
    wire p_last = px == i.nx - 7'd1 && py == i.ny - 7'd1;

    // Small FIFO between the two sides, with credits for requests in flight.
    logic [127:0] fifo [0:7];
    logic [2:0]   wp, rp;
    logic [3:0]   lvl, resv;               // resv counts reserved slots, lvl filled ones
    logic         push, pop;
    logic [127:0] push_d;
    wire  [127:0] head = fifo[rp];
    wire          ne = lvl != 4'd0;
    wire          credit = resv < 4'd8;

    assign gb_req   = active && g_run && (is_acc ? (credit || gw) : is_rq ? ne : 1'b1);
    assign gb_we    = !is_acc;
    assign gb_addr  = g_pix + {11'd0, gw};
    assign gb_wdata = !is_rq ? 64'd0 : gw ? head[127:64] : head[63:0];

    assign pb_req   = active && p_run && (is_acc ? ne : is_rq && credit);
    assign pb_rd    = is_rq;
    assign pb_max   = i.maxm;
    assign pb_addr  = p_pix;
    for (genvar l = 0; l < 16; l++) begin : g_scale
        wire signed [15:0] m = $signed(head[8*l +: 8]) * i.mult;
        assign pb_data[24*l +: 24] = 24'(m);
    end

    wire g_go = gb_req && gb_gnt, p_go = pb_req && pb_gnt;
    wire g_pixel = g_go && gw == i.nw2;    // last word of a pixel
    assign pop = is_acc ? p_go : is_rq && g_pixel;
    wire reserve = is_acc ? (g_go && !gw) : is_rq && p_go;

    // ACC: collect the words of a pixel.
    logic        r_v, r_w;
    logic [63:0] low;
    // RQ: read latency 2, then add bias and multiply, then round and clamp.
    logic [1:0]  q_pipe;
    logic        m_v;
    logic signed [41:0] prod [0:15];
    // One small memory per lane, so that an entry is read in a single cycle.
    logic signed [23:0] bias [0:15];
    logic        [15:0] mul  [0:15];
    for (genvar l = 0; l < 16; l++) begin : g_table
        logic [39:0] t [0:31];
        always_ff @(posedge clk) if (q_we && q_addr[3:0] == 4'(l)) t[q_addr[8:4]] <= q_data;
        assign {mul[l], bias[l]} = t[i.qb];
    end
    logic [127:0] rq;
    always_comb
        for (int l = 0; l < 16; l++) begin : lane
            logic signed [41:0] v;
            v = (prod[l] + (i.shift == 0 ? 42'sd0 : (42'sd1 <<< (i.shift - 6'd1)))) >>> i.shift;
            rq[8*l +: 8] = v > 42'sd127 ? 8'd127
                         : v < (i.relu ? 42'sd0 : -42'sd128) ? (i.relu ? 8'd0 : 8'h80) : v[7:0];
        end
    always_ff @(posedge clk) begin
        if (r_v && !r_w) low <= gb_rdata;
        r_w <= gw;
        if (q_pipe[1])
            for (int l = 0; l < 16; l++)
                prod[l] <= (42'($signed(pb_rdata[24*l +: 24])) + 42'(bias[l])) * $signed({26'd0, mul[l]});
        if (!rst_n || start) begin
            r_v <= 1'b0; q_pipe <= '0; m_v <= 1'b0;
        end else begin
            r_v <= is_acc && g_go; q_pipe <= {q_pipe[0], is_rq && p_go}; m_v <= q_pipe[1];
        end
    end
    assign push   = is_acc ? r_v && r_w == i.nw2 : m_v;
    assign push_d = is_rq ? rq : i.nw2 ? {gb_rdata, low} : {64'd0, gb_rdata};

    always_ff @(posedge clk) begin
        done <= 1'b0;
        if (push) fifo[wp] <= push_d;
        if (!rst_n) begin
            active <= 1'b0; g_run <= 1'b0; p_run <= 1'b0; {wp, rp, lvl, resv} <= '0;
        end else begin
            if (push) wp <= wp + 3'd1;
            if (pop)  rp <= rp + 3'd1;
            lvl  <= lvl + 4'(push) - 4'(pop);
            resv <= resv + 4'(reserve) - 4'(pop);
            if (g_go) begin
                gw <= gw ^ i.nw2;
                if (gw == i.nw2) begin
                    gx <= gx + 7'd1; g_pix <= g_pix + {6'd0, i.gsx};
                    if (gx == i.nx - 7'd1) begin
                        gx <= '0; gy <= gy + 7'd1; g_row <= g_row + i.gsy; g_pix <= g_row + i.gsy;
                    end
                    if (g_last) g_run <= 1'b0;
                end
            end
            if (p_go) begin
                px <= px + 7'd1; p_pix <= p_pix + {7'd0, i.psx};
                if (px == i.nx - 7'd1) begin
                    px <= '0; py <= py + 7'd1; p_row <= p_row + i.psy; p_pix <= p_row + i.psy;
                end
                if (p_last) p_run <= 1'b0;
            end
            if (active && (is_acc ? p_go && p_last : g_go && g_last)) begin
                active <= 1'b0; done <= 1'b1;
            end
            if (start) begin
                i <= d; active <= 1'b1; g_run <= 1'b1; p_run <= d.op != OP_FILL;
                {gx, gy, px, py, gw} <= '0;
                g_row <= d.gb; g_pix <= d.gb; p_row <= d.pb; p_pix <= d.pb;
            end
        end
    end
endmodule
`default_nettype wire
