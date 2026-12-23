// Fetches the program in order and hands each instruction to the queue of its
// unit. Units run independently. An instruction starts when its unit is idle
// and every unit u has completed at least dep[u] instructions.
//
// This cannot deadlock if every dependency points backwards in program order:
// the oldest unfinished instruction is at the head of its queue, and everything
// it waits for is older and therefore finished.
`default_nettype none
module dispatcher #(parameter int NT = 4, parameter int QDEPTH_LOG2 = 2) (
    input  wire              clk, rst_n,
    input  wire              go,
    output logic             running,
    output logic             finished,
    output wire  [9:0]       im_addr,
    input  wire  [255:0]     im_q,              // one cycle after im_addr
    output logic [NT+1:0]    u_start,           // tiles, vector unit, loader
    output wire  [128*(NT+2)-1:0] u_body,
    input  wire  [NT+1:0]    u_done
);
    `include "npu_defs.svh"
    localparam int NU = NT + 2;
    localparam int QD = 1 << QDEPTH_LOG2;

    logic [9:0] pc;
    logic       v, ended;
    wire  [3:0] op = im_q[3:0], unit = im_q[7:4];
    // unit number in the program -> port index
    wire  [3:0] port = unit == U_VEC ? 4'(NT) : unit == U_LOAD ? 4'(NT + 1) : unit;
    logic [NU-1:0] q_full, q_idle;
    wire  accept = v && !ended && (op == OP_END || !q_full[port[$clog2(NU)-1:0]]);
    assign im_addr = accept ? pc + 10'd1 : pc;
    wire unused = &{1'b0, im_q[255:228]};

    logic [9:0] cnt [0:NU-1];
    for (genvar u = 0; u < NU; u++) begin : g_u
        logic [227:8] q [0:QD-1];
        logic [3:0]   qop [0:QD-1];
        logic [QDEPTH_LOG2-1:0] wp, rp;
        logic [QDEPTH_LOG2:0]   lvl;
        logic         active, ready;
        wire  [227:8] h = q[rp];
        assign q_full[u] = lvl == (QDEPTH_LOG2+1)'(QD);
        assign q_idle[u] = lvl == '0 && !active;
        always_comb begin
            ready = 1'b1;
            for (int k = 0; k < NU; k++) begin : dep
                int s;
                s = k < NT ? k : k - NT + 8;          // slot in the instruction
                if (cnt[k] < h[128 + 10*s +: 10]) ready = 1'b0;
            end
        end
        wire push = accept && op != OP_END && port == 4'(u);
        wire pop  = lvl != '0 && ready && !active;
        assign u_start[u] = pop;
        assign u_body[128*u +: 128] = {h[127:8], 4'(u), qop[rp]};
        always_ff @(posedge clk) begin
            if (push) begin q[wp] <= im_q[227:8]; qop[wp] <= op; end
            if (!rst_n || go) begin
                wp <= '0; rp <= '0; lvl <= '0; active <= 1'b0; cnt[u] <= '0;
            end else begin
                if (push) wp <= wp + 1'b1;
                if (pop)  begin rp <= rp + 1'b1; active <= 1'b1; end
                if (u_done[u]) begin active <= 1'b0; cnt[u] <= cnt[u] + 1'b1; end
                lvl <= lvl + (QDEPTH_LOG2+1)'(push) - (QDEPTH_LOG2+1)'(pop);
            end
        end
    end

    always_ff @(posedge clk) begin
        finished <= 1'b0;
        if (!rst_n) begin
            running <= 1'b0; v <= 1'b0; ended <= 1'b0; pc <= '0;
        end else if (go) begin
            running <= 1'b1; v <= 1'b0; ended <= 1'b0; pc <= '0;
        end else if (running) begin
            v <= 1'b1;
            pc <= im_addr;
            if (accept && op == OP_END) ended <= 1'b1;
            if (ended && &q_idle) begin running <= 1'b0; finished <= 1'b1; v <= 1'b0; end
        end
    end
endmodule
`default_nettype wire
