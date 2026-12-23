// Copies weights (LDW) and requantisation entries (LDQ) from external weight
// memory. Requests are pipelined; data returns in order after any latency.
`default_nettype none
module load_unit #(parameter int NT = 4) (
    input  wire          clk, rst_n,
    input  wire          start,
    input  wire  [127:0] body,
    output logic         done,
    output wire          busy,
    output wire          wm_req,
    output wire  [15:0]  wm_addr,
    input  wire          wm_ready,
    input  wire          wm_rvalid,
    input  wire  [63:0]  wm_rdata,
    output wire  [NT-1:0] t_we,
    output wire          t_ctx,
    output wire  [6:0]   t_row,
    output wire          q_we,
    output wire  [8:0]   q_addr,
    output wire  [63:0]  wdata
);
    `include "npu_defs.svh"
    load_t d;
    assign d = body;
    load_t i;
    logic active;
    logic [7:0] sent, rcvd;
    assign busy = active;
    wire unused = &{1'b0, d, i.pad, i.unit};

    assign wm_req  = active && sent != i.n;
    assign wm_addr = i.src + {8'd0, sent};
    wire   take    = active && wm_rvalid;
    for (genvar t = 0; t < NT; t++) begin : g_we
        assign t_we[t] = take && i.op == OP_LDW && i.tile == 3'(t);
    end
    assign t_ctx  = i.ctx;
    assign t_row  = i.dst + rcvd[6:0];
    assign q_we   = take && i.op == OP_LDQ;
    assign q_addr = {i.dst[4:0], 4'd0} + {1'b0, rcvd};
    assign wdata  = wm_rdata;

    always_ff @(posedge clk) begin
        done <= 1'b0;
        if (!rst_n) active <= 1'b0;
        else if (start) begin
            i <= d; active <= 1'b1; sent <= '0; rcvd <= '0;
        end else if (active) begin
            if (wm_req && wm_ready) sent <= sent + 8'd1;
            if (take) begin
                rcvd <= rcvd + 8'd1;
                if (rcvd == i.n - 8'd1) begin active <= 1'b0; done <= 1'b1; end
            end
        end
    end
endmodule
`default_nettype wire
