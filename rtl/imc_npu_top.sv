// Multi-array in-memory-computing neural network accelerator.
// See docs/architecture.md for the block diagram and the instruction set.
`default_nettype none
module imc_npu_top #(parameter int NT = 4) (    // number of tiles, 1 to 8
    input  wire          clk, rst_n,
    // host: write the program, read and write the global buffer while idle
    input  wire          im_we,
    input  wire  [9:0]   im_waddr,
    input  wire  [255:0] im_wdata,
    input  wire          h_req, h_we,
    input  wire  [11:0]  h_addr,
    input  wire  [63:0]  h_wdata,
    output wire          h_gnt,
    output wire  [63:0]  h_rdata,
    input  wire          go,
    output wire          running,
    output wire          finished,
    // external weight memory
    output wire          wm_req,
    output wire  [15:0]  wm_addr,
    input  wire          wm_ready,
    input  wire          wm_rvalid,
    input  wire  [63:0]  wm_rdata,
    // activity counters, cleared by go
    output logic [31:0]  c_cycles, c_evals, c_rows, c_gb, c_pb, c_wm,
    output logic [32*(NT+2)-1:0] c_busy
);
    localparam int NU = NT + 2;
    wire [9:0]   im_addr;
    wire [255:0] im_q;
    sram_1r1w #(.AW(10), .DW(256)) u_imem (.clk, .re(1'b1), .raddr(im_addr), .we(im_we),
                                           .waddr(im_waddr), .d(im_wdata), .q(im_q));

    wire [NU-1:0]     start, udone, ubusy;
    wire [128*NU-1:0] body;
    dispatcher #(.NT(NT)) u_disp (.clk, .rst_n, .go, .running, .finished, .im_addr, .im_q,
                                  .u_start(start), .u_body(body), .u_done(udone));

    // global buffer clients: tiles, vector unit, host
    wire [NT+1:0]        g_req, g_we, g_gnt;
    wire [12*(NT+2)-1:0] g_addr;
    wire [64*(NT+2)-1:0] g_wd, g_rd;
    global_buffer #(.N(NT + 2)) u_gb (.clk, .rst_n, .req(g_req), .we(g_we), .addr(g_addr),
                                      .wdata(g_wd), .gnt(g_gnt), .rdata(g_rd));
    assign g_req[NT+1] = h_req;  assign g_we[NT+1] = h_we;
    assign g_addr[12*(NT+1) +: 12] = h_addr;  assign g_wd[64*(NT+1) +: 64] = h_wdata;
    assign h_gnt = g_gnt[NT+1];  assign h_rdata = g_rd[64*(NT+1) +: 64];

    // partial-sum buffer clients: tiles, vector unit
    wire [NT:0]          p_req, p_gnt;
    wire [8*(NT+1)-1:0]  p_addr;
    wire [384*(NT+1)-1:0] p_data;
    wire [383:0]         p_rdata;
    wire                 p_max, p_rd, ev_pb;
    psum_buffer #(.N(NT + 1)) u_pb (.clk, .rst_n, .req(p_req), .addr(p_addr), .data(p_data), .maxm(p_max),
                                    .rd(p_rd), .gnt(p_gnt), .rdata(p_rdata), .ev_op(ev_pb));

    wire [NT-1:0] t_we;
    wire          t_ctx, q_we;
    wire [6:0]    t_row;
    wire [8:0]    q_addr;
    wire [63:0]   l_wd;
    wire [NT-1:0]   ev_eval;
    wire [5*NT-1:0] ev_rows;
    for (genvar t = 0; t < NT; t++) begin : g_tile
        assign g_we[t] = 1'b0;
        assign g_wd[64*t +: 64] = 64'd0;
        imc_tile u_tile (
            .clk, .rst_n, .start(start[t]), .body(body[128*t +: 128]), .done(udone[t]), .busy(ubusy[t]),
            .gb_req(g_req[t]), .gb_addr(g_addr[12*t +: 12]), .gb_gnt(g_gnt[t]), .gb_rdata(g_rd[64*t +: 64]),
            .pb_req(p_req[t]), .pb_addr(p_addr[8*t +: 8]), .pb_data(p_data[384*t +: 384]), .pb_gnt(p_gnt[t]),
            .we(t_we[t]), .wctx(t_ctx), .waddr(t_row), .wdata(l_wd),
            .ev_eval(ev_eval[t]), .ev_rows(ev_rows[5*t +: 5]));
    end

    vector_unit u_vec (
        .clk, .rst_n, .start(start[NT]), .body(body[128*NT +: 128]), .done(udone[NT]), .busy(ubusy[NT]),
        .gb_req(g_req[NT]), .gb_we(g_we[NT]), .gb_addr(g_addr[12*NT +: 12]), .gb_wdata(g_wd[64*NT +: 64]),
        .gb_gnt(g_gnt[NT]), .gb_rdata(g_rd[64*NT +: 64]),
        .pb_req(p_req[NT]), .pb_rd(p_rd), .pb_max(p_max), .pb_addr(p_addr[8*NT +: 8]),
        .pb_data(p_data[384*NT +: 384]), .pb_gnt(p_gnt[NT]), .pb_rdata(p_rdata),
        .q_we, .q_addr, .q_data(l_wd[39:0]));

    load_unit #(.NT(NT)) u_load (
        .clk, .rst_n, .start(start[NT+1]), .body(body[128*(NT+1) +: 128]), .done(udone[NT+1]), .busy(ubusy[NT+1]),
        .wm_req, .wm_addr, .wm_ready, .wm_rvalid, .wm_rdata,
        .t_we, .t_ctx, .t_row, .q_we, .q_addr, .wdata(l_wd));

    logic [7:0] rows;
    always_comb begin
        rows = '0;
        for (int t = 0; t < NT; t++) rows = rows + 8'(ev_rows[5*t +: 5]);
    end
    always_ff @(posedge clk)
        if (!rst_n || go) begin
            {c_cycles, c_evals, c_rows, c_gb, c_pb, c_wm, c_busy} <= '0;
        end else if (running) begin
            c_cycles <= c_cycles + 32'd1;
            c_evals  <= c_evals + 32'($countones(ev_eval));
            c_rows   <= c_rows + 32'(rows);
            c_gb     <= c_gb + 32'($countones(g_gnt));
            c_pb     <= c_pb + 32'(ev_pb);
            c_wm     <= c_wm + 32'(wm_rvalid);
            for (int u = 0; u < NU; u++) c_busy[32*u +: 32] <= c_busy[32*u +: 32] + 32'(ubusy[u]);
        end
endmodule
`default_nettype wire
