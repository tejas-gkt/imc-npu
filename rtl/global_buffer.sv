// Global activation buffer: 4096 x 64 bit in four word-interleaved,
// single-ported banks. Each bank serves one client per cycle, round robin.
`default_nettype none
module global_buffer #(parameter int N = 6) (
    input  wire              clk, rst_n,
    input  wire  [N-1:0]     req,
    input  wire  [N-1:0]     we,
    input  wire  [12*N-1:0]  addr,
    input  wire  [64*N-1:0]  wdata,
    output logic [N-1:0]     gnt,
    output logic [64*N-1:0]  rdata        // one cycle after gnt
);
    localparam int IW = $clog2(N);
    wire  [N-1:0]  bgnt [0:3];
    wire  [63:0]   bq [0:3];
    logic [1:0]    sel [0:N-1];

    for (genvar b = 0; b < 4; b++) begin : g_bank
        logic [N-1:0]  breq, g;
        assign bgnt[b] = g;
        logic [IW-1:0] last, win;
        logic          any;
        always_comb begin
            for (int c = 0; c < N; c++) breq[c] = req[c] && addr[12*c +: 2] == 2'(b);
            win = '0; any = 1'b0;
            for (int k = N; k >= 1; k--) begin : pick       // closest client after `last` wins
                logic [IW-1:0] c;
                c = IW'((32'(last) + k) % N);
                if (breq[c]) begin win = c; any = 1'b1; end
            end
            g = '0;
            if (any) g[win] = 1'b1;
        end
        always_ff @(posedge clk)
            if (!rst_n) last <= '0;
            else if (any) last <= win;

        logic [9:0]  a;
        logic        w;
        logic [63:0] d;
        always_comb begin
            a = '0; w = 1'b0; d = '0;
            for (int c = 0; c < N; c++)
                if (g[c]) begin
                    a = addr[12*c+2 +: 10]; w = we[c]; d = wdata[64*c +: 64];
                end
        end
        sram_1rw #(.AW(10), .DW(64)) u_ram (.clk, .en(any), .we(w), .addr(a), .d, .q(bq[b]));
    end

    always_comb begin
        gnt = bgnt[0] | bgnt[1] | bgnt[2] | bgnt[3];
        for (int c = 0; c < N; c++) rdata[64*c +: 64] = bq[sel[c]];
    end
    always_ff @(posedge clk)
        for (int c = 0; c < N; c++) sel[c] <= addr[12*c +: 2];
endmodule
`default_nettype wire
