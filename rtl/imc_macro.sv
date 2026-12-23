// Functional model of one in-memory-computing macro: two weight contexts of
// 128 rows x 64 bitcells. Rows are read in groups of 16; every column returns
// how many selected rows store a 1. The 5-bit ADC is ideal here. Analog error
// is studied in sim/noise.py. A silicon version is a custom macro.
`default_nettype none
module imc_macro (
    input  wire         clk,
    // write port (decoupled, so one context can load while the other computes)
    input  wire         we,
    input  wire         wctx,
    input  wire  [6:0]  waddr,
    input  wire  [63:0] wdata,
    // compute port
    input  wire         eval,
    input  wire         ctx,
    input  wire  [2:0]  group,
    input  wire  [15:0] rwl,
    output logic [64*5-1:0] count         // one cycle after eval
);
    logic [63:0] mem [0:255];
    always_ff @(posedge clk) if (we) mem[{wctx, waddr}] <= wdata;

    // Column sums written as bit-sliced carry-save addition, which simulates
    // 64 columns at once instead of one cell at a time.
    logic [63:0] s0, s1, s2, s3, s4, c, t;
    always_comb begin
        {s0, s1, s2, s3, s4, c, t} = '0;
        for (int r = 0; r < 16; r++) begin
            c = rwl[r] ? mem[{ctx, group, 4'(r)}] : 64'd0;
            t = s0 & c; s0 = s0 ^ c; c = t;
            t = s1 & c; s1 = s1 ^ c; c = t;
            t = s2 & c; s2 = s2 ^ c; c = t;
            t = s3 & c; s3 = s3 ^ c; c = t;
            s4 = s4 | c;
        end
    end
    always_ff @(posedge clk)
        if (eval)
            for (int i = 0; i < 64; i++) count[5*i +: 5] <= {s4[i], s3[i], s2[i], s1[i], s0[i]};
endmodule
`default_nettype wire
