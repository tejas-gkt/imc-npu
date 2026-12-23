// Partial-sum buffer: 256 entries of 16 x 24 bit with an accumulator in front.
//
// Accumulators clear themselves: an entry is valid from its first write until
// it is read, and the first write to an invalid entry stores instead of adding.
// Contributions to one entry may therefore arrive in any order, from any tile,
// without a "first" flag in the program.
`default_nettype none
module psum_buffer #(parameter int N = 5) (    // clients: tiles, then the vector unit
    input  wire               clk, rst_n,
    input  wire  [N-1:0]      req,
    input  wire  [8*N-1:0]    addr,
    input  wire  [384*N-1:0]  data,
    input  wire               maxm,            // vector unit only: maximum, not sum
    input  wire               rd,              // vector unit only: read and clear
    output logic [N-1:0]      gnt,
    output wire  [383:0]      rdata,           // two cycles after gnt
    output wire               ev_op
);
    localparam int IW = $clog2(N);
    logic [IW-1:0] last, win;
    logic          any;
    always_comb begin
        win = '0; any = 1'b0;
        for (int k = N; k >= 1; k--) begin : pick
            logic [IW-1:0] c;
            c = IW'((32'(last) + k) % N);
            if (req[c]) begin win = c; any = 1'b1; end
        end
    end
    wire [7:0] a = addr[8*win +: 8];
    wire is_vec = win == IW'(N-1);

    // stage 1: SRAM read; stage 2: add and write back
    logic         s1_v, s1_rd, s1_max, s1_valid;
    logic [7:0]   s1_a;
    logic [383:0] s1_d, sum, q;
    logic [255:0] valid;
    wire hazard = s1_v && s1_a == a;           // read-modify-write of the same entry in flight
    wire go = any && !hazard;
    always_comb begin gnt = '0; if (go) gnt[win] = 1'b1; end
    assign ev_op = go;

    sram_1r1w #(.AW(8), .DW(384)) u_ram (
        .clk, .re(go), .raddr(a), .we(s1_v && !s1_rd), .waddr(s1_a), .d(sum), .q);

    always_comb
        for (int l = 0; l < 16; l++) begin : lane
            logic signed [23:0] o, n;
            o = q[24*l +: 24]; n = s1_d[24*l +: 24];
            sum[24*l +: 24] = !s1_valid ? n : s1_max ? (o > n ? o : n) : o + n;
        end

    logic [383:0] r_q;
    assign rdata = r_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            last <= '0; s1_v <= 1'b0; valid <= '0;
        end else begin
            s1_v <= go;
            if (go) begin
                last <= win;
                valid[a] <= !(is_vec && rd);
            end
        end
        if (go) begin
            s1_a <= a; s1_d <= data[384*win +: 384]; s1_valid <= valid[a];
            s1_rd <= is_vec && rd; s1_max <= is_vec && maxm;
        end
        if (s1_v && s1_rd) r_q <= s1_valid ? q : '0;
    end
endmodule
`default_nettype wire
