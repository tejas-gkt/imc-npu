// Memory wrappers. Replace the bodies with compiled SRAM macros for silicon.
`default_nettype none
module sram_1rw #(parameter int AW = 10, parameter int DW = 64) (
    input  wire           clk, en, we,
    input  wire  [AW-1:0] addr,
    input  wire  [DW-1:0] d,
    output logic [DW-1:0] q
);
    logic [DW-1:0] mem [0:(1<<AW)-1];
    always_ff @(posedge clk) if (en) begin
        if (we) mem[addr] <= d;
        else    q <= mem[addr];
    end
endmodule

module sram_1r1w #(parameter int AW = 8, parameter int DW = 384) (
    input  wire           clk, re, we,
    input  wire  [AW-1:0] raddr, waddr,
    input  wire  [DW-1:0] d,
    output logic [DW-1:0] q
);
    logic [DW-1:0] mem [0:(1<<AW)-1];
    always_ff @(posedge clk) begin
        if (we) mem[waddr] <= d;
        if (re) q <= mem[raddr];
    end
endmodule
`default_nettype wire
