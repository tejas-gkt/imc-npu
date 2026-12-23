// Loads a compiled program, then runs +n input maps through it. All traffic
// goes through the ports of the design. +stall=P makes the weight memory
// refuse requests P % of the time.
module tb_npu;
    parameter int NT = 4;
    parameter int LAT = 8;                              // weight-memory latency in cycles
    logic clk = 0, rst_n = 0;
    always #5 clk = ~clk;

    logic im_we = 0, h_req = 0, h_we = 0, go = 0;
    logic [9:0] im_waddr = 0;
    logic [255:0] im_wdata = 0;
    logic [11:0] h_addr = 0;
    logic [63:0] h_wdata = 0;
    wire h_gnt, running, finished, wm_req;
    wire [63:0] h_rdata;
    wire [15:0] wm_addr;
    logic wm_ready = 1;
    wire wm_rvalid;
    wire [63:0] wm_rdata;
    wire [31:0] c_cycles, c_evals, c_rows, c_gb, c_pb, c_wm;
    wire [32*(NT+2)-1:0] c_busy;
    imc_npu_top #(.NT(NT)) dut (.*);

    logic [63:0]  wm [0:65535];
    logic [255:0] prog [0:1023];
    logic [63:0]  img [0:1048575];
    logic [LAT-1:0] pv = 0;
    logic [63:0]  pd [0:LAT-1];
    int stall = 0;
    always_ff @(posedge clk) begin
        pv <= {pv[LAT-2:0], wm_req && wm_ready};
        pd[0] <= wm[wm_addr];
        for (int i = 1; i < LAT; i++) pd[i] <= pd[i-1];
        wm_ready <= $urandom_range(99) >= stall;
    end
    assign wm_rvalid = pv[LAT-1];
    assign wm_rdata = pd[LAT-1];

    string dir;
    int n = 1, np, ib, is, ob, os, f, tl, limit;
    initial begin
        void'($value$plusargs("dir=%s", dir));   void'($value$plusargs("n=%d", n));
        void'($value$plusargs("np=%d", np));     void'($value$plusargs("stall=%d", stall));
        void'($value$plusargs("ib=%d", ib));     void'($value$plusargs("is=%d", is));
        void'($value$plusargs("ob=%d", ob));     void'($value$plusargs("os=%d", os));
        if ($test$plusargs("vcd")) begin $dumpfile({dir, "/wave.vcd"}); $dumpvars(0, dut); end
        $readmemh({dir, "/prog.hex"}, prog, 0, np - 1);
        $readmemh({dir, "/wm.hex"}, wm);
        $readmemh({dir, "/in.hex"}, img, 0, n * is - 1);
        f = $fopen({dir, "/out.txt"}, "w");
        repeat (3) @(negedge clk);
        rst_n = 1;
        for (int i = 0; i < np; i++) begin
            im_we = 1; im_waddr = 10'(i); im_wdata = prog[i]; @(negedge clk);
        end
        im_we = 0;
        for (int k = 0; k < n; k++) begin
            for (int i = 0; i < is; i++) begin
                h_req = 1; h_we = 1; h_addr = 12'(ib + i); h_wdata = img[k * is + i]; @(negedge clk);
            end
            h_req = 0; h_we = 0; go = 1; @(negedge clk); go = 0;
            limit = 0;
            while (!finished) begin
                @(negedge clk);
                limit = limit + 1;
                if (limit > 5_000_000) begin $display("TIMEOUT"); $fatal; end
            end
            for (int i = 0; i < os; i++) begin
                h_req = 1; h_addr = 12'(ob + i); @(negedge clk);
                $fwrite(f, "%h ", h_rdata);
            end
            h_req = 0;
            $fwrite(f, "%0d %0d %0d %0d %0d %0d", c_cycles, c_evals, c_rows, c_gb, c_pb, c_wm);
            for (int u = 0; u < NT + 2; u++) $fwrite(f, " %0d", c_busy[32*u +: 32]);
            $fwrite(f, "\n");
        end
        $fclose(f);
        $finish;
    end

    // Optional trace for the timeline figure: unit, instruction number, start, end
    int tr = 0, seq [0:NT+1], t0 [0:NT+1], cyc = 0;
    initial if ($test$plusargs("trace")) begin
        string d; void'($value$plusargs("dir=%s", d)); tr = $fopen({d, "/trace.txt"}, "w");
        for (int u = 0; u < NT + 2; u++) seq[u] = 0;
    end
    always @(posedge clk) if (tr != 0) begin
        cyc <= go ? 0 : cyc + 1;
        for (int u = 0; u < NT + 2; u++) begin
            if (dut.start[u]) t0[u] <= cyc;
            if (dut.udone[u]) begin $fdisplay(tr, "%0d %0d %0d %0d", u, seq[u], t0[u], cyc); seq[u] <= seq[u] + 1; end
        end
    end
endmodule
