// Shared constants and instruction layout. compiler/isa.py holds the same table.
// Included inside each module that needs it, so it has no include guard.
// Memories: global buffer 4096 x 64 bit, partial-sum buffer 256 x 16 lanes x 24 bit,
// requantisation table 32 entries x 16 lanes, weight memory 64-bit words, 16-bit address.
/* verilator lint_off UNUSEDPARAM */
localparam logic [3:0] OP_END = 4'd0, OP_MVM = 4'd1, OP_ACC = 4'd2, OP_RQ = 4'd3,
                       OP_FILL = 4'd4, OP_LDW = 4'd5, OP_LDQ = 4'd6;
localparam logic [3:0] U_VEC = 4'd8, U_LOAD = 4'd9;
/* verilator lint_on UNUSEDPARAM */

// Instruction: [127:0] body, [128 +: 10*u] completion count of unit u to wait for.
typedef struct packed {          // tile
    logic [34:0] pad;
    logic        ctx;            // which weight context to use
    logic        nonneg;         // inputs >= 0: skip the sign bit-plane
    logic [11:0] base;           // GB address of the first input word
    logic [11:0] ksy;            // step between kernel rows
    logic [5:0]  isx;            // step between output pixels
    logic [11:0] isy;            // step between output rows
    logic [2:0]  nkh;            // kernel rows
    logic [4:0]  nkw;            // words per kernel row
    logic [7:0]  pb;             // PB address of the first output pixel
    logic [7:0]  psy;            // PB step between output rows
    logic [6:0]  ny, nx;
    logic [2:0]  rsvd;
    logic [3:0]  unit, op;
} mvm_t;                         // 128 bit

typedef struct packed {          // vector unit: ACC, RQ, FILL
    logic [32:0] pad;
    logic        maxm;           // ACC: maximum instead of sum
    logic signed [7:0] mult;     // ACC: scale factor
    logic        relu;           // RQ: clamp at 0
    logic [5:0]  shift;          // RQ
    logic [4:0]  qb;             // RQ: table entry
    logic        nw2;            // two GB words (16 lanes) per pixel instead of one
    logic        psx;            // PB step between pixels (0 or 1)
    logic [11:0] gb;
    logic [5:0]  gsx;
    logic [11:0] gsy;
    logic [7:0]  pb;
    logic [7:0]  psy;
    logic [6:0]  ny, nx;
    logic [3:0]  rsvd;
    logic [3:0]  unit, op;
} vec_t;

typedef struct packed {          // loader: LDW, LDQ
    logic [84:0] pad;
    logic [15:0] src;            // weight-memory word address
    logic [2:0]  tile;
    logic        ctx;
    logic [6:0]  dst;            // first row (LDW) or first entry (LDQ)
    logic [7:0]  n;              // words
    logic [3:0]  unit, op;
} load_t;
