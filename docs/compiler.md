# Compiler

Input: the float weights and activation ranges in `data/*.npz`. Output: a program,
a weight image and the addresses of input and output.

1. **Quantise** (`quantize.py`). Weights become 4-bit with one scale per output
   channel, activations 8-bit. Scales turn into a 16-bit multiplier and a shift.
2. **Cut** (`codegen.py`). Outputs are split into groups of 16. The kernel is split
   into pieces of at most 16 words (128 rows). Each combination is one weight block.
3. **Allocate feature maps.** First-fit in the global buffer by lifetime.
4. **Choose strips.** A layer is processed in strips of rows, because partial sums
   for a whole map may not fit. The compiler emits the layer for several strip
   heights and two loop orders and keeps the version that finishes first.
5. **Place work.** For every strip and block, each tile is asked when it would
   finish, including loading the weights if they are not there. The earliest wins.
   If a context has to be overwritten, it is the one needed again last.
6. **Synchronise** (`schedule.py`). Each instruction declares the addresses it
   reads, writes or accumulates into. The builder remembers, for every address and
   unit, the last such access, and the required counts follow. Two accumulations
   into the same entry never wait for each other.

## Timing estimate

Steps 4 and 5 need to know how long things take. The builder keeps a simple model:
start = when the unit is free, operands are ready and the queue has room; duration
from the strip size. It ignores most memory conflicts and is still within 1 % for
the residual CNN and 2 % for the fully connected network.

## Adding an operator

Add shape inference in `graph.py`, the integer definition in `sim/reference.py` and
a lowering in `codegen.py`. Then add the operator to `tests/randnet.py`. The
dependency tracking needs no change as long as `emit` lists the addresses used.
