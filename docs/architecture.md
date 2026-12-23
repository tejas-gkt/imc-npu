# Architecture

```
              program (1024 x 256 bit)              external weight memory
                        |                                     |
                   dispatcher                               loader
        one queue of 4 per unit, counters              |              |
          |        |        |        |            weights to      scaling table
        tile 0   tile 1   tile 2   tile 3 ...     the tiles       in the vector unit
          |  \     |  \     |  \     |  \
          |   +----|---+----|---+----|---+----->  partial-sum buffer  <-->  vector unit
          |        |        |        |            256 x 16 x 24 bit              |
        global buffer, 4 banks, 32 KB  <-----------------------------------------+
```

## Tile

An array has 128 rows and 64 columns. A row is one input, four columns are one
signed 4-bit weight, so a tile multiplies 128 inputs with a 128 x 16 matrix. It
holds two such matrices. One can be written while the other computes.

Inputs go in bit by bit, 16 rows at a time. A full product takes 8 groups x 8 bits
= 64 cycles. Two shortcuts apply: unused groups are skipped, and the sign bit is
skipped when the compiler knows the inputs cannot be negative.

An `MVM` instruction covers a whole strip of output pixels. The tile gathers
kernel rows from the global buffer by itself, and fetches one pixel ahead.

## Buffers

- **Global buffer:** 4096 words of 8 bytes. A pixel with C channels takes
  ceil(C / 8) words. Neighbouring words sit in different banks, so four units can
  read at once. Maps that feed a padded convolution are stored with their border.
- **Partial-sum buffer:** each entry has a valid bit. The first write stores,
  later writes add or take the maximum, and a read clears.

## Instructions

| Unit | Instruction | Effect |
|---|---|---|
| tile | `MVM` | multiply a strip of pixels with one weight block, add into partial sums |
| vector | `ACC` | partial sum += factor x buffer, or maximum: residual add, pooling |
| vector | `RQ` | buffer = clamp((sum + bias) x multiplier >> shift), clears the sum |
| vector | `FILL` | write zeros, for borders |
| loader | `LDW` | copy a weight block into one context of a tile |
| loader | `LDQ` | copy 16 multipliers and biases into the scaling table |

Bits 0 to 127 hold the operation. `compiler/isa.py` and `rtl/npu_defs.svh` list the
fields. Bits 128 to 227 hold ten counts of 10 bits, one for each possible unit.

## Synchronisation

The dispatcher keeps, for each unit, the number of instructions it has completed.
An instruction starts when its unit is free and every counter has reached the
count given in the instruction. A program has at most 1023 instructions and `END`,
so counters never wrap.

**No deadlock:** dependencies only point to earlier instructions. Take the oldest
unfinished instruction. Everything before it is finished, so it is at the head of
its queue and its conditions hold. It can run. `tests/test_compiler.py` checks the
assumption on compiled programs.

## Limits

- Kernels up to 7 rows, feature maps up to 127 pixels wide, no groups or dilation.
- Feature maps that are alive together must fit in 32 KB. The compiler reports an
  error otherwise. It does not spill to external memory.
- Weights reload for every image, because contexts are assigned afresh.
