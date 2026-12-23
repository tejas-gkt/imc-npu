# imc-npu

A neural network accelerator built from several in-memory-computing arrays, and
the compiler that maps networks onto it. The compiler takes a trained network,
cuts it into array-sized blocks, places and replicates them, and emits a binary
program. The hardware runs that program with all units working out of order
against each other.

- **SystemVerilog RTL:** 1 to 8 compute tiles, banked buffer, vector unit, loader, dispatcher
- **Compiler in Python:** quantisation, tiling, replication, scheduling, memory allocation, 256-bit instructions
- **Two trained networks** on Fashion-MNIST: a residual CNN (92.0 %) and a fully connected one (88.9 %)
- **Checked end to end:** random networks are compiled and run on the RTL, bit-exact against NumPy

> The arrays are functional models with ideal converters.
> [docs/modeling.md](docs/modeling.md) says what a custom macro would need and
> where the energy numbers come from.

## One image through the residual CNN

![Timeline](results/timeline.png)

Each colour is a layer. Four tiles share every convolution, and the loader fills
the idle weight context while the other one computes. This plot is recorded from
the RTL, not from the compiler's estimate.

| Residual CNN, 2.1 M MAC | 1 tile | 2 tiles | 4 tiles | 8 tiles |
|---|---|---|---|---|
| Cycles, measured on the RTL | 88,524 | 47,196 | 27,032 | 20,433 |
| Speed-up | 1.0 | 1.9 | 3.3 | 4.3 |
| Tiles busy | 94 % | 89 % | 78 % | 52 % |

The compiler's own cycle estimate is within 1 % of these numbers.

## How it works

1. **Any order that is safe is allowed.** Each instruction says how many
   instructions every other unit must have finished first. The compiler derives
   those counts from the addresses each instruction touches. The hardware only
   compares counters.
2. **Partial sums clear themselves.** The first write to an entry stores, later
   ones add, and reading empties it. Blocks of one layer can then finish in any
   order on any tile.
3. **Replication is not a special case.** The scheduler gives each piece of work
   to the tile that would finish it first, counting the time to load weights
   there. Popular blocks end up on several tiles.

[docs/architecture.md](docs/architecture.md) has the block diagram and the
instruction set. [docs/compiler.md](docs/compiler.md) walks through the passes.

## What each compiler feature is worth

| Four tiles | Residual CNN | Slow-down |
|---|---|---|
| Everything on | 27,032 | |
| One weight context instead of two | 27,840 | 1.03x |
| Layers strictly one after another | 28,346 | 1.05x |
| Each block fixed to one tile | 59,537 | 2.20x |
| No search for the strip size | 61,767 | 2.28x |

Spreading blocks over tiles brings nearly all of the gain. The second weight
context costs twice the cells and saves 3 % here.

## Where it does not win

- **Converters eat the energy.** They take 2.6 of 3.5 µJ on chip per image, by
  published figures. The multiply-adds alone in 45 nm digital logic would take
  about 0.5 µJ. A better converter matters more than a better array.
- **Fully connected layers do not scale.** Every weight is used once per image,
  so time goes into loading: 1 tile takes 3,855 cycles and 8 tiles 3,673.
- **Noise has a cliff.** Accuracy holds up to an error of about 0.15 counts
  (sigma) per conversion and collapses beyond 0.2.

![Analog study](results/analog.png)

The converters are wider than they need to be. With 4 bits instead of 5 accuracy
is unchanged, and with 3 bits it drops by 1 point (400 images), because large
counts almost never occur.

## Quick start

```sh
sudo apt install verilator yosys g++
pip install -r requirements.txt

make test                                   # 153 tests
make run                                    # compile and run one image on the RTL
python3 compile_and_run.py mlp --tiles 8    # other network, other hardware size
python3 compile_and_run.py --listing        # show the program
make experiments                            # regenerate results/
make synth                                  # Yosys cell counts
```

## Verification

- **Random networks on the RTL:** 80 networks with random operators, shapes, tile
  counts, compiler options and memory stalls, two inputs each, bit-exact.
- **Random execution order:** an instruction-level simulator runs 60 programs in
  random orders that the counters allow. One test removes the dependencies and
  checks that this method notices.
- **Extremes:** full arrays of -8 and 7 with inputs of -128 and 127.
- **Independent reference:** a direct NumPy evaluation of the network that knows
  nothing about tiles or instructions.
- **Trained networks:** 12 images each on the RTL, and 1,000 on the reference model.

With two tiles, the digital part synthesises to about 168,000 generic cells. The
arrays and SRAMs are not counted. The vector unit is 71 % of that: it has 16 wide
multipliers and keeps its scaling table in flip-flops, which a small SRAM would replace.

## Layout

| Path | Contents |
|---|---|
| `rtl/`, `tb/` | hardware and testbench |
| `compiler/` | quantisation, code generation, scheduling, instruction encoding |
| `sim/` | reference model, instruction simulator, RTL runner, analog noise model |
| `experiments/` | training script and everything in `results/` |
| `data/` | trained networks, 1,000 test images, energy parameters |
| `tests/`, `docs/` | pytest suite, documentation |

## Background

- [ISAAC](https://doi.org/10.1109/ISCA.2016.12) (ISCA 2016), a multi-tile accelerator with analog in-memory arithmetic
- [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist), MIT licence, Zalando SE. `data/fashion_test.npz` holds 1,000 of its test images
- M. Horowitz, "Computing's energy problem", ISSCC 2014

## Licence

MIT, see [LICENSE](LICENSE).
