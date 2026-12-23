# Modelling notes: what is simulated, what is assumed

| Block | Representation |
|---|---|
| Dispatcher, tile control, buffers' arbitration, vector unit, loader | synthesisable RTL |
| 128 x 64 arrays and column converters | functional model (`rtl/imc_macro.sv`): exact counts |
| SRAMs | behavioural arrays with synchronous read (`rtl/srams.sv`) |
| External weight memory | testbench: 8 cycles latency, one word per cycle, optional stalls |
| Analog error | `sim/noise.py`: Gaussian error per conversion, rounded and clipped |
| Energy | activity counters from the RTL x the table below |

## Analog error

The error is given in counts, where 1 is the effect of one conducting cell. It is
a free parameter, not a measured value: the study says how good a macro has to be,
not how good one is. Errors are independent from one conversion to the next. Fixed
offsets of a column, nonlinearity and drift are not covered.

The network was not trained with noise. Noise-aware training usually moves the
cliff, and this repo does not measure by how much.

## Energy parameters (`data/energy.csv`)

| Parameter | pJ | Status |
|---|---|---|
| Converter, per bit | 0.0983 | published: 6-bit SAR, 0.59 pJ, 65 nm, as tabulated in [HCiM](https://arxiv.org/abs/2403.13577) |
| Shift-add, per conversion | 0.03 | published: 8-bit add, 45 nm, Horowitz, ISSCC 2014 |
| Global buffer, per word | 10 | published: 64-bit read of 8 KB SRAM, 45 nm, same source |
| Weight memory, per word | 1300 | published: 64-bit DRAM access, lower bound, same source |
| Partial sums, per lane | 3.75 | estimated from the SRAM figure |
| Row, column | 0.02, 0.005 | assumed |

The nodes are mixed, so absolute values are indicative only. Leakage, clock tree,
the dispatcher and the vector unit's arithmetic are not included. The digital
reference of 0.23 pJ per multiply-add excludes fetching its operands, so it is a
lower bound and not a complete competitor.

## What silicon would need

- A custom macro: cells with a separate read port so that one context can be
  written while the other computes, wordline drivers, and 64 converters in the
  pitch of the array or a multiplexed set. Multiplexing would multiply the cycle count.
- Transistor-level simulation of the bitline and converter over process, voltage and
  temperature, to replace the noise parameter by a number.
- Compiled SRAM macros for the buffers, then timing closure. No clock frequency is
  claimed here.
