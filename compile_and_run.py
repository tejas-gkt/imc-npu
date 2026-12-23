#!/usr/bin/env python3
"""Compile an example network, run one image on the RTL and print what happened.

    python3 compile_and_run.py [resnet|mlp] [--tiles 4] [--image 0] [--listing] [--vcd]
"""
import argparse
import pathlib

import numpy as np

from compiler.codegen import Options, compile_graph
from compiler.quantize import load
from sim import reference, rtl

CLASSES = "T-shirt Trouser Pullover Dress Coat Sandal Shirt Sneaker Bag Boot".split()
ROOT = pathlib.Path(__file__).resolve().parent

a = argparse.ArgumentParser()
a.add_argument("net", nargs="?", default="resnet", choices=["resnet", "mlp"])
a.add_argument("--tiles", type=int, default=4, choices=[1, 2, 4, 8])
a.add_argument("--image", type=int, default=0)
a.add_argument("--listing", action="store_true", help="print the program")
a.add_argument("--vcd", action="store_true", help="write build/wave.vcd")
a = a.parse_args()

graph, _ = load(ROOT / f"data/{a.net}.npz")
prog = compile_graph(graph, Options(tiles=a.tiles))
if a.listing:
    print(prog.listing(), "\n")
z = np.load(ROOT / "data/fashion_test.npz")
x = (z["x"][a.image].astype(np.int64) >> 1).reshape(prog.input.h, prog.input.w, prog.input.c)
y, c = rtl.run(prog, [x], a.tiles, workdir=ROOT / "build", plusargs=["+vcd"] if a.vcd else [])
c = c[0]
print(f"{len(prog.code)} instructions, {len(prog.weights)} weight words, global buffer peak {prog.gb_peak} of 4096 words")
print(f"{c['cycles']} cycles (compiler estimate {prog.est_cycles:.0f}), {graph.macs() / c['cycles']:.0f} MAC per cycle")
print("busy: " + "  ".join(f"{n} {100 * b / c['cycles']:.0f}%" for n, b in zip([f"tile{t}" for t in range(a.tiles)] + ["vector", "loader"], c["busy"])))
print(f"prediction {CLASSES[int(y[0, 0, 0].argmax())]}, label {CLASSES[int(z['y'][a.image])]}, "
      f"{'matches' if (y == reference.run(graph, x[None])[graph.output]).all() else 'DIFFERS FROM'} the reference model")
