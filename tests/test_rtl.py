"""Compiled programs on the RTL against the NumPy reference."""
import pathlib

import numpy as np
import pytest

from compiler.codegen import Options, compile_graph
from compiler.graph import Graph, Node
from compiler.quantize import load
from randnet import random_graph
from sim import reference, rtl
from test_compiler import options

ROOT = pathlib.Path(__file__).resolve().parents[1]


def images(net, n):
    z = np.load(ROOT / "data/fashion_test.npz")
    x = z["x"][:n].astype(np.int64) >> 1
    return (x.reshape(-1, 1, 1, 784) if net == "mlp" else x[..., None]), z["y"][:n]


@pytest.mark.parametrize("seed", range(100, 180))
def test_random_networks(seed):
    """Random operators, shapes, tile counts, compiler options and weight-memory stalls."""
    g, x = random_graph(seed)
    o = options(seed)
    p = compile_graph(g, o)
    y, _ = rtl.run(p, [x, x[::-1, ::-1]], o.tiles, stall=[0, 30, 80][seed % 3])
    ref = reference.run(g, np.stack([x, x[::-1, ::-1]]))[g.output]
    assert (y == ref).all()


@pytest.mark.parametrize("w,x", [(-8, -128), (-8, 127), (7, -128), (7, 127)])
def test_extreme_values(w, x):
    """Full array, every cell of a column on, accumulator and clamp at their limits."""
    n = Node("c", "conv", ["in"], dict(w=np.full((16, 1, 1, 128), w), bias=np.full(16, 2 ** 23 - 1 if w * x > 0 else -2 ** 23),
                                       mult=np.arange(1, 17) * 4095, shift=33, stride=1, pad=0, relu=0))
    g = Graph((2, 2, 128), [n], nonneg_input=False)
    v = np.full((2, 2, 128), x)
    y, _ = rtl.run(compile_graph(g, Options(tiles=1)), [v], 1)
    ref = reference.run(g, v[None])["c"]
    assert (y == ref).all() and len(np.unique(ref)) > 4


@pytest.mark.parametrize("net,floor", [("resnet", .89), ("mlp", .86)])
def test_trained_networks(net, floor):
    g, _ = load(ROOT / f"data/{net}.npz")
    x, y = images(net, 1000)
    out = reference.run(g, x)[g.output]
    assert (out[:, 0, 0].argmax(1) == y).mean() > floor
    p = compile_graph(g)
    hw, c = rtl.run(p, x[:12], 4)
    assert (hw == out[:12]).all()
    assert abs(p.est_cycles / c[0]["cycles"] - 1) < .05        # the scheduler's timing estimate
