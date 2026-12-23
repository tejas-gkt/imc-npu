"""Compiler checks that need no RTL simulator."""
import numpy as np
import pytest

from compiler.codegen import Options, compile_graph
from compiler.isa import FIELDS, OPS, Instr
from compiler.schedule import FirstFit
from randnet import random_graph
from sim import isa_sim, reference


def options(seed, tiles=(1, 2, 4, 8)):
    r = np.random.default_rng(seed)
    return Options(int(r.choice(tiles)), int(r.integers(1, 3)), *[bool(b) for b in r.integers(0, 2, 3)])


def test_encoding_round_trip():
    r = np.random.default_rng(0)
    for op in OPS:
        for _ in range(50):
            f = {k: int(r.integers(1 << w)) for k, w in FIELDS[op].items() if k != "rsvd"}
            if "mult" in f: f["mult"] -= 128
            i = Instr(op, int(r.integers(10)), f, {int(u): int(r.integers(1, 1024)) for u in r.choice(10, 3, replace=False)})
            j = Instr.decode(i.encode())
            assert (j.op, j.unit, j.f, j.deps) == (i.op, i.unit, i.f, i.deps)


@pytest.mark.parametrize("op", ["MVM", "ACC", "LDW"])
def test_fields_that_do_not_fit_are_rejected(op):
    name, width = next((k, w) for k, w in FIELDS[op].items() if k != "rsvd")
    with pytest.raises(AssertionError):
        Instr(op, 0, {name: 1 << width}).encode()


@pytest.mark.parametrize("seed", range(60))
def test_random_networks_in_random_order(seed):
    """Any order that the dependency counters allow must give the reference result."""
    g, x = random_graph(seed)
    p = compile_graph(g, options(seed))
    ref = reference.run(g, x[None])[g.output][0]
    assert (isa_sim.run(p, x) == ref).all()
    for s in range(2):
        assert (isa_sim.run(p, x, seed=s) == ref).all()


def test_dependencies_point_backwards():
    """The condition under which the dispatcher cannot deadlock."""
    for seed in range(20):
        p = compile_graph(random_graph(seed)[0], options(seed))
        issued = [0] * 10
        for i in p.code[:-1]:
            assert all(n <= issued[u] for u, n in i.deps.items())
            issued[i.unit] += 1


def test_missing_dependencies_are_caught():
    """Check of the check: random order must expose a compiler that forgets dependencies."""
    g, x = random_graph(3)
    p = compile_graph(g)
    ref = reference.run(g, x[None])[g.output][0]
    for i in p.code: i.deps = {}
    assert any((isa_sim.run(p, x, seed=s) != ref).any() for s in range(10))


def test_first_fit():
    m = FirstFit(100)
    assert [m.alloc(n, 30) for n in "abc"] == [0, 30, 60]
    m.free("b")
    assert m.alloc("d", 25) == 30 and m.peak == 90
    with pytest.raises(MemoryError):
        m.alloc("e", 11)
