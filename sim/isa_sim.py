"""Instruction-level simulator.

Executes the binary program, one whole instruction at a time, in a random order
that respects only the dependency counters. If the compiler misses a dependency,
some order gives a wrong result; tests/test_compiler.py relies on that.
"""
import numpy as np

from compiler.isa import LOAD, UNITS, VEC, Instr

from .hostio import pack, unpack


class Machine:
    def __init__(self, weights):
        self.gb = np.zeros((4096, 8), np.int64)
        self.pb, self.pv = np.zeros((256, 16), np.int64), np.zeros(256, bool)
        self.ctx = np.zeros((16, 128, 16), np.int64)
        self.mult, self.bias = np.zeros((32, 16), np.int64), np.zeros((32, 16), np.int64)
        self.wm = weights

    def step(self, i):
        f = i.f
        if i.op == "LDW":
            rows = self.wm[f["src"]:f["src"] + f["n"]]
            v = np.array([[r >> 4 * l & 15 for l in range(16)] for r in rows])
            self.ctx[2 * f["tile"] + f["ctx"], f["dst"]:f["dst"] + f["n"]] = np.where(v > 7, v - 16, v)
            return
        if i.op == "LDQ":
            for k in range(f["n"]):
                w, (e, l) = self.wm[f["src"] + k], divmod(f["dst"] * 16 + k, 16)
                self.mult[e, l], b = w >> 24 & 0xFFFF, w & 0xFFFFFF
                self.bias[e, l] = b - (b >> 23 << 24)
            return
        y, x = [v.ravel() for v in np.meshgrid(np.arange(f["ny"]), np.arange(f["nx"]), indexing="ij")]
        if i.op == "MVM":
            k, w = [v.ravel() for v in np.meshgrid(np.arange(f["nkh"]), np.arange(f["nkw"]), indexing="ij")]
            at = f["base"] + y * f["isy"] + x * f["isx"]
            v = self.gb[at[:, None] + k * f["ksy"] + w].reshape(len(y), -1)
            if f["nonneg"]:
                v = v & 127
            self.acc(f["pb"] + y * f["psy"] + x, v @ self.ctx[2 * i.unit + f["ctx"], :v.shape[1]], False)
            return
        g = f["gb"] + y * f["gsy"] + x * f["gsx"]
        p = f["pb"] + y * f["psy"] + x * f["psx"]
        words = 1 + f["nw2"]
        if i.op == "ACC":
            d = np.zeros((len(g), 16), np.int64)
            for w in range(words):
                d[:, 8 * w:8 * w + 8] = self.gb[g + w]
            self.acc(p, d * f["mult"], f["maxm"])
        elif i.op == "RQ":
            v = np.where(self.pv[p, None], self.pb[p], 0)
            self.pv[p] = False
            r = 1 << (f["shift"] - 1) if f["shift"] else 0
            v = np.clip(((v + self.bias[f["qb"]]) * self.mult[f["qb"]] + r) >> f["shift"], 0 if f["relu"] else -128, 127)
            for w in range(words):
                self.gb[g + w] = v[:, 8 * w:8 * w + 8]
        elif i.op == "FILL":
            for w in range(words):
                self.gb[g + w] = 0

    def acc(self, p, d, maxm):
        for a, v in zip(p, d):                       # entries may repeat (pooling), so one at a time
            self.pb[a] = v if not self.pv[a] else np.maximum(self.pb[a], v) if maxm else self.pb[a] + v
            self.pv[a] = True


def run(prog, x, seed=None, binary=None):
    """seed=None runs in program order."""
    code = [Instr.decode(v) for v in (binary or prog.binary())]
    m, rng = Machine(prog.weights), np.random.default_rng(seed)
    t = prog.input
    words = pack(t, x)
    m.gb[t.base:t.base + t.size] = (words[:, None] >> (np.arange(8, dtype=np.uint64) * np.uint64(8)) & np.uint64(255)).astype(np.uint8).astype(np.int8)
    if seed is None:
        for i in code[:-1]:
            m.step(i)
    else:
        q = [[i for i in code[:-1] if i.unit == u] for u in range(UNITS)]
        done, left = [0] * UNITS, len(code) - 1
        while left:
            ok = [u for u in range(UNITS) if done[u] < len(q[u]) and all(done[k] >= n for k, n in q[u][done[u]].deps.items())]
            if not ok:
                raise RuntimeError("deadlock")
            u = rng.choice(ok)
            m.step(q[u][done[u]])
            done[u] += 1
            left -= 1
    o = prog.output
    b = (m.gb[o.base:o.base + o.size] & 255).astype(np.uint64)
    return unpack(o, (b << (np.arange(8, dtype=np.uint64) * np.uint64(8))).sum(1, dtype=np.uint64))
