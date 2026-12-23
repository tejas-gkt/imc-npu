"""Program builder: dependency tracking and a timing estimate.

Every instruction declares which addresses it reads, writes or accumulates into.
From that the builder derives, per unit, how many instructions must have
completed first. Nothing else in the compiler reasons about ordering.

Accumulating into a partial-sum entry commutes, so two accumulations never wait
for each other; both wait for the read that cleared the entry before.
"""
import numpy as np

from .isa import LOAD, UNITS, VEC, Instr

SPACES = dict(gb=4096, pb=256, qb=32, ctx=16)
QDEPTH = 4


class Space:
    KINDS = ("r", "w", "a")

    def __init__(self, n):
        self.last = {k: np.zeros((UNITS, n), np.int16) for k in self.KINDS}    # completed-instruction count
        self.time = {k: np.zeros(n) for k in self.KINDS}                      # estimated finish time

    def copy(self):
        s = Space.__new__(Space)
        s.last = {k: v.copy() for k, v in self.last.items()}
        s.time = {k: v.copy() for k, v in self.time.items()}
        return s


BLOCKS = dict(r=("w", "a"), w=("r", "w", "a"), a=("r", "w"))      # which earlier accesses an access waits for


class Builder:
    def __init__(self):
        self.code = []
        self.count = [0] * UNITS
        self.free = [0.0] * UNITS
        self.starts = [[] for _ in range(UNITS)]
        self.t_dispatch = 0.0
        self.sp = {k: Space(n) for k, n in SPACES.items()}
        self.barrier = {}

    def copy(self):
        b = Builder.__new__(Builder)
        b.code, b.count, b.free = self.code[:], self.count[:], self.free[:]
        b.starts = [s[-QDEPTH:] for s in self.starts]
        b.t_dispatch, b.barrier = self.t_dispatch, dict(self.barrier)
        b.sp = {k: s.copy() for k, s in self.sp.items()}
        return b

    def ready(self, access):
        """Estimated time at which the operands are available."""
        t = self.t_dispatch
        for space, kind, idx in access:
            for k in BLOCKS[kind]:
                t = max(t, self.sp[space].time[k][idx].max())
        return t

    def emit(self, op, unit, fields, access, dur, note=""):
        deps = np.zeros(UNITS, int)
        for space, kind, idx in access:
            for k in BLOCKS[kind]:
                deps = np.maximum(deps, self.sp[space].last[k][:, idx].max(1))
        for u, n in self.barrier.items():
            deps[u] = max(deps[u], n)
        deps[unit] = 0                                 # a unit runs its own instructions in order
        q = self.starts[unit]
        if len(q) >= QDEPTH:                           # in-order dispatch waits for a queue slot
            self.t_dispatch = max(self.t_dispatch, q[-QDEPTH])
        self.t_dispatch += 1
        start = max(self.free[unit], self.ready(access) + 2)
        end = start + dur
        self.free[unit] = end
        q.append(start)
        self.count[unit] += 1
        for space, kind, idx in access:
            s = self.sp[space]
            s.last[kind][unit, idx] = self.count[unit]
            s.time[kind][idx] = np.maximum(s.time[kind][idx], end)
        self.code.append(Instr(op, unit, fields, {u: int(n) for u, n in enumerate(deps) if n}, note, dur))
        return end

    def sync(self):
        """Everything emitted from here on waits for everything before it."""
        self.barrier = dict(enumerate(self.count))
        self.free = [max(self.free)] * UNITS

    @property
    def end(self):
        return max(self.free)


class FirstFit:
    """Static allocation of feature maps in the global buffer by lifetime."""

    def __init__(self, size):
        self.size, self.live, self.peak = size, {}, 0

    def alloc(self, name, n):
        at = 0
        for a, m in sorted(self.live.values()):
            if at + n <= a:
                break
            at = max(at, a + m)
        if at + n > self.size:
            raise MemoryError(f"global buffer: {name} needs {n} words, {self.size - sum(m for _, m in self.live.values())} "
                              f"free in total and no gap is large enough")
        self.live[name] = (at, n)
        self.peak = max(self.peak, at + n)
        return at

    def free(self, name):
        del self.live[name]
