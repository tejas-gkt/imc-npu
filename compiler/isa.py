"""Instruction formats. Must match rtl/npu_defs.svh.

An instruction is 256 bits: a 128-bit body and, for each unit u, a 10-bit count
of instructions that unit must have completed before this one may start.
"""
OPS = dict(END=0, MVM=1, ACC=2, RQ=3, FILL=4, LDW=5, LDQ=6)
NAMES = {v: k for k, v in OPS.items()}
VEC, LOAD, UNITS = 8, 9, 10

# name -> width, least significant field first
_VEC = dict(rsvd=4, nx=7, ny=7, psy=8, pb=8, gsy=12, gsx=6, gb=12, psx=1, nw2=1, qb=5, shift=6, relu=1, mult=8, maxm=1)
_LOAD = dict(n=8, dst=7, ctx=1, tile=3, src=16)
FIELDS = dict(
    END={}, ACC=_VEC, RQ=_VEC, FILL=_VEC, LDW=_LOAD, LDQ=_LOAD,
    MVM=dict(rsvd=3, nx=7, ny=7, psy=8, pb=8, nkw=5, nkh=3, isy=12, isx=6, ksy=12, base=12, nonneg=1, ctx=1))


class Instr:
    __slots__ = ("op", "unit", "f", "deps", "note", "est")

    def __init__(self, op, unit, f, deps=None, note="", est=0):
        self.op, self.unit, self.f, self.deps, self.note, self.est = op, unit, f, deps or {}, note, est

    def encode(self):
        v, pos = OPS[self.op] | self.unit << 4, 8
        for name, w in FIELDS[self.op].items():
            x = int(self.f.get(name, 0))
            if name == "mult":
                assert -128 <= x < 128, (name, x)
                x &= 255
            assert 0 <= x < 1 << w, f"{self.op} field {name}={x} does not fit in {w} bits"
            v |= x << pos
            pos += w
        assert pos <= 128
        for u, n in self.deps.items():
            assert 0 <= n < 1024
            v |= int(n) << (128 + 10 * u)
        return v

    @staticmethod
    def decode(v):
        op, unit, pos, f = NAMES[v & 15], v >> 4 & 15, 8, {}
        for name, w in FIELDS[op].items():
            f[name] = v >> pos & ((1 << w) - 1)
            pos += w
        if f.get("mult", 0) > 127:
            f["mult"] -= 256
        f.pop("rsvd", None)
        return Instr(op, unit, f, {u: d for u in range(UNITS) if (d := v >> (128 + 10 * u) & 1023)})

    def __str__(self):
        u = {VEC: "vec", LOAD: "load"}.get(self.unit, f"tile{self.unit}")
        d = " ".join(f"{ {VEC: 'vec', LOAD: 'load'}.get(k, f'tile{k}') }>={v}" for k, v in sorted(self.deps.items()))
        f = " ".join(f"{k}={v}" for k, v in self.f.items() if v)
        return f"{u:6s}{self.op:5s}{f}" + (f"  [wait {d}]" if d else "") + (f"  ; {self.note}" if self.note else "")
