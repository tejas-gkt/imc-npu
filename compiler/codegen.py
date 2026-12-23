"""Lower an integer network to instructions, weights and a buffer layout."""
from dataclasses import dataclass, field

import numpy as np

from .isa import LOAD, VEC, Instr
from .schedule import SPACES, Builder, FirstFit

WORDS, OUT = 16, 16              # a weight context: 16 input words (128 rows) x 16 outputs
PB = SPACES["pb"]


@dataclass
class Options:
    tiles: int = 4
    contexts: int = 2            # 1: no loading while computing
    dynamic: bool = True         # False: block b always runs on tile b % tiles, so no replication
    tune: bool = True            # False: largest strip that fits, no search
    overlap: bool = True         # False: a layer starts after the previous one has finished


@dataclass
class Tensor:
    base: int
    h: int
    w: int
    c: int
    pad: int

    @property
    def cw(self): return -(-self.c // 8)            # words per pixel
    @property
    def row(self): return (self.w + 2 * self.pad) * self.cw
    @property
    def size(self): return (self.h + 2 * self.pad) * self.row

    def at(self, y, x, word=0):
        return self.base + (y + self.pad) * self.row + (x + self.pad) * self.cw + word


@dataclass
class Program:
    code: list
    weights: list
    input: Tensor
    output: Tensor
    est_cycles: float
    layers: list = field(default_factory=list)
    gb_peak: int = 0

    def binary(self):
        return [i.encode() for i in self.code]

    def listing(self):
        return "\n".join(f"{n:4d}  {i}" for n, i in enumerate(self.code))


def grid(base, ny, nx, sy, sx, words=1):
    return (base + np.arange(ny)[:, None, None] * sy + np.arange(nx)[None, :, None] * sx + np.arange(words)).ravel()


class State:
    """Everything that a strip-size trial must be able to roll back."""

    def __init__(self, tiles):
        self.b = Builder()
        self.slots = {}              # (tile, ctx) -> weight block
        self.pb_next = 0
        self.qb_next = 0

    def copy(self):
        s = State.__new__(State)
        s.b, s.slots, s.pb_next, s.qb_next = self.b.copy(), dict(self.slots), self.pb_next, self.qb_next
        return s

    def pb_alloc(self, n):
        if self.pb_next + n > PB:
            self.pb_next = 0
        at = self.pb_next
        self.pb_next += n
        return at


class Compiler:
    def __init__(self, graph, opt=None):
        self.g, self.o = graph, opt or Options()
        self.wm, self.wm_at = [], {}
        self.s = State(self.o.tiles)

    # ---------------------------------------------------------------- weights
    def store(self, key, words):
        if key not in self.wm_at:
            self.wm_at[key] = len(self.wm)
            self.wm += words
            if len(self.wm) > 1 << 16:
                raise MemoryError("weight memory exceeds 65536 words")
        return self.wm_at[key]

    @staticmethod
    def split_inputs(kh, row_words):
        """Cut a kernel into pieces of at most 16 words: (first kernel row, rows, first word, words)."""
        if row_words <= WORDS:
            n = min(WORDS // row_words, 7)
            return [(k, min(n, kh - k), 0, row_words) for k in range(0, kh, n)]
        return [(k, 1, w, min(WORDS, row_words - w)) for k in range(kh) for w in range(0, row_words, WORDS)]

    def weight_block(self, node, o, piece):
        """128-row image: row = one input channel of one kernel position, nibble = one output."""
        k0, nk, w0, nw = piece
        w = node.a["w"]
        oc, kh, kw, ic = w.shape
        p = np.zeros((OUT, kh, kw, -(-ic // 8) * 8), np.int64)
        part = w[o * OUT:(o + 1) * OUT]
        p[:len(part), :, :, :ic] = part
        p = p.reshape(OUT, kh, -1)[:, k0:k0 + nk, w0 * 8:(w0 + nw) * 8].reshape(OUT, -1)
        return [sum((int(v) & 15) << 4 * l for l, v in enumerate(row)) for row in p.T]

    # ---------------------------------------------------------------- small emitters
    def quant_entry(self, st, node, o, mult, bias, shift):
        n = len(mult)
        words = [(int(mult[l]) << 24 | int(bias[l]) & 0xFFFFFF) if l < n else 0 for l in range(OUT)]
        src, q = self.store((node.name, "q", o), words), st.qb_next
        st.qb_next = (q + 1) % SPACES["qb"]
        st.b.emit("LDQ", LOAD, dict(src=src, dst=q, n=OUT), [("qb", "w", [q])], OUT + 8, node.name)
        return dict(qb=q, shift=shift)

    def requant(self, st, node, t, y0, h, o, pb, q, relu):
        """PB region (h x w pixels of output group o) -> global buffer."""
        nw = min(2, t.cw - 2 * o)
        dst = t.at(y0, 0, 2 * o)
        st.b.emit("RQ", VEC, dict(gb=dst, gsx=t.cw * (t.w > 1), gsy=t.row * (h > 1), pb=pb, psx=1, psy=t.w, ny=h, nx=t.w, nw2=nw - 1,
                                  relu=int(bool(relu)), **q),
                  [("pb", "w", np.arange(pb, pb + h * t.w)), ("qb", "r", [q["qb"]]),
                   ("gb", "w", grid(dst, h, t.w, t.row, t.cw, nw))], h * t.w * nw + 9, node.name)

    def accumulate(self, st, node, t, y, x, sy, sx, h, w, o, pb, mult=1, maxm=0, pooled=False):
        nw = min(2, t.cw - 2 * o)
        src = t.at(y, x, 2 * o)
        idx = [pb] if pooled else np.arange(pb, pb + h * w)
        st.b.emit("ACC", VEC, dict(gb=src, gsx=sx * t.cw * (w > 1), gsy=sy * t.row * (h > 1), pb=pb, psx=int(not pooled),
                                   psy=0 if pooled else w, ny=h, nx=w, nw2=nw - 1, mult=mult, maxm=maxm),
                  [("gb", "r", grid(src, h, w, sy * t.row, sx * t.cw, nw)), ("pb", "a", idx)],
                  h * w * (max(nw, 2) if pooled else nw) + 6, node.name)

    def border(self, st, node, t):
        """Zero the frame that padded convolutions read."""
        if not t.pad:
            return
        def fill(base, rows, sy, words):
            two = words % 2 == 0
            nx = words // 2 if two else words
            for x in range(0, nx, 127):
                m = min(127, nx - x)
                b = base + x * (1 + two)
                st.b.emit("FILL", VEC, dict(gb=b, gsx=1 + two, gsy=sy, ny=rows, nx=m, nw2=int(two)),
                          [("gb", "w", grid(b, rows, m * (1 + two), sy, 1))], rows * m * (1 + two) + 3, node.name)
        p = t.pad
        fill(t.base, p, t.row, t.row)
        fill(t.at(t.h, -p), p, t.row, t.row)
        fill(t.at(0, -p), t.h, t.row, p * t.cw)
        fill(t.at(0, t.w), t.h, t.row, p * t.cw)

    # ---------------------------------------------------------------- convolution
    def place(self, st, items, i, dur, access):
        """Pick the tile on which work item i finishes first, loading weights if needed.

        A block may end up on several tiles: that is how layers get replicated.
        Among the contexts of a tile the victim is the one needed again last."""
        b, o = st.b, self.o
        key, src, n = items[i][0], items[i][1], items[i][2]
        tiles = range(o.tiles) if o.dynamic else [items[i][3] % o.tiles]
        future = [it[0] for it in items[i + 1:]]
        ready, best = b.ready(access), None
        for t in tiles:
            here = [c for c in range(o.contexts) if st.slots.get((t, c)) == key]
            if here:
                cand = (max(b.free[t], ready) + dur, 0, t, here[0], False)
            else:
                def victim(c):
                    k = st.slots.get((t, c))
                    return (-(future.index(k) if k in future else 1 << 20), b.sp["ctx"].time["r"][2 * t + c])
                c = min(range(o.contexts), key=victim)
                idle = max(b.free[LOAD], b.ready([("ctx", "w", [2 * t + c])]))
                lost = st.slots.get((t, c)) in future
                loaded = idle + n + 8
                cand = (max(b.free[t], ready, loaded) + dur + (n if lost else 0), 1, t, c, True)
            best = min(best, cand) if best else cand
        _, _, t, c, load = best
        if load:
            st.slots[t, c] = key
            b.emit("LDW", LOAD, dict(src=src, tile=t, ctx=c, dst=0, n=n), [("ctx", "w", [2 * t + c])], n + 8,
                   f"{key[0]} block {key[1]}.{key[2]}")
        return t, c

    def conv(self, st, node, ti, to, height, chunk_major):
        a = node.a
        oc, kh, kw, _ = a["w"].shape
        s, off = a["stride"], ti.pad - a["pad"]
        nonneg = int(self.g.nonneg[node.inputs[0]])
        pieces = self.split_inputs(kh, kw * ti.cw)
        groups = range(-(-oc // OUT))
        q = [self.quant_entry(st, node, o, a["mult"][o * OUT:][:OUT], a["bias"][o * OUT:][:OUT], a["shift"]) for o in groups]
        strips = [(y, min(height, to.h - y)) for y in range(0, to.h, height)]
        order = [(o, y) for o in groups for y in strips] if chunk_major else [(o, y) for y in strips for o in groups]
        items = []
        for o, (y0, h) in order:
            for p, piece in enumerate(pieces):
                key = (node.name, o, p)
                src = self.store(key, None if key in self.wm_at else self.weight_block(node, o, piece))
                items.append((key, src, piece[1] * piece[3] * 8, o * len(pieces) + p))
        i = 0
        for o, (y0, h) in order:
            pb = st.pb_alloc(h * to.w)
            for k0, nk, w0, nw in pieces:
                words = nk * nw
                base = ti.base + ((y0 * s + off + k0) * (ti.w + 2 * ti.pad) + off) * ti.cw + w0
                reads = np.unique((grid(base, h, to.w, s * ti.row, s * ti.cw)[:, None]
                                   + grid(0, nk, nw, ti.row, 1)).ravel())
                access = [("gb", "r", reads), ("pb", "a", np.arange(pb, pb + h * to.w))]
                steps = -(-words // 2) * (8 - nonneg)
                dur = h * to.w * max(steps, 1.2 * words) + words + 9
                t, c = self.place(st, items, i, dur, access)
                st.b.emit("MVM", t, dict(ctx=c, nonneg=nonneg, base=base, ksy=ti.row, isx=s * ti.cw * (to.w > 1), isy=s * ti.row * (h > 1),
                                         nkh=nk, nkw=nw, pb=pb, psy=to.w, ny=h, nx=to.w),
                          access + [("ctx", "r", [2 * t + c])], dur, f"{node.name} rows {y0}..{y0 + h - 1} block {o}.{k0}.{w0}")
                i += 1
            self.requant(st, node, to, y0, h, o, pb, q[o], a["relu"])

    # ---------------------------------------------------------------- vector operators
    def vector(self, st, node, ti, to, height, _):
        a, groups = node.a, range(-(-to.c // OUT))
        one = np.ones(OUT, int)
        mult, shift = (a["mult"][0], a["shift"]) if "mult" in a else (1, 0)
        q = self.quant_entry(st, node, 0, one * mult, one * 0, shift)
        for y0 in range(0, to.h, height):
            h = min(height, to.h - y0)
            for o in groups:
                if node.op == "avgpool":
                    pb = st.pb_alloc(1)
                    self.accumulate(st, node, ti, 0, 0, 1, 1, ti.h, ti.w, o, pb, pooled=True)
                else:
                    pb = st.pb_alloc(h * to.w)
                    if node.op == "add":
                        for t, m in zip(ti, (a["ma"], a["mb"])):
                            self.accumulate(st, node, t, y0, 0, 1, 1, h, to.w, o, pb, mult=m)
                    else:
                        s = a["stride"]
                        for ky in range(a["k"]):
                            for kx in range(a["k"]):
                                self.accumulate(st, node, ti, y0 * s + ky, kx, s, s, h, to.w, o, pb, maxm=1)
                self.requant(st, node, to, y0, h, o, pb, q, a.get("relu"))

    # ---------------------------------------------------------------- driver
    def compile(self):
        g, o = self.g, self.o
        border = {n: 0 for n in g.shapes}
        for n in g.nodes:
            if n.op == "conv":
                border[n.inputs[0]] = max(border[n.inputs[0]], n.a["pad"])
        last = {i: k for k, n in enumerate(g.nodes) for i in n.inputs}
        last[g.output] = len(g.nodes)
        mem, tensors = FirstFit(SPACES["gb"]), {}

        def new(name):
            t = Tensor(0, *g.shapes[name], border[name])
            t.base = mem.alloc(name, t.size)
            tensors[name] = t
            return t
        new("in")
        layers = []
        for k, n in enumerate(g.nodes):
            to = new(n.name)
            ti = [tensors[i] for i in n.inputs]
            ti = ti if n.op == "add" else ti[0]
            if to.w > min(PB, 127):
                raise ValueError(f"{n.name}: rows of {to.w} pixels are not supported (at most 127)")
            if not o.overlap:
                self.s.b.sync()
            lower = self.conv if n.op == "conv" else self.vector
            top = min(to.h, PB // to.w, 127)
            trials = [(top, False)]
            if o.tune:
                hs = {top, max(1, top // 2)} | {h for h in (1, 2, 3, 4, 6, 8, 12) if h < top}
                trials = [(h, m) for h in sorted(hs, reverse=True) for m in ((False, True) if n.op == "conv" else (False,))]
            best = None
            for h, m in trials:
                st = self.s.copy()
                self.border(st, n, to)
                lower(st, n, ti, to, h, m)
                if best is None or (st.b.end, len(st.b.code)) < (best[0].b.end, len(best[0].b.code)):
                    best = (st, h, m)
            first = len(self.s.b.code)
            self.s = best[0]
            layers.append(dict(name=n.name, op=n.op, strip=best[1], chunk_major=best[2], est_end=self.s.b.end,
                               first=first, last=len(self.s.b.code) - 1))
            for i in set(n.inputs):
                if last[i] == k:
                    mem.free(i)
        code = self.s.b.code + [Instr("END", 0, {})]
        if len(code) > 1024 or max(self.s.b.count) > 1023:
            raise MemoryError(f"program has {len(code)} instructions, the instruction memory holds 1024")
        return Program(code, self.wm, tensors["in"], tensors[g.output], self.s.b.end, layers, mem.peak)


def compile_graph(graph, opt=None):
    return Compiler(graph, opt).compile()
