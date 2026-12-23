"""Random integer networks for differential testing."""
import numpy as np

from compiler.graph import Graph, Node
from compiler.quantize import fixed_point


def random_graph(seed):
    r = np.random.default_rng(seed)
    pick = lambda *a: a[r.integers(len(a))]
    h, w, c = pick(5, 8, 11, 14), pick(5, 8, 11, 14), pick(1, 3, 8, 16, 20)
    nodes, cur, shape, nonneg = [], "in", (h, w, c), bool(r.integers(2))

    def add(op, inputs, **a):
        nonlocal cur, shape
        nodes.append(Node(f"n{len(nodes)}", op, inputs, a))
        cur = nodes[-1].name
        shape = Graph((h, w, c), nodes).shapes[cur]

    def conv(oc, k, s, p, relu):
        kh, kw = k
        wt = r.integers(-8, 8, (oc, kh, kw, shape[2]))
        spread = 40 * np.sqrt(wt[0].size) * 4 + 1
        mult, shift = fixed_point(r.uniform(.5, 2, oc) * 60 / spread)
        add("conv", [cur], w=wt, bias=r.integers(-3000, 3000, oc), mult=mult, shift=shift, stride=s, pad=p, relu=relu)

    for _ in range(r.integers(2, 6)):
        kind = pick("conv", "conv", "conv", "res", "pool")
        big = min(shape[:2])
        if kind == "conv":
            k = min(pick(1, 2, 3, 5), big)
            conv(pick(4, 8, 16, 24, 32, 40), (k, k), pick(1, 1, 2), pick(0, k // 2), int(r.integers(2)))
        elif kind == "res":
            skip, oc = cur, shape[2]
            conv(oc, (3, 3), 1, 1, int(r.integers(2)))
            mult, shift = fixed_point(1 / 90)
            add("add", [skip, cur], ma=int(r.integers(1, 128)), mb=int(r.integers(-128, 0)), mult=mult, shift=shift, relu=int(r.integers(2)))
        elif big >= 3:
            add("maxpool", [cur], k=pick(2, 3), stride=pick(1, 2))
    if r.integers(2):
        mult, shift = fixed_point(1.5 / (shape[0] * shape[1]))
        add("avgpool", [cur], mult=mult, shift=shift)
        conv(10, (1, 1), 1, 0, 0)
    elif max(shape[:2]) <= 7:                       # flatten: the kernel covers the whole map
        conv(12, shape[:2], 1, 0, 0)
    g = Graph((h, w, c), nodes, nonneg)
    x = r.integers(0 if nonneg else -128, 128, (h, w, c))
    return g, x
